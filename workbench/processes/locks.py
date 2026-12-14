"""Worker-held Windows resource mutex; no database or GPU imports.

Local namespace covers this Windows session across workspaces. The personal
Workbench does not claim cross-session or cross-user scheduling. Abandonment
only indicates owner-thread death, never that the former Job tree is gone.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import os
import threading
from uuid import UUID

from . import windows as native


_CreateMutex = native._bind("CreateMutexW", [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE)
_ReleaseMutex = native._bind("ReleaseMutex", [wintypes.HANDLE], wintypes.BOOL)
_OWNED_NAMES: set[str] = set()
_OWNED_GUARD = threading.Lock()


class ResourceLock:
    """Nonblocking mutex with an explicit same-thread release.

    A mutex is recursive at the Windows API level; the local ownership registry
    deliberately rejects acquiring the same resource twice in one process.
    Mutex handles are non-inheritable. Keep the object alive through Job cleanup
    and final result flush; API lifetime does not affect its ownership.
    """
    def __init__(self, resource_key: str):
        if resource_key != "cpu:heavy":
            if type(resource_key) is not str or not resource_key.startswith("gpu:") or str(UUID(resource_key[4:])) != resource_key[4:]:
                raise ValueError("Resource key must be cpu:heavy or gpu:<canonical UUID>")
        self.resource_key = resource_key
        self.name = "Local\\CellInsightWorkbench.Resource." + hashlib.sha256(resource_key.encode("ascii")).hexdigest()
        self._handle = None
        self._thread = None
        self.abandoned = False

    @property
    def handle_flags(self):
        if self._handle is None:
            raise RuntimeError("Resource lock is not held")
        return native._handle_flags(self._handle)

    @property
    def acquired(self):
        return self._handle is not None

    def acquire(self):
        with _OWNED_GUARD:
            if self._handle is not None:
                raise RuntimeError("Resource lock already acquired by this instance")
            if self.name in _OWNED_NAMES:
                return False
            handle = _CreateMutex(None, False, self.name)
            if not handle:
                native._raise("CreateMutexW")
            try:
                native._non_inheritable(handle)
                result = native._Wait(handle, 0)
                if result == native.WAIT_TIMEOUT:
                    native._close(handle)
                    return False
                if result == native.WAIT_FAILED:
                    native._raise("WaitForSingleObject(resource)")
                if result not in (native.WAIT_OBJECT_0, native.WAIT_ABANDONED):
                    raise OSError("Unexpected resource wait status")
                self.abandoned = result == native.WAIT_ABANDONED
                self._handle, self._thread = handle, threading.get_ident()
                _OWNED_NAMES.add(self.name)
                return True
            except BaseException:
                native._close(handle)
                raise

    def release(self):
        with _OWNED_GUARD:
            if self._handle is None:
                return
            if self._thread != threading.get_ident():
                raise RuntimeError("Windows resource mutex must be released by its owning thread")
            if not _ReleaseMutex(self._handle):
                native._raise("ReleaseMutex")
            handle = self._handle
            self._handle, self._thread = None, None
            _OWNED_NAMES.discard(self.name)
            native._close(handle)

    def __enter__(self):
        if not self.acquire():
            raise BlockingIOError("Resource is already owned by a Worker")
        return self

    def __exit__(self, *exc):
        self.release()


class SingletonLock(ResourceLock):
    """One Supervisor per canonical workspace in this Windows session.

    Acquire and release on the dedicated Supervisor thread. Inheritance of the
    same nonrecursive mutex implementation does not share any resource name:
    shutting down the API releases only this singleton, never Worker GPU locks.
    """
    def __init__(self, workspace):
        from workbench.paths import WorkspacePaths

        paths = workspace if isinstance(workspace, WorkspacePaths) else WorkspacePaths(workspace)
        canonical = os.path.normcase(str(paths.root))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self.name = "Local\\CellInsightWorkbench.Supervisor." + digest
        self._handle = None
        self._thread = None
        self.abandoned = False
