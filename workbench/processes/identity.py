"""Exact process incarnation checks. PID alone never authorizes control."""
from __future__ import annotations

from dataclasses import dataclass
import ctypes
from ctypes import wintypes
from enum import Enum
import os
from pathlib import Path
import re

from . import windows as native


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    process_create_time: str
    executable: str

    def __post_init__(self):
        native._validate_pid(self.pid)
        if type(self.process_create_time) is not str or not re.fullmatch(r"[1-9][0-9]{0,19}", self.process_create_time) or int(self.process_create_time) > 2**64 - 1:
            raise ValueError("Creation time must be an exact positive Windows FILETIME string")
        if type(self.executable) is not str or not Path(self.executable).is_absolute():
            raise ValueError("Executable identity must be an absolute path")


class ProcessState(str, Enum):
    MATCHED = "matched"
    EXITED = "exited"
    MISMATCH = "mismatch"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ProcessObservation:
    state: ProcessState
    actual: ProcessIdentity | None = None
    error: str | None = None


def _read_handle(process):
    creation, exit_time, kernel, user = (wintypes.FILETIME() for _ in range(4))
    if not native._GetProcessTimes(process, ctypes.byref(creation), ctypes.byref(exit_time), ctypes.byref(kernel), ctypes.byref(user)):
        native._raise("GetProcessTimes")
    length = wintypes.DWORD(32768)
    path = ctypes.create_unicode_buffer(length.value)
    if not native._QueryImage(process, 0, path, ctypes.byref(length)):
        native._raise("QueryFullProcessImageNameW")
    pid = native._GetProcessId(process)
    if not pid:
        native._raise("GetProcessId")
    return ProcessIdentity(int(pid), str((creation.dwHighDateTime << 32) | creation.dwLowDateTime), path.value)


def _running_handle(process):
    if not native._is_alive(process):
        return None
    try:
        identity = _read_handle(process)
    except OSError:
        # Image access may fail while teardown runs. Only a signaled process
        # handle proves exit; access denied alone never means gone.
        if native._Wait(process, 100) == native.WAIT_OBJECT_0:
            return None
        raise
    return identity if native._is_alive(process) else None


def _matches(expected, actual):
    return (expected.pid == actual.pid and expected.process_create_time == actual.process_create_time
            and os.path.normcase(os.path.normpath(expected.executable)) == os.path.normcase(os.path.normpath(actual.executable)))


def observe(pid=None):
    """Return a live incarnation or raise ProcessLookupError / an OS error."""
    with native._opened_process(os.getpid() if pid is None else pid) as handle:
        identity = _running_handle(handle)
        if identity is None:
            raise ProcessLookupError("Process has exited")
        return identity


def observe_spawn(process, executable: str) -> ProcessIdentity:
    """Capture an owned Popen incarnation through its ORIGINAL Windows handle.

    This handles a child that exits before PID lookup/image query. FILETIME and
    PID must still come from the creation handle; only the fixed trusted launch
    executable may be used after confirmed exit. The Popen owns this handle;
    this helper neither closes it nor creates a new handle from a recycled PID.
    """
    if not hasattr(process, "_handle") or not hasattr(process, "pid"):
        raise TypeError("An owned Windows Popen creation handle is required")
    path = str(Path(executable).resolve(strict=True))
    handle = int(process._handle)
    creation, exit_time, kernel, user = (wintypes.FILETIME() for _ in range(4))
    if not native._GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(exit_time),
                                   ctypes.byref(kernel), ctypes.byref(user)):
        native._raise("GetProcessTimes(spawn handle)")
    pid = native._GetProcessId(handle)
    if not pid or int(pid) != process.pid:
        raise ValueError("Spawn handle does not identify its owned child")
    identity = ProcessIdentity(int(pid), str((creation.dwHighDateTime << 32) | creation.dwLowDateTime), path)
    if native._is_alive(handle):
        try:
            actual = _read_handle(handle)
        except OSError:
            if native._is_alive(handle):
                raise
        else:
            if not _matches(identity, actual):
                raise ValueError("Spawn executable differs from the fixed launch interpreter")
            identity = actual
    return identity


def inspect(expected: ProcessIdentity):
    """Read-only four-state observation; UNKNOWN is never an exit proof."""
    if not isinstance(expected, ProcessIdentity):
        raise TypeError("Full ProcessIdentity required")
    try:
        with native._opened_process(expected.pid) as handle:
            actual = _running_handle(handle)
            if actual is None:
                return ProcessObservation(ProcessState.EXITED)
            return ProcessObservation(ProcessState.MATCHED if _matches(expected, actual) else ProcessState.MISMATCH, actual)
    except ProcessLookupError:
        return ProcessObservation(ProcessState.EXITED)
    except OSError as error:
        return ProcessObservation(ProcessState.UNKNOWN, error=str(error))


def terminate_verified(expected: ProcessIdentity, *, timeout=5.0, exit_code=91):
    """Terminate a matching incarnation using the same opened process handle.

    The caller must first validate Task/attempt/launch ownership against trusted
    registration. False means already gone or mismatched; uncertain OS errors
    propagate. This does not claim the owned process tree has finished exiting.
    """
    if not isinstance(expected, ProcessIdentity):
        raise TypeError("Full ProcessIdentity required; PID-only termination is forbidden")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 60:
        raise ValueError("Termination timeout must be positive and at most 60 seconds")
    if type(exit_code) is not int or not 0 <= exit_code <= 0xFFFFFFFF:
        raise ValueError("Exit code must be a Windows unsigned integer")
    if expected.pid == os.getpid():
        raise ValueError("Controller must not terminate its own process")
    try:
        with native._opened_process(expected.pid, native.PROCESS_TERMINATE) as handle:
            actual = _running_handle(handle)
            if actual is None or not _matches(expected, actual):
                return False
            if not native._Terminate(handle, exit_code):
                if not native._is_alive(handle):
                    return False
                native._raise("TerminateProcess")
            result = native._Wait(handle, int(timeout * 1000))
            if result == native.WAIT_FAILED:
                native._raise("WaitForSingleObject(after termination)")
            if result != native.WAIT_OBJECT_0:
                raise TimeoutError("Verified process did not exit within timeout")
            return True
    except ProcessLookupError:
        return False


def _registered_worker(candidate, registered, launch):
    """Validate file evidence against trusted registration and launch identity."""
    from workbench.contracts import IdentityFile, LaunchFile
    from workbench.worker_io import launch_digest

    candidate = IdentityFile.model_validate(candidate.model_dump(mode="json"))
    registered = IdentityFile.model_validate(registered.model_dump(mode="json"))
    launch = LaunchFile.model_validate(launch.model_dump(mode="json"))
    if launch.launch_digest != launch_digest(launch):
        raise ValueError("Registered launch digest is inconsistent")
    for field in ("task_id", "run_id", "attempt_nonce", "pid", "process_create_time", "launch_digest", "host_boot_id"):
        if getattr(candidate, field) != getattr(registered, field):
            raise ValueError("Worker identity differs from trusted registration")
    for field in ("executable", "cwd"):
        if os.path.normcase(os.path.normpath(getattr(candidate, field))) != os.path.normcase(os.path.normpath(getattr(registered, field))):
            raise ValueError("Worker path identity differs from trusted registration")
    for field in ("task_id", "run_id", "attempt_nonce", "launch_digest"):
        if getattr(registered, field) != getattr(launch, field):
            raise ValueError("Worker registration differs from its launch intent")
    for field in ("executable", "cwd"):
        if os.path.normcase(os.path.normpath(getattr(registered, field))) != os.path.normcase(os.path.normpath(getattr(launch, field))):
            raise ValueError("Worker registration paths differ from launch intent")
    return ProcessIdentity(registered.pid, registered.process_create_time, registered.executable)


def inspect_worker(candidate, registered, launch):
    """Reject mismatched protocol evidence before opening an OS process handle.

    registered must be backend-owned persisted/original spawn evidence, never
    a second copy of the untrusted identity file. Returned EXITED/MISMATCH is
    root-process evidence only, not proof that its Job descendants are gone.
    """
    return inspect(_registered_worker(candidate, registered, launch))


def terminate_worker(candidate, registered, launch, *, timeout=5.0, exit_code=91):
    """Guarded root termination; caller separately reconciles entire Job exit."""
    return terminate_verified(_registered_worker(candidate, registered, launch), timeout=timeout, exit_code=exit_code)
