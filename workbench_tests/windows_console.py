"""Test-only console observations and retained process handles for G0.

This module never starts processes. It only closes an explicitly registered,
visible console window; it cannot close an arbitrary Windows Terminal tab.
No handle opened here is a Job handle, so it cannot extend kill-on-close Jobs.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import subprocess

import windows_native as native


user32 = ctypes.WinDLL("user32", use_last_error=True)


def _user_bind(name, args, result):
    function = getattr(user32, name)
    function.argtypes = args
    function.restype = result
    return function


_IsWindow = _user_bind("IsWindow", [wintypes.HWND], wintypes.BOOL)
_IsWindowVisible = _user_bind("IsWindowVisible", [wintypes.HWND], wintypes.BOOL)
_GetClassNameW = _user_bind("GetClassNameW", [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int)
_GetWindowThreadProcessId = _user_bind("GetWindowThreadProcessId", [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD)
_PostMessageW = _user_bind("PostMessageW", [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM], wintypes.BOOL)
_GetConsoleProcessList = native._bind("GetConsoleProcessList", [ctypes.POINTER(wintypes.DWORD), wintypes.DWORD], wintypes.DWORD)
_GetExitCodeProcess = native._bind("GetExitCodeProcess", [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL)
_HANDLER = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
_SetConsoleCtrlHandler = native._bind("SetConsoleCtrlHandler", [_HANDLER, wintypes.BOOL], wintypes.BOOL)
WM_CLOSE = 0x0010
CTRL_CLOSE_EVENT = 2


def window_exists(hwnd):
    """A point-in-time observation, never sufficient authority to close a HWND."""
    return bool(hwnd and _IsWindow(hwnd))


def _window_details(hwnd):
    owner_pid = wintypes.DWORD()
    if not _GetWindowThreadProcessId(hwnd, ctypes.byref(owner_pid)):
        native._raise("GetWindowThreadProcessId")
    name = ctypes.create_unicode_buffer(256)
    if not _GetClassNameW(hwnd, name, len(name)):
        native._raise("GetClassNameW")
    return {"hwnd": int(hwnd), "visible": bool(_IsWindowVisible(hwnd)),
            "class": name.value, "owner_pid": int(owner_pid.value)}


def console_snapshot():
    """Snapshot the calling process's console and all attached identities.

    An invisible nonzero HWND can be a ConPTY message window. Callers must not
    label it a visible ordinary terminal or a tested Windows Terminal UI.
    Snapshot races/access errors propagate instead of silently omitting members.
    """
    hwnd = native.get_console_window()
    if not hwnd:
        return {"hwnd": 0, "visible": False, "class": None,
                "owner": None, "attached": []}
    details = _window_details(hwnd)
    owner = native.process_identity(details.pop("owner_pid"))
    capacity = 16
    while capacity <= 65536:
        entries = (wintypes.DWORD * capacity)()
        count = _GetConsoleProcessList(entries, capacity)
        if count == 0:
            native._raise("GetConsoleProcessList")
        if count > capacity:
            capacity = int(count)
            continue
        attached = [native.process_identity(int(entries[i])) for i in range(count)]
        return {**details, "owner": owner, "attached": attached}
    raise RuntimeError("Console process snapshot exceeded fixture limit")


def install_close_recorder(path, nonce):
    """Return (callback, fd); caller must retain both while the fixture lives.

    Only CTRL_CLOSE_EVENT is recorded. Returning FALSE preserves the Windows
    default close behavior; this is evidence collection, not a close inhibitor.
    The handler uses a preopened file and a preencoded line, never console I/O.
    It must be reinstalled after AttachConsole/AllocConsole/FreeConsole.
    """
    if not isinstance(nonce, str) or not nonce:
        raise ValueError("A test registration nonce is required")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND | os.O_BINARY, 0o600)
    os.set_inheritable(fd, False)
    payload = (json.dumps({"event": CTRL_CLOSE_EVENT, "nonce": nonce,
                           "pid": os.getpid()}, ensure_ascii=True) + "\n").encode("utf-8")

    @_HANDLER
    def record(event):
        if event == CTRL_CLOSE_EVENT:
            try:
                os.write(fd, payload)
                os.fsync(fd)
            except OSError:
                # Missing evidence makes the test fail; never prevent close.
                pass
        return False

    if not _SetConsoleCtrlHandler(record, True):
        error = ctypes.get_last_error()
        os.close(fd)
        ctypes.set_last_error(error)
        native._raise("SetConsoleCtrlHandler")
    return record, fd


def close_verified_console(snapshot, registered_nonce, expected_nonce):
    """Post WM_CLOSE only to a still-matching, registered visible console.

    True means queued, not closed. The test must separately require event 2,
    attached-process exits, window disappearance and surviving Worker evidence.
    The caller must establish exclusive fixture ownership of attached members.
    """
    if not isinstance(registered_nonce, str) or not registered_nonce or registered_nonce != expected_nonce:
        return False
    if not isinstance(snapshot, dict):
        return False
    hwnd = snapshot.get("hwnd")
    if type(hwnd) is not int or hwnd <= 0 or hwnd == 0xFFFF or snapshot.get("visible") is not True:
        return False
    owner = snapshot.get("owner")
    if not isinstance(owner, dict) or not all(key in owner for key in ("pid", "create_time", "exe")):
        return False
    if not window_exists(hwnd):
        return False
    try:
        with native.opened_process(owner["pid"]) as process:
            actual = native._running_identity(process)
            if actual is None or not native._matches(owner, actual):
                return False
            details = _window_details(hwnd)
            if (details["owner_pid"] != owner["pid"] or
                    details["class"] != snapshot.get("class") or not details["visible"]):
                return False
            # No PID reopen and no broadcast. The original owner handle remains
            # open through the message post; callers never supply a window title.
            if not _PostMessageW(hwnd, WM_CLOSE, 0, 0):
                native._raise("PostMessageW(WM_CLOSE)")
            return True
    except ProcessLookupError:
        return False


class ProcessObservation:
    """A test-owned retained OS handle with the small Popen interface we need.

    Construct while the registered process is alive. close() releases this
    handle only; it never terminates the process. No Job handle is retained.
    """

    def __init__(self, expected):
        self._handle = None
        self.returncode = None
        if not isinstance(expected, dict) or not all(key in expected for key in ("pid", "create_time", "exe")):
            raise ValueError("Full fixture identity is required")
        self.expected = dict(expected)
        self.pid = expected["pid"]
        handle = native._OpenProcess(native.PROCESS_QUERY_LIMITED_INFORMATION |
                                     native.SYNCHRONIZE | native.PROCESS_TERMINATE,
                                     False, int(self.pid))
        if not handle:
            native._raise("OpenProcess(ProcessObservation)")
        try:
            actual = native._running_identity(handle)
            if actual is None or not native._matches(expected, actual):
                raise ValueError("Observed fixture identity mismatched or already exited")
            self._handle = handle
        except BaseException:
            native.close_handle(handle)
            raise

    def _require_handle(self):
        if not self._handle:
            raise RuntimeError("ProcessObservation is closed")
        return self._handle

    def _read_exit_code(self):
        code = wintypes.DWORD()
        if not _GetExitCodeProcess(self._require_handle(), ctypes.byref(code)):
            native._raise("GetExitCodeProcess")
        self.returncode = int(code.value)
        return self.returncode

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        result = native._WaitForSingleObject(self._require_handle(), 0)
        if result == native.WAIT_OBJECT_0:
            return self._read_exit_code()
        if result == native.WAIT_TIMEOUT:
            return None
        native._raise("WaitForSingleObject(ProcessObservation.poll)")

    def wait(self, timeout=None):
        if self.returncode is not None:
            return self.returncode
        milliseconds = 0xFFFFFFFF if timeout is None else min(0xFFFFFFFE, max(0, math.ceil(timeout * 1000)))
        result = native._WaitForSingleObject(self._require_handle(), milliseconds)
        if result == native.WAIT_OBJECT_0:
            return self._read_exit_code()
        if result == native.WAIT_TIMEOUT:
            raise subprocess.TimeoutExpired(["ProcessObservation", str(self.pid)], timeout)
        native._raise("WaitForSingleObject(ProcessObservation.wait)")

    def terminate(self, exit_code=91):
        handle = self._require_handle()
        actual = native._running_identity(handle)
        if actual is None:
            self.poll()
            return False
        if not native._matches(self.expected, actual):
            raise ValueError("Retained fixture handle identity mismatch")
        if not native._TerminateProcess(handle, int(exit_code)):
            if not native._alive_handle(handle):
                self.poll()
                return False
            native._raise("TerminateProcess(ProcessObservation)")
        return True

    def close(self):
        if self._handle:
            handle, self._handle = self._handle, None
            native.close_handle(handle)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
