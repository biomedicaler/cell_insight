"""Windows-only ctypes primitives for P1-00 validation, not production code.

No third-party imports, model imports, process launches, or side effects at import.
Handles returned here are deliberately non-inheritable and must be closed by the
caller. Closing the last kill-job handle terminates its members, including the
caller when it assigned itself. The harness must only control its own fixtures.

Process identity uses the exact 100-ns Windows creation FILETIME, not a rounded
timestamp. Task IDs/nonces are an additional application-level check: Windows
does not expose them through these APIs. Do not treat this module as a sandbox.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
from contextlib import contextmanager


if os.name != "nt":
    raise RuntimeError("P1-00 native lifecycle validation requires Windows")

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SYNCHRONIZE = 0x00100000
HANDLE_FLAG_INHERIT = 0x00000001
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x00000800
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_BASIC_PROCESS_ID_LIST = 3
WAIT_OBJECT_0 = 0
WAIT_TIMEOUT = 258
WAIT_FAILED = 0xFFFFFFFF
ERROR_MORE_DATA = 234
ERROR_ALREADY_EXISTS = 183


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_ulonglong)
        for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
        )
    ]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class JOBOBJECT_EXTENDED_LIMITS(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _bind(name, args, result):
    function = getattr(kernel32, name)
    function.argtypes = args
    function.restype = result
    return function


_CreateJobObjectW = _bind("CreateJobObjectW", [ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE)
_SetInformationJobObject = _bind("SetInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL)
_QueryInformationJobObject = _bind("QueryInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL)
_AssignProcessToJobObject = _bind("AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL)
_IsProcessInJob = _bind("IsProcessInJob", [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)], wintypes.BOOL)
_SetHandleInformation = _bind("SetHandleInformation", [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD], wintypes.BOOL)
_GetHandleInformation = _bind("GetHandleInformation", [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL)
_CloseHandle = _bind("CloseHandle", [wintypes.HANDLE], wintypes.BOOL)
_GetCurrentProcess = _bind("GetCurrentProcess", [], wintypes.HANDLE)
_GetConsoleWindow = _bind("GetConsoleWindow", [], wintypes.HWND)
_OpenProcess = _bind("OpenProcess", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE)
_GetProcessId = _bind("GetProcessId", [wintypes.HANDLE], wintypes.DWORD)
_GetProcessTimes = _bind("GetProcessTimes", [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4, wintypes.BOOL)
_QueryFullProcessImageNameW = _bind("QueryFullProcessImageNameW", [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL)
_WaitForSingleObject = _bind("WaitForSingleObject", [wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD)
_TerminateProcess = _bind("TerminateProcess", [wintypes.HANDLE, wintypes.UINT], wintypes.BOOL)


def _raise(api):
    code = ctypes.get_last_error()
    raise OSError(code, f"{api} failed: {ctypes.FormatError(code).strip()}", None, code)


def close_handle(handle):
    """Close an owned handle; never pass GetCurrentProcess's pseudo-handle."""
    if handle and not _CloseHandle(handle):
        _raise("CloseHandle")


def set_non_inheritable(handle):
    if not _SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0):
        _raise("SetHandleInformation")


def handle_flags(handle):
    flags = wintypes.DWORD()
    if not _GetHandleInformation(handle, ctypes.byref(flags)):
        _raise("GetHandleInformation")
    return int(flags.value)


def create_kill_job(name=None, allow_breakaway=False):
    """Create a fresh kill-on-close job with a non-inheritable handle.

    Existing named jobs are rejected, rather than changing a possibly unrelated
    job's limits. allow_breakaway is only for the fake-host comparison; Worker
    jobs should use the False default. The caller owns the returned handle.
    """
    ctypes.set_last_error(0)
    handle = _CreateJobObjectW(None, name)
    if not handle:
        _raise("CreateJobObjectW")
    if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
        close_handle(handle)
        raise FileExistsError(f"Refusing to reuse existing Job Object {name!r}")
    try:
        set_non_inheritable(handle)
        limits = JOBOBJECT_EXTENDED_LIMITS()
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if allow_breakaway:
            limits.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_BREAKAWAY_OK
        if not _SetInformationJobObject(handle, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                                        ctypes.byref(limits), ctypes.sizeof(limits)):
            _raise("SetInformationJobObject")
        return handle
    except BaseException:
        close_handle(handle)
        raise


@contextmanager
def opened_process(pid, extra_access=0):
    handle = _OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE | extra_access,
                          False, int(pid))
    if not handle:
        if ctypes.get_last_error() == 87:
            raise ProcessLookupError(87, "OpenProcess: PID no longer exists", None, 87)
        _raise("OpenProcess")
    try:
        yield handle
    finally:
        close_handle(handle)


def assign_job(job, pid=None):
    """Assign the calling process, or an explicitly owned fixture PID, to job."""
    if pid is None or int(pid) == os.getpid():
        if not _AssignProcessToJobObject(job, _GetCurrentProcess()):
            _raise("AssignProcessToJobObject(current)")
    else:
        with opened_process(pid, PROCESS_SET_QUOTA | PROCESS_TERMINATE) as process:
            if not _AssignProcessToJobObject(job, process):
                _raise("AssignProcessToJobObject")


def in_job(pid=None, job=None):
    """Return membership in the specific job, or in any job when job is None."""
    result = wintypes.BOOL()
    if pid is None or int(pid) == os.getpid():
        if not _IsProcessInJob(_GetCurrentProcess(), job, ctypes.byref(result)):
            _raise("IsProcessInJob(current)")
    else:
        with opened_process(pid) as process:
            if not _IsProcessInJob(process, job, ctypes.byref(result)):
                _raise("IsProcessInJob")
    return bool(result.value)


def get_console_window():
    """Return the calling process console HWND, or 0 when no console exists."""
    return int(_GetConsoleWindow() or 0)


def job_process_ids(job):
    """Snapshot current Job member PIDs; callers must separately check identity."""
    capacity = 16
    while capacity <= 65536:
        class ProcessList(ctypes.Structure):
            _fields_ = [("NumberOfAssignedProcesses", wintypes.DWORD),
                        ("NumberOfProcessIdsInList", wintypes.DWORD),
                        ("ProcessIdList", ctypes.c_size_t * capacity)]
        result = ProcessList()
        if _QueryInformationJobObject(job, JOB_OBJECT_BASIC_PROCESS_ID_LIST,
                                      ctypes.byref(result), ctypes.sizeof(result), None):
            return [int(result.ProcessIdList[i])
                    for i in range(result.NumberOfProcessIdsInList)]
        if ctypes.get_last_error() != ERROR_MORE_DATA:
            _raise("QueryInformationJobObject")
        capacity *= 2
    raise RuntimeError("Job membership snapshot exceeded fixture limit")


def _identity_from_handle(process):
    creation, exit_time, kernel, user = (wintypes.FILETIME() for _ in range(4))
    if not _GetProcessTimes(process, ctypes.byref(creation), ctypes.byref(exit_time),
                            ctypes.byref(kernel), ctypes.byref(user)):
        _raise("GetProcessTimes")
    count = wintypes.DWORD(32768)
    path = ctypes.create_unicode_buffer(count.value)
    if not _QueryFullProcessImageNameW(process, 0, path, ctypes.byref(count)):
        _raise("QueryFullProcessImageNameW")
    pid = _GetProcessId(process)
    if not pid:
        _raise("GetProcessId")
    return {"pid": int(pid),
            "create_time": str((creation.dwHighDateTime << 32) | creation.dwLowDateTime),
            "exe": path.value}


def process_identity(pid=None):
    with opened_process(os.getpid() if pid is None else pid) as process:
        return _identity_from_handle(process)


def _matches(expected, actual):
    # All three fields are required; deliberately reject PID-only control.
    return (isinstance(expected, dict)
            and isinstance(expected.get("pid"), int)
            and isinstance(expected.get("create_time"), str)
            and bool(expected.get("exe"))
            and expected["pid"] == actual["pid"]
            and expected["create_time"] == actual["create_time"]
            and os.path.normcase(os.path.normpath(expected["exe"]))
            == os.path.normcase(os.path.normpath(actual["exe"])))


def _alive_handle(process):
    result = _WaitForSingleObject(process, 0)
    if result == WAIT_FAILED:
        _raise("WaitForSingleObject")
    return result == WAIT_TIMEOUT


def _running_identity(process):
    """An exited process may still have an open handle but no queryable image."""
    if not _alive_handle(process):
        return None
    try:
        actual = _identity_from_handle(process)
    except OSError:
        # Exit can race the image query. Only a signaled handle proves exit;
        # never interpret an image-query error alone as successful cleanup.
        result = _WaitForSingleObject(process, 1000)
        if result == WAIT_OBJECT_0:
            return None
        raise
    return actual if _alive_handle(process) else None


def identity_match(expected):
    """Read-only identity check; False includes missing/inaccessible identity.

    Never use this boolean then terminate by PID: terminate_verified rechecks on
    the same handle used for the terminating API call.
    """
    try:
        with opened_process(expected["pid"]) as process:
            actual = _running_identity(process)
            return actual is not None and _matches(expected, actual)
    except (OSError, KeyError, TypeError, ValueError):
        return False


def is_alive(expected):
    """Check that this exact process incarnation is still running."""
    try:
        with opened_process(expected["pid"]) as process:
            actual = _running_identity(process)
            return actual is not None and _matches(expected, actual)
    except ProcessLookupError:
        # Only OpenProcess error 87 denotes a vanished PID. Query failures,
        # access denied and other uncertainty must not masquerade as cleanup.
        return False
    except (KeyError, TypeError, ValueError):
        return False


def terminate_verified(expected, exit_code=91, timeout_ms=5000):
    """Terminate only a matching fixture identity, using one opened handle.

    Returns False for an identity mismatch or process already exited. Access or
    API failures propagate, so the harness cannot call uncertain cleanup PASS.
    The caller must first verify task/nonce ownership outside this primitive.
    """
    if not isinstance(expected, dict) or not all(k in expected for k in ("pid", "create_time", "exe")):
        raise ValueError("Full fixture identity is required; PID-only control is forbidden")
    with opened_process(expected["pid"], PROCESS_TERMINATE) as process:
        actual = _running_identity(process)
        if actual is None or not _matches(expected, actual):
            return False
        if not _TerminateProcess(process, int(exit_code)):
            if not _alive_handle(process):
                return False
            _raise("TerminateProcess")
        result = _WaitForSingleObject(process, int(timeout_ms))
        if result == WAIT_FAILED:
            _raise("WaitForSingleObject(after termination)")
        if result != WAIT_OBJECT_0:
            raise TimeoutError("Verified process did not exit within termination timeout")
        return True


def abi_sizes():
    """Expose struct sizes for the validation report without changing OS state."""
    return {"pointer": ctypes.sizeof(ctypes.c_void_p),
            "basic_limits": ctypes.sizeof(JOBOBJECT_BASIC_LIMIT_INFORMATION),
            "io_counters": ctypes.sizeof(IO_COUNTERS),
            "extended_limits": ctypes.sizeof(JOBOBJECT_EXTENDED_LIMITS)}
