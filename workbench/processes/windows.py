"""Windows ownership primitives and the fixed Workbench Worker launcher.

The Worker owns its non-inheritable kill-on-close Job handle. Backend processes
must not keep another Job handle alive. A self-assigned Job cannot be detached:
the Worker flushes its output and calls os._exit(), letting OS teardown close
the handle. This module deliberately exposes no close-current-job operation.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import UUID


PROCESS_TERMINATE = 0x0001
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SYNCHRONIZE = 0x00100000
HANDLE_FLAG_INHERIT = 1
WAIT_OBJECT_0, WAIT_ABANDONED, WAIT_TIMEOUT, WAIT_FAILED = 0, 128, 258, 0xFFFFFFFF
ERROR_MORE_DATA, ERROR_ALREADY_EXISTS = 234, 183
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_BASIC_PROCESS_ID_LIST = 9, 3

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True) if os.name == "nt" else None


def _bind(name, arguments, result):
    if kernel32 is None:
        def unavailable(*args):
            raise OSError("The Workbench process adapter requires Windows")
        return unavailable
    function = getattr(kernel32, name)
    function.argtypes, function.restype = arguments, result
    return function


class _IOCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _BasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BasicLimits), ("IoInfo", _IOCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


_CreateJob = _bind("CreateJobObjectW", [ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE)
_OpenJob = _bind("OpenJobObjectW", [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE)
_SetJobInfo = _bind("SetInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL)
_QueryJobInfo = _bind("QueryInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL)
_AssignJob = _bind("AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL)
_IsInJob = _bind("IsProcessInJob", [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)], wintypes.BOOL)
_SetHandleInfo = _bind("SetHandleInformation", [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD], wintypes.BOOL)
_GetHandleInfo = _bind("GetHandleInformation", [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL)
_CloseHandle = _bind("CloseHandle", [wintypes.HANDLE], wintypes.BOOL)
_GetCurrentProcess = _bind("GetCurrentProcess", [], wintypes.HANDLE)
_OpenProcess = _bind("OpenProcess", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE)
_GetProcessId = _bind("GetProcessId", [wintypes.HANDLE], wintypes.DWORD)
_GetProcessTimes = _bind("GetProcessTimes", [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4, wintypes.BOOL)
_QueryImage = _bind("QueryFullProcessImageNameW", [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL)
_Wait = _bind("WaitForSingleObject", [wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD)
_Terminate = _bind("TerminateProcess", [wintypes.HANDLE, wintypes.UINT], wintypes.BOOL)


def _raise(api):
    error = ctypes.get_last_error()
    raise OSError(error, f"{api}: {ctypes.FormatError(error).strip()}", None, error)


def _close(handle):
    if handle and not _CloseHandle(handle):
        _raise("CloseHandle")


def _non_inheritable(handle):
    if not _SetHandleInfo(handle, HANDLE_FLAG_INHERIT, 0):
        _raise("SetHandleInformation")


def _handle_flags(handle):
    flags = wintypes.DWORD()
    if not _GetHandleInfo(handle, ctypes.byref(flags)):
        _raise("GetHandleInformation")
    return int(flags.value)


def _validate_pid(pid):
    if type(pid) is not int or not 0 < pid <= 0xFFFFFFFF:
        raise ValueError("A positive Windows PID is required")


@contextmanager
def _opened_process(pid, extra_access=0):
    _validate_pid(pid)
    handle = _OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE | extra_access, False, pid)
    if not handle:
        if ctypes.get_last_error() == 87:
            raise ProcessLookupError(87, "Process no longer exists", None, 87)
        _raise("OpenProcess")
    try:
        yield handle
    finally:
        _close(handle)


def _is_alive(handle):
    result = _Wait(handle, 0)
    if result == WAIT_FAILED:
        _raise("WaitForSingleObject")
    if result not in (WAIT_OBJECT_0, WAIT_TIMEOUT):
        raise OSError("Unexpected process wait status")
    return result == WAIT_TIMEOUT


def _in_job_handle(process, job):
    result = wintypes.BOOL()
    if not _IsInJob(process, job, ctypes.byref(result)):
        _raise("IsProcessInJob")
    return bool(result.value)


def in_job(pid=None, job=None):
    if pid is None or pid == os.getpid():
        return _in_job_handle(_GetCurrentProcess(), job)
    with _opened_process(pid) as process:
        return _in_job_handle(process, job)


def job_tree_exited(task_id: str, attempt_nonce: str) -> bool | None:
    """Query one exact named Job AFTER its registered root has exited.

    True means the Job is gone or has no members, False means members remain,
    and None means OS evidence is unavailable. This MUST NOT be called for a
    live/unknown root: keeping an extra handle alive could delay kill-on-close.
    The transient query handle is closed before returning, never retained by
    the backend. A missing name alone does not prove an unregistered root died.
    """
    for value in (task_id, attempt_nonce):
        if type(value) is not str or str(UUID(value)) != value:
            raise ValueError("Job identity requires canonical Task and attempt UUIDs")
    name = f"Local\\CellInsightWorkbench.Worker.{task_id}.{attempt_nonce}"
    handle = _OpenJob(0x0004, False, name)  # JOB_OBJECT_QUERY; no terminate rights.
    if not handle:
        return True if ctypes.get_last_error() == 2 else None
    result = None
    try:
        _non_inheritable(handle)
        capacity = 16
        while capacity <= 65536:
            class ProcessList(ctypes.Structure):
                _fields_ = [("assigned", wintypes.DWORD), ("listed", wintypes.DWORD),
                            ("pids", ctypes.c_size_t * capacity)]
            members = ProcessList()
            if _QueryJobInfo(handle, JOB_OBJECT_BASIC_PROCESS_ID_LIST,
                             ctypes.byref(members), ctypes.sizeof(members), None):
                result = members.listed == 0
                break
            if ctypes.get_last_error() != ERROR_MORE_DATA:
                break
            capacity *= 2
    except OSError:
        result = None
    finally:
        try:
            _close(handle)
        except OSError:
            result = None
    return result


class WorkerJob:
    """Own the current Worker and its future descendants, with no breakaway.

    Construct only inside the dedicated Worker. cleanup_children() is bounded
    and checks membership on the same handle it terminates, so PID reuse cannot
    target an unrelated process. It never terminates the current Worker.
    """
    def __init__(self, task_id: str, attempt_nonce: str):
        for value in (task_id, attempt_nonce):
            if type(value) is not str or str(UUID(value)) != value:
                raise ValueError("Job identity requires canonical Task and attempt UUIDs")
        self.name = f"Local\\CellInsightWorkbench.Worker.{task_id}.{attempt_nonce}"
        self.owner_pid = os.getpid()
        ctypes.set_last_error(0)
        handle = _CreateJob(None, self.name)
        if not handle:
            _raise("CreateJobObjectW")
        if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
            _close(handle)
            raise FileExistsError("Worker Job already exists for this attempt")
        try:
            _non_inheritable(handle)
            limits = _ExtendedLimits()
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not _SetJobInfo(handle, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits)):
                _raise("SetInformationJobObject")
            if not _AssignJob(handle, _GetCurrentProcess()):
                _raise("AssignProcessToJobObject")
        except BaseException:
            _close(handle)  # Assignment was not successful; current process is not a member.
            raise
        self._handle = handle

    @property
    def handle_flags(self):
        return _handle_flags(self._handle)

    def _check_owner(self):
        if os.getpid() != self.owner_pid:
            raise RuntimeError("Worker Job can only be operated by its creator")

    def members(self):
        self._check_owner()
        capacity = 16
        while capacity <= 65536:
            class ProcessList(ctypes.Structure):
                _fields_ = [("assigned", wintypes.DWORD), ("listed", wintypes.DWORD),
                            ("pids", ctypes.c_size_t * capacity)]
            result = ProcessList()
            if _QueryJobInfo(self._handle, JOB_OBJECT_BASIC_PROCESS_ID_LIST, ctypes.byref(result), ctypes.sizeof(result), None):
                return [int(result.pids[index]) for index in range(result.listed)]
            if ctypes.get_last_error() != ERROR_MORE_DATA:
                _raise("QueryInformationJobObject")
            capacity *= 2
        raise RuntimeError("Worker Job exceeded supported process count")

    def cleanup_children(self, timeout=5.0):
        self._check_owner()
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not 0 < timeout <= 60:
            raise ValueError("Cleanup timeout must be positive and at most 60 seconds")
        self.cleanup_error = None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            children = [pid for pid in self.members() if pid != self.owner_pid]
            if not children:
                self.cleanup_error = None
                return True
            for pid in children:
                if time.monotonic() >= deadline:
                    return False
                try:
                    with _opened_process(pid, PROCESS_TERMINATE) as process:
                        if not _is_alive(process):
                            continue
                        # Membership is authority here; no bare PID termination.
                        if not _in_job_handle(process, self._handle):
                            continue
                        if not _Terminate(process, 91) and _is_alive(process):
                            _raise("TerminateProcess(Job child)")
                        remaining = max(0, min(100, int((deadline - time.monotonic()) * 1000)))
                        if _Wait(process, remaining) == WAIT_FAILED:
                            _raise("WaitForSingleObject(Job child)")
                except ProcessLookupError:
                    continue
                except OSError as error:
                    # Teardown can leave conhost briefly queryable but refuse
                    # termination. Keep this unresolved, process other members
                    # and re-enumerate within the original deadline. Neither an
                    # access error nor a missed PID is treated as child exit.
                    self.cleanup_error = str(error)
                    continue
            time.sleep(min(0.02, max(0, deadline - time.monotonic())))
        return not any(pid != self.owner_pid for pid in self.members())


def worker_creation_flags():
    """G0 contract: hiding alone does not detach an inherited host Job."""
    if os.name != "nt":
        raise OSError("The Workbench Worker requires Windows")
    flags = subprocess.CREATE_NO_WINDOW
    if in_job():
        flags |= subprocess.CREATE_BREAKAWAY_FROM_JOB
    return flags


def launch_worker(launch, workspace):
    """Fixed trusted launcher; never accepts script, argv, shell or env input.

    The caller first persists its launch intent/reservation. Spawn failures are
    propagated, never retried with weaker creation flags. This does not write
    start authorization, wait for ready or touch SQLite.
    """
    from workbench.contracts import LaunchFile
    from workbench.paths import WorkspacePaths
    from workbench.worker_io import AttemptFiles

    launch = LaunchFile.model_validate(launch.model_dump(mode="json"))
    workspace = workspace if isinstance(workspace, WorkspacePaths) else WorkspacePaths(workspace)
    executable = Path(sys.executable).resolve(strict=True)
    code_root = Path(__file__).resolve().parents[2]
    if Path(launch.executable).resolve(strict=True) != executable or Path(launch.cwd).resolve(strict=True) != code_root:
        raise ValueError("Worker interpreter and cwd must match this installed Workbench")
    files = AttemptFiles(workspace, launch.task_id, launch.attempt_nonce)
    persisted = files.load_launch()
    if persisted.model_dump(mode="json") != launch.model_dump(mode="json"):
        raise ValueError("Persisted launch differs from registered launch intent")
    files.read_submission(launch)
    directory = workspace.resolve(files.relative, must_exist=True, for_write=True)
    if Path(launch.task_dir).resolve(strict=True) != directory:
        raise ValueError("Worker task directory does not match its Task and attempt")
    args = [str(executable), "-B", "-u", "-m", "workbench.worker", "--workspace", str(workspace.root),
            "--task-id", launch.task_id, "--attempt-nonce", launch.attempt_nonce]
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    with workspace.resolve(directory.relative_to(workspace.root) / "stdout.log", for_write=True).open("ab", buffering=0) as out, \
            workspace.resolve(directory.relative_to(workspace.root) / "stderr.log", for_write=True).open("ab", buffering=0) as err:
        return subprocess.Popen(args, executable=str(executable), cwd=code_root, env=environment,
                                stdin=subprocess.DEVNULL, stdout=out, stderr=err, shell=False,
                                close_fds=True, creationflags=worker_creation_flags())
