"""Suspended-start Windows JobObject guard for this verifier's process tree."""

import ctypes
from ctypes import wintypes as w
from pathlib import Path
import subprocess
import sys

CREATE_SUSPENDED = 0x00000004
KILL_ON_JOB_CLOSE = 0x00002000


def identity_equal(left, right):
    return (
        left["pid"] == right["pid"]
        and left["creation_ticks"] == right["creation_ticks"]
        and str(Path(left["image"]).resolve()).casefold()
        == str(Path(right["image"]).resolve()).casefold()
    )


class Basic(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_longlong),
        ("job_time", ctypes.c_longlong),
        ("flags", w.DWORD),
        ("minimum_working_set", ctypes.c_size_t),
        ("maximum_working_set", ctypes.c_size_t),
        ("active_process_limit", w.DWORD),
        ("affinity", ctypes.c_size_t),
        ("priority", w.DWORD),
        ("scheduling", w.DWORD),
    ]


class IO(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_ulonglong)
        for name in (
            "read_ops",
            "write_ops",
            "other_ops",
            "read_bytes",
            "write_bytes",
            "other_bytes",
        )
    ]


class Extended(ctypes.Structure):
    _fields_ = [
        ("basic", Basic),
        ("io", IO),
        ("process_memory", ctypes.c_size_t),
        ("job_memory", ctypes.c_size_t),
        ("peak_process_memory", ctypes.c_size_t),
        ("peak_job_memory", ctypes.c_size_t),
    ]


class OwnedProcess:
    def __init__(self, command, cwd, stdout, stderr):
        if sys.platform != "win32":
            raise RuntimeError("This frozen process-tree controller requires Windows")
        self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        prototypes = {
            "CreateJobObjectW": ([ctypes.c_void_p, w.LPCWSTR], w.HANDLE),
            "SetInformationJobObject": (
                [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD],
                w.BOOL,
            ),
            "AssignProcessToJobObject": ([w.HANDLE, w.HANDLE], w.BOOL),
            "TerminateJobObject": ([w.HANDLE, w.UINT], w.BOOL),
            "TerminateProcess": ([w.HANDLE, w.UINT], w.BOOL),
            "GetProcessId": ([w.HANDLE], w.DWORD),
            "GetProcessTimes": (
                [
                    w.HANDLE,
                    ctypes.POINTER(w.FILETIME),
                    ctypes.POINTER(w.FILETIME),
                    ctypes.POINTER(w.FILETIME),
                    ctypes.POINTER(w.FILETIME),
                ],
                w.BOOL,
            ),
            "QueryFullProcessImageNameW": (
                [w.HANDLE, w.DWORD, w.LPWSTR, ctypes.POINTER(w.DWORD)],
                w.BOOL,
            ),
            "CloseHandle": ([w.HANDLE], w.BOOL),
        }
        for name, (args, result) in prototypes.items():
            function = getattr(self.k, name)
            function.argtypes = args
            function.restype = result
        self.job = self.k.CreateJobObjectW(None, None)
        if not self.job:
            raise ctypes.WinError(ctypes.get_last_error())
        self.process = None
        try:
            limits = Extended()
            limits.basic.flags = KILL_ON_JOB_CLOSE
            self.check(
                self.k.SetInformationJobObject(
                    self.job, 9, ctypes.byref(limits), ctypes.sizeof(limits)
                )
            )
            # Assign before the first user-mode instruction, so a venv launcher
            # cannot spawn an unowned descendant in a start/assign race.
            self.process = subprocess.Popen(
                command,
                cwd=cwd,
                stdout=stdout,
                stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW | CREATE_SUSPENDED,
                close_fds=True,
            )
            self.handle = w.HANDLE(int(self.process._handle))
            self.identity = self.inspect()
            if (
                self.identity["pid"] != self.process.pid
                or str(Path(self.identity["image"]).resolve()).casefold()
                != str(Path(command[0]).resolve()).casefold()
            ):
                raise RuntimeError(
                    "New suspended process identity does not match pinned Python"
                )
            self.check(self.k.AssignProcessToJobObject(self.job, self.handle))
            nt = ctypes.WinDLL("ntdll")
            nt.NtResumeProcess.argtypes = [w.HANDLE]
            nt.NtResumeProcess.restype = ctypes.c_long
            if nt.NtResumeProcess(self.handle) < 0:
                raise RuntimeError(
                    "Could not resume owned process after JobObject assignment"
                )
        except BaseException:
            if self.process is not None and self.process.poll() is None:
                # Before successful assignment/resume this is still the exact
                # newly created suspended handle and cannot have descendants.
                self.k.TerminateProcess(self.handle, 91)
                self.process.wait(timeout=15)
            self.close()
            raise

    @staticmethod
    def check(success):
        if not success:
            raise ctypes.WinError(ctypes.get_last_error())

    def inspect(self):
        times = [w.FILETIME() for _ in range(4)]
        self.check(
            self.k.GetProcessTimes(self.handle, *(ctypes.byref(x) for x in times))
        )
        size = w.DWORD(32768)
        buffer = ctypes.create_unicode_buffer(size.value)
        self.check(
            self.k.QueryFullProcessImageNameW(
                self.handle, 0, buffer, ctypes.byref(size)
            )
        )
        return {
            "pid": int(self.k.GetProcessId(self.handle)),
            "creation_ticks": int(times[0].dwLowDateTime)
            | (int(times[0].dwHighDateTime) << 32),
            "image": buffer.value,
        }

    def terminate(self):
        if self.process.poll() is None:
            if not identity_equal(self.identity, self.inspect()):
                raise RuntimeError(
                    "Owned process identity changed; refusing termination"
                )
            self.check(self.k.TerminateJobObject(self.job, 92))
            self.process.wait(timeout=15)

    def close(self):
        if self.job:
            # Private JobObject owns only this proof worker and descendants.
            self.k.CloseHandle(self.job)
            self.job = None
