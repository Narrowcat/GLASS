"""Read-only, one-second Windows/NVML telemetry for an owned WBPP API process.

Usage: python benchmarks/wbpp_live_probe.py --pid PID --job JOBDIR --out PROBEDIR
Python: sample(owned_pid, jobdir) or LiveProbe(owned_pid, jobdir).sample().

No subprocesses, GPU operators, pixel files, audit sidecars or science writes.
CPU percentages use interval deltas (the first sample is null); process CPU is
normalized to total logical CPU capacity. Process-tree cumulative counters sum
currently observed processes, so exiting processes can reduce those totals.
Sampling errors are explicit null/error values, not actions on the observed job.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes as wt
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import tempfile
import time


MAX_JOB_BYTES = 4 * 1024**2
TERMINAL = {"succeeded", "failed", "timed_out", "cancelled", "rejected"}


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", wt.DWORD), ("load", wt.DWORD),
                *[(name, ctypes.c_uint64) for name in (
                    "total_physical", "available_physical", "total_pagefile", "available_pagefile",
                    "total_virtual", "available_virtual", "available_extended_virtual")]]


class ProcessEntry(ctypes.Structure):
    _fields_ = [("size", wt.DWORD), ("usage", wt.DWORD), ("pid", wt.DWORD),
                ("heap_id", ctypes.c_size_t), ("module_id", wt.DWORD), ("threads", wt.DWORD),
                ("parent_pid", wt.DWORD), ("priority", wt.LONG), ("flags", wt.DWORD),
                ("exe", wt.WCHAR * 260)]


class ProcessMemory(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("page_faults", wt.DWORD),
                *[(name, ctypes.c_size_t) for name in (
                    "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                    "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile", "private_bytes")]]


class IOCounters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "read_operations", "write_operations", "other_operations", "read_bytes", "write_bytes", "other_bytes")]


def _ticks(value):
    return (int(value.dwHighDateTime) << 32) | int(value.dwLowDateTime)


def _bind(library, name, args, result):
    function = getattr(library, name)
    function.argtypes, function.restype = args, result
    return function


def _check(ok):
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())


class Win32:
    def __init__(self):
        if os.name != "nt":
            raise OSError("Win32 telemetry requires Windows")
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.psapi = ctypes.WinDLL("psapi", use_last_error=True)
        pointer = ctypes.POINTER
        self.system_times = _bind(self.kernel, "GetSystemTimes", [pointer(wt.FILETIME)] * 3, wt.BOOL)
        self.memory_status = _bind(self.kernel, "GlobalMemoryStatusEx", [pointer(MemoryStatus)], wt.BOOL)
        self.snapshot = _bind(self.kernel, "CreateToolhelp32Snapshot", [wt.DWORD, wt.DWORD], wt.HANDLE)
        self.first = _bind(self.kernel, "Process32FirstW", [wt.HANDLE, pointer(ProcessEntry)], wt.BOOL)
        self.next = _bind(self.kernel, "Process32NextW", [wt.HANDLE, pointer(ProcessEntry)], wt.BOOL)
        self.open_process = _bind(self.kernel, "OpenProcess", [wt.DWORD, wt.BOOL, wt.DWORD], wt.HANDLE)
        self.close_handle = _bind(self.kernel, "CloseHandle", [wt.HANDLE], wt.BOOL)
        self.process_times = _bind(self.kernel, "GetProcessTimes", [wt.HANDLE] + [pointer(wt.FILETIME)] * 4, wt.BOOL)
        self.process_memory = _bind(self.psapi, "GetProcessMemoryInfo", [wt.HANDLE, pointer(ProcessMemory), wt.DWORD], wt.BOOL)
        self.process_io = _bind(self.kernel, "GetProcessIoCounters", [wt.HANDLE, pointer(IOCounters)], wt.BOOL)
        self.create_file = _bind(self.kernel, "CreateFileW",
            [wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE], wt.HANDLE)
        self.file_size = _bind(self.kernel, "GetFileSizeEx", [wt.HANDLE, pointer(ctypes.c_int64)], wt.BOOL)
        self.read_file = _bind(self.kernel, "ReadFile",
            [wt.HANDLE, ctypes.c_void_p, wt.DWORD, pointer(wt.DWORD), ctypes.c_void_p], wt.BOOL)

    def system(self):
        idle, kernel, user = wt.FILETIME(), wt.FILETIME(), wt.FILETIME()
        _check(self.system_times(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)))
        memory = MemoryStatus()
        memory.length = ctypes.sizeof(memory)
        _check(self.memory_status(ctypes.byref(memory)))
        return {"idle_ticks": _ticks(idle), "total_ticks": _ticks(kernel) + _ticks(user),
                "physical_total_bytes": memory.total_physical,
                "physical_available_bytes": memory.available_physical, "memory_load_percent": memory.load}

    def tree(self, owned_pid):
        handle = self.snapshot(0x2, 0)  # TH32CS_SNAPPROCESS; no process is suspended.
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        entries = {}
        try:
            entry = ProcessEntry()
            entry.size = ctypes.sizeof(entry)
            valid = self.first(handle, ctypes.byref(entry))
            while valid:
                entries[int(entry.pid)] = {"pid": int(entry.pid), "parent_pid": int(entry.parent_pid),
                                           "name": entry.exe}
                valid = self.next(handle, ctypes.byref(entry))
        finally:
            self.close_handle(handle)
        if owned_pid not in entries:
            raise ProcessLookupError(f"owned API PID {owned_pid} is no longer present")
        children = {}
        for entry in entries.values():
            children.setdefault(entry["parent_pid"], []).append(entry["pid"])
        selected, pending = [], [owned_pid]
        seen = set()
        while pending:
            pid = pending.pop(0)
            if pid in seen:
                continue
            seen.add(pid)
            selected.append(entries[pid])
            pending.extend(children.get(pid, []))
        return selected

    def process(self, pid):
        handle = self.open_process(0x1000 | 0x10, False, pid)  # QUERY_LIMITED_INFORMATION | VM_READ
        _check(handle)
        try:
            created, exited, kernel, user = (wt.FILETIME() for _ in range(4))
            _check(self.process_times(handle, ctypes.byref(created), ctypes.byref(exited),
                                      ctypes.byref(kernel), ctypes.byref(user)))
            memory = ProcessMemory()
            memory.cb = ctypes.sizeof(memory)
            _check(self.process_memory(handle, ctypes.byref(memory), memory.cb))
            io = IOCounters()
            _check(self.process_io(handle, ctypes.byref(io)))
            return {"creation_ticks": _ticks(created), "cpu_ticks": _ticks(kernel) + _ticks(user),
                    "working_set_bytes": memory.working_set, "private_bytes": memory.private_bytes,
                    "page_faults": memory.page_faults,
                    **{name: int(getattr(io, name)) for name, _ in IOCounters._fields_}}
        finally:
            self.close_handle(handle)

    def job(self, jobdir):
        # Use all sharing flags and retain the handle only for the actual read.
        # MoveFileEx replacement can still reject an open destination on some
        # Windows filesystems; JSON parsing must happen after CloseHandle.
        handle = self.create_file(str(Path(jobdir) / "job.json"), 0x80000000, 7, None, 3, 0x80, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            size = ctypes.c_int64()
            _check(self.file_size(handle, ctypes.byref(size)))
            if not 0 < size.value <= MAX_JOB_BYTES:
                raise ValueError(f"job.json size {size.value} exceeds lightweight-state limit {MAX_JOB_BYTES}")
            buffer = ctypes.create_string_buffer(size.value)
            read = wt.DWORD()
            _check(self.read_file(handle, buffer, size.value, ctypes.byref(read), None))
            data = buffer.raw[:read.value]
        finally:
            self.close_handle(handle)
        return summarize_job(json.loads(data))


class Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class GPUMemory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("total", "free", "used")]


class NVML:
    def __init__(self):
        self.library = ctypes.CDLL(r"C:\Windows\System32\nvml.dll")
        self.error = _bind(self.library, "nvmlErrorString", [ctypes.c_int], ctypes.c_char_p)
        self.init = _bind(self.library, "nvmlInit_v2", [], ctypes.c_int)
        self.shutdown = _bind(self.library, "nvmlShutdown", [], ctypes.c_int)
        self.count = _bind(self.library, "nvmlDeviceGetCount_v2", [ctypes.POINTER(ctypes.c_uint)], ctypes.c_int)
        self.handle = _bind(self.library, "nvmlDeviceGetHandleByIndex_v2",
                            [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int)
        self.util = _bind(self.library, "nvmlDeviceGetUtilizationRates",
                          [ctypes.c_void_p, ctypes.POINTER(Utilization)], ctypes.c_int)
        self.memory = _bind(self.library, "nvmlDeviceGetMemoryInfo",
                            [ctypes.c_void_p, ctypes.POINTER(GPUMemory)], ctypes.c_int)
        self._check(self.init())
        self.active = True

    def _check(self, status):
        if status:
            raise OSError(f"NVML {status}: {self.error(status).decode(errors='replace')}")

    def sample(self):
        count = ctypes.c_uint()
        self._check(self.count(ctypes.byref(count)))
        output = []
        for index in range(count.value):
            record = {"index": index, "gpu_util_percent": None, "memory_util_percent": None,
                      "vram_used_bytes": None, "vram_total_bytes": None, "errors": []}
            try:
                handle = ctypes.c_void_p()
                self._check(self.handle(index, ctypes.byref(handle)))
                for kind in ("util", "memory"):
                    try:
                        if kind == "util":
                            data = Utilization()
                            self._check(self.util(handle, ctypes.byref(data)))
                            record.update(gpu_util_percent=data.gpu, memory_util_percent=data.memory)
                        else:
                            data = GPUMemory()
                            self._check(self.memory(handle, ctypes.byref(data)))
                            record.update(vram_used_bytes=data.used, vram_total_bytes=data.total)
                    except Exception as error:
                        record["errors"].append(_error(kind, error))
            except Exception as error:
                record["errors"].append(_error("handle", error))
            output.append(record)
        return output

    def close(self):
        if self.active:
            self.shutdown()
            self.active = False


def _error(component, error):
    return {"component": component, "type": type(error).__name__, "message": str(error)[:512]}


def summarize_job(job):
    if not isinstance(job, dict):
        raise ValueError("job.json must contain an object")
    stages = job.get("stages", [])
    if not isinstance(stages, list):
        raise ValueError("job stages must be an array")
    last = stages[-1] if stages and isinstance(stages[-1], dict) else {}
    counts = job.get("stage_event_counts")
    if not isinstance(counts, dict):
        counts = {}
        for event in stages:
            if isinstance(event, dict):
                status = str(event.get("status", "unknown"))
                counts[status] = counts.get(status, 0) + 1
    return {"status": job.get("status"), "phase": job.get("phase"), "event_count": len(stages),
            "stage_event_counts": counts, "progress_schema_version": job.get("progress_schema_version"),
            "last_event": {key: last.get(key) for key in ("event_id", "stage", "status", "time")},
            "error": job.get("error")}


class LiveProbe:
    def __init__(self, owned_pid, jobdir, *, win=None, nvml=None, clock=None, cpu_clock=None):
        if type(owned_pid) is not int or owned_pid <= 0:
            raise ValueError("owned_pid must be a positive PID")
        self.owned_pid, self.jobdir = owned_pid, Path(jobdir)
        self.clock, self.cpu_clock = clock or time.perf_counter, cpu_clock or time.process_time
        self.logical_cpus = os.cpu_count() or 1
        self.initial_errors = []
        for name, supplied, factory in (("win", win, Win32), ("nvml", nvml, NVML)):
            try:
                setattr(self, name, supplied if supplied is not None else factory())
            except Exception as error:
                setattr(self, name, None)
                self.initial_errors.append(_error(name, error))
        self.previous_time, self.previous_system = None, None
        self.previous_processes = {}
        self.root_creation = None
        self.index = 0

    def sample(self):
        started, cpu_started = self.clock(), self.cpu_clock()
        elapsed = started - self.previous_time if self.previous_time is not None else None
        record = {"schema_version": 1, "sample_index": self.index,
                  "time": datetime.now(UTC).isoformat(), "owned_pid": self.owned_pid,
                  "interval_seconds": elapsed, "logical_cpus": self.logical_cpus,
                  "system": None, "processes": None, "process_tree": None, "gpus": None, "job": None,
                  "errors": list(self.initial_errors)}
        if self.win is not None:
            for component, function in (("system", self._system), ("processes", lambda: self._processes(elapsed)),
                                        ("job", lambda: self.win.job(self.jobdir))):
                try:
                    record[component] = function()
                except Exception as error:
                    record["errors"].append(_error(component, error))
            if record["processes"] is not None:
                record["process_tree"] = self._aggregate(record["processes"])
        if self.nvml is not None:
            try:
                record["gpus"] = self.nvml.sample()
            except Exception as error:
                record["errors"].append(_error("nvml", error))
        self.previous_time = started
        self.index += 1
        record["probe_cpu_seconds_total"] = self.cpu_clock()
        record["probe_cpu_ms_during_sample"] = (record["probe_cpu_seconds_total"] - cpu_started) * 1000
        record["overhead_ms"] = (self.clock() - started) * 1000
        return record

    def _system(self):
        current = self.win.system()
        percent = None
        if self.previous_system is not None:
            total = current["total_ticks"] - self.previous_system["total_ticks"]
            idle = current["idle_ticks"] - self.previous_system["idle_ticks"]
            if total > 0 and 0 <= idle <= total:
                percent = 100 * (total - idle) / total
        self.previous_system = current
        return {key: value for key, value in current.items() if not key.endswith("_ticks")} | {"cpu_percent": percent}

    def _processes(self, elapsed):
        records, current = [], {}
        for entry in self.win.tree(self.owned_pid):
            row = {**entry, "cpu_percent_total_capacity": None, "page_faults_per_second": None,
                   "read_bytes_per_second": None, "write_bytes_per_second": None, "errors": []}
            try:
                data = self.win.process(entry["pid"])
                if entry["pid"] == self.owned_pid:
                    if self.root_creation is not None and data["creation_ticks"] != self.root_creation:
                        raise ProcessLookupError("owned root PID was reused; unrelated tree is not observed")
                    self.root_creation = data["creation_ticks"]
                identity = entry["pid"], data["creation_ticks"]
                previous = self.previous_processes.get(identity)
                row.update(data)
                row["cpu_seconds"] = row.pop("cpu_ticks") / 10_000_000
                if previous is not None and elapsed and elapsed > 0:
                    row["cpu_percent_total_capacity"] = max(0, data["cpu_ticks"] - previous["cpu_ticks"]) / 10_000_000 / elapsed / self.logical_cpus * 100
                    for key in ("page_faults", "read_bytes", "write_bytes"):
                        delta = data[key] - previous[key]
                        row[key + "_per_second"] = delta / elapsed if delta >= 0 else None
                current[identity] = data
            except Exception as error:
                if entry["pid"] == self.owned_pid:
                    raise
                row["errors"].append(_error("process", error))
            records.append(row)
        self.previous_processes = current
        return records

    @staticmethod
    def _aggregate(rows):
        result = {"process_count": len(rows), "measured_process_count": sum("cpu_seconds" in row for row in rows)}
        for key in ("cpu_percent_total_capacity", "cpu_seconds", "working_set_bytes", "private_bytes",
                    "page_faults", "page_faults_per_second", "read_bytes", "write_bytes",
                    "read_bytes_per_second", "write_bytes_per_second"):
            values = [row[key] for row in rows if row.get(key) is not None]
            result[key] = sum(values) if values else None
        return result

    def close(self):
        if self.nvml is not None:
            try:
                self.nvml.close()
            except Exception:
                pass  # Closing an observer must not affect the observed job.


_default_probe = None


def sample(owned_pid, jobdir):
    """Collect one read-only sample; reuse interval baselines for this job/PID."""
    global _default_probe
    key = owned_pid, Path(jobdir).resolve()
    if _default_probe is None or (_default_probe.owned_pid, _default_probe.jobdir) != key:
        if _default_probe is not None:
            _default_probe.close()
        _default_probe = LiveProbe(*key)
    return _default_probe.sample()


def publish(record, outdir, stream):
    """Write small JSONL + atomic latest state; no science path is touched."""
    outdir = Path(outdir)
    text = json.dumps(record, separators=(",", ":"), allow_nan=False)
    stream.write(text + "\n")
    stream.flush()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=outdir,
                                         prefix=".latest-", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        os.replace(temporary, outdir / "latest.json")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=1)
    parser.add_argument("--samples", type=int, help="Stop after this many samples; otherwise stop on terminal job status.")
    parser.add_argument("--keep-running", action="store_true", help="Continue sampling after a terminal job status.")
    args = parser.parse_args(argv)
    if args.pid <= 0 or not 0 < args.interval <= 3600 or args.samples is not None and args.samples <= 0:
        parser.error("PID, interval and sample count must be positive; interval must be <=3600")
    args.out.mkdir(parents=True, exist_ok=True)
    probe = LiveProbe(args.pid, args.job.resolve())
    count, previous_publish, output_errors = 0, None, 0
    try:
        with (args.out / "samples.jsonl").open("a", encoding="utf-8", buffering=1) as stream:
            while True:
                started = time.perf_counter()
                record = probe.sample()
                record["previous_publish_overhead_ms"] = previous_publish
                before = time.perf_counter()
                try:
                    publish(record, args.out, stream)
                except Exception as error:
                    output_errors += 1
                    print(json.dumps({"probe_output_error": _error("publish", error)}), flush=True)
                previous_publish = (time.perf_counter() - before) * 1000
                count += 1
                if args.samples is not None and count >= args.samples:
                    break
                if not args.keep_running and (record.get("job") or {}).get("status") in TERMINAL:
                    break
                time.sleep(max(0, args.interval - (time.perf_counter() - started)))
    except KeyboardInterrupt:
        pass
    finally:
        probe.close()
    print(json.dumps({"probe_status": "stopped", "samples": count, "output_errors": output_errors,
                      "out": str(args.out.resolve())}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
