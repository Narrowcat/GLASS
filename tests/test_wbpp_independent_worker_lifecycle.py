"""Owned CPU process tests for independent-worker deadlines and cancellation."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from glass import api
from glass import wbpp_independent as pipeline


def _prepare(tmp_path, monkeypatch, *, timeout=30):
    from glass import wbpp_independent_contract
    prepared = {"request": {"output_dir": str(tmp_path / "output"),
                            "options": {"timeout_seconds": timeout, "tile_rows": 8}}}
    monkeypatch.setattr(wbpp_independent_contract, "prepare_inputs", lambda request: prepared)
    return prepared


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_stop_owned_process_uses_tree_first_on_windows_and_reaps(monkeypatch, platform):
    events = []
    child = SimpleNamespace(pid=32123, returncode=None)
    child.poll = lambda: child.returncode
    def kill():
        events.append("kill")
        child.returncode = -9
    def wait(**kwargs):
        events.append(("wait", kwargs))
        assert child.returncode is not None
        return child.returncode
    child.kill, child.wait = kill, wait
    def taskkill(command, **kwargs):
        events.append("tree")
        assert child.poll() is None  # Do not sever launcher ancestry first.
        assert command == ["taskkill", "/PID", "32123", "/T", "/F"]
        assert kwargs["timeout"] == 30 and kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["stdout"] == subprocess.PIPE and kwargs["stderr"] == subprocess.STDOUT
        child.returncode = 1
        return SimpleNamespace(returncode=0, stdout=b"owned tree terminated")
    monkeypatch.setattr(pipeline.sys, "platform", platform)
    monkeypatch.setattr(pipeline.subprocess, "run", taskkill)
    pipeline._terminate_owned_worker(child)
    assert events == ["tree" if platform == "win32" else "kill", ("wait", {"timeout": 30})]


def test_already_exited_launcher_is_only_reaped(monkeypatch):
    calls = []
    child = SimpleNamespace(pid=32123, poll=lambda: 0, wait=lambda: calls.append("wait"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("an exited PID must not be targeted"))
    pipeline._terminate_owned_worker(child)
    assert calls == ["wait"]


@pytest.mark.parametrize("failure", ["missing_command", "nonzero", "command_timeout", "wait_timeout"])
def test_tree_termination_failure_is_explicit(monkeypatch, failure):
    child = SimpleNamespace(pid=32123, poll=lambda: None)
    child.wait = lambda **kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired("worker", 30))
    def command(*args, **kwargs):
        if failure == "missing_command":
            raise FileNotFoundError("taskkill unavailable")
        if failure == "command_timeout":
            raise subprocess.TimeoutExpired("taskkill", 30)
        return SimpleNamespace(returncode=1 if failure == "nonzero" else 0, stdout=b"command output")
    monkeypatch.setattr(pipeline.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "run", command)
    with pytest.raises(api.GlassAPIError) as caught:
        pipeline._terminate_owned_worker(child)
    assert caught.value.code == "worker_termination_failed"


def test_launch_error_preserves_machine_readable_failure(tmp_path, monkeypatch):
    prepared = _prepare(tmp_path, monkeypatch)
    def launch(*args, **kwargs):
        raise OSError("test cannot launch")
    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(pipeline, "_terminate_owned_worker", lambda child: pytest.fail("no child is owned"))
    job = pipeline.run_job({})
    assert job["status"] == "failed" and job["error"]["code"] == "worker_launch_failed"
    assert api.inspect_job(prepared["request"]["output_dir"]) == job


@pytest.mark.parametrize("reason", ["timeout", "interrupt", "wait_error", "wait_overflow", "wait_unexpected"])
def test_terminal_state_follows_stop_then_retrying_snapshot_read(tmp_path, monkeypatch, reason):
    prepared = _prepare(tmp_path, monkeypatch)
    order = []
    error = {"timeout": subprocess.TimeoutExpired("worker", 1),
             "interrupt": KeyboardInterrupt(), "wait_error": OSError("wait failed"),
             "wait_overflow": OverflowError("platform timeout range exceeded"),
             "wait_unexpected": RuntimeError("unexpected wait failure")}[reason]
    def wait(**kwargs):
        raise error
    child = SimpleNamespace(pid=32123, returncode=None, wait=wait)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: child)
    def stop(process):
        assert process is child
        order.append("stop")
        child.returncode = -9
    def read(path):
        assert order == ["stop"]
        order.append("read")
        snapshot = api._read_json(path)
        snapshot.update(phase="last-finished", stages=[{"stage": "saved", "status": "succeeded"}])
        return snapshot
    monkeypatch.setattr(pipeline, "_terminate_owned_worker", stop)
    monkeypatch.setattr(pipeline, "_read_json", read)
    job = pipeline.run_job({})
    assert order == ["stop", "read"] and job["worker_pid"] == child.pid
    assert job["status"] == {"timeout": "timed_out", "interrupt": "cancelled"}.get(reason, "failed")
    assert job["phase"] == "last-finished" and job["stages"][0]["stage"] == "saved"
    assert api.inspect_job(prepared["request"]["output_dir"]) == job


def test_repeated_interrupt_during_teardown_cannot_abandon_owned_worker(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)
    child = SimpleNamespace(pid=32123, returncode=None,
        wait=lambda **kw: (_ for _ in ()).throw(KeyboardInterrupt()))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: child)
    attempts = []
    def stop(process):
        attempts.append(process.pid)
        if len(attempts) == 1:
            raise KeyboardInterrupt()
        child.returncode = -9
    monkeypatch.setattr(pipeline, "_terminate_owned_worker", stop)
    assert pipeline.run_job({})["status"] == "cancelled"
    assert attempts == [32123, 32123]


def test_cannot_claim_timeout_completed_if_tree_termination_failed(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)
    child = SimpleNamespace(pid=32123, returncode=None,
        wait=lambda **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("worker", 1)))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: child)
    def stop(process):
        raise api.GlassAPIError("worker_termination_failed", "access denied")
    monkeypatch.setattr(pipeline, "_terminate_owned_worker", stop)
    job = pipeline.run_job({})
    assert job["status"] == "failed" and job["error"]["code"] == "worker_termination_failed"
    assert job["worker_may_be_running"] is True


def test_completed_worker_nonzero_exit_is_reported_without_killing_other_processes(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: SimpleNamespace(pid=32123, returncode=7, wait=lambda **kw: 7))
    monkeypatch.setattr(pipeline, "_terminate_owned_worker", lambda child: pytest.fail("worker already exited"))
    job = pipeline.run_job({})
    assert job["status"] == "failed" and job["error"]["code"] == "worker_failed"


def test_snapshot_read_failure_does_not_replace_completed_progress_with_stale_start(tmp_path, monkeypatch):
    prepared = _prepare(tmp_path, monkeypatch)
    output = Path(prepared["request"]["output_dir"])
    def launch(*a, **kw):
        job = api._read_json(output / "job.json")
        job.update(phase="preserve", stages=[{"stage": "completed", "status": "succeeded"}])
        api._atomic_json(output / "job.json", job)
        return SimpleNamespace(pid=32123, returncode=0, wait=lambda **kw: 0)
    monkeypatch.setattr(subprocess, "Popen", launch)
    error = PermissionError("persistent snapshot lock")
    monkeypatch.setattr(pipeline, "_read_json", lambda path: (_ for _ in ()).throw(error))
    with pytest.raises(PermissionError) as caught:
        pipeline.run_job({})
    assert caught.value is error
    assert api._read_json(output / "job.json")["phase"] == "preserve"


@pytest.mark.skipif(sys.platform != "win32", reason="real Windows venv launcher and taskkill tree semantics")
@pytest.mark.parametrize("reason", ["timeout", "interrupt"])
def test_real_windows_launcher_and_owned_descendants_exit_before_terminal_snapshot(
        tmp_path, monkeypatch, reason):
    prepared = _prepare(tmp_path, monkeypatch, timeout=.15)
    output = Path(prepared["request"]["output_dir"])
    script = tmp_path / "owned_sleepers.py"
    script.write_text('''import json, os, pathlib, subprocess, sys, time
root = pathlib.Path(sys.argv[2])
def marker(name, value):
    temporary = root / (name + ".tmp")
    temporary.write_text(json.dumps(value))
    os.replace(temporary, root / name)
if sys.argv[1] == "leaf":
    marker("leaf.json", {"pid": os.getpid()})
    time.sleep(120)
else:
    leaf = subprocess.Popen([sys.executable, __file__, "leaf", str(root)])
    marker("owner.json", {"pid": os.getpid(), "child_pid": leaf.pid})
    (root / "completed-artifact.bin").write_bytes(b"completed artifact is preserved")
    path = root / "job.json"
    job = json.loads(path.read_text())
    job.update(phase="synthetic-ready", stages=[{"stage": "completed", "status": "succeeded"}])
    temporary = root / "synthetic-job.tmp"
    temporary.write_text(json.dumps(job))
    os.replace(temporary, path)
    marker("ready.json", {})
    leaf.wait()
''', encoding="utf-8")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    original_popen, original_run, original_atomic = subprocess.Popen, subprocess.run, pipeline._atomic_json
    handles, owned, kills = {}, [], []

    class InterruptOnce:
        def __init__(self, process):
            self.process = process
            self.interrupted = False
        def __getattr__(self, key):
            return getattr(self.process, key)
        def wait(self, **kwargs):
            if not self.interrupted:
                self.interrupted = True
                raise KeyboardInterrupt()
            return self.process.wait(**kwargs)

    def launch(command, **kwargs):
        if command[1:3] != ["-m", "glass.wbpp_independent"]:
            return original_popen(command, **kwargs)
        process = original_popen([sys.executable, str(script), "owner", str(output)], **kwargs)
        owned.append(process)
        deadline = time.monotonic() + 5
        while not all((output / name).exists() for name in ("owner.json", "leaf.json", "ready.json")):
            assert time.monotonic() < deadline, "owned CPU fixture failed to start"
            assert process.poll() is None
            time.sleep(.01)
        owner = json.loads((output / "owner.json").read_text())
        leaf = json.loads((output / "leaf.json").read_text())
        assert process.pid != owner["pid"]  # Exercise the actual venv launcher layer.
        for pid in {process.pid, owner["pid"], owner["child_pid"], leaf["pid"]}:
            handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only.
            assert handle, f"cannot track owned test process {pid}"
            handles[pid] = handle
        return InterruptOnce(process) if reason == "interrupt" else process

    def run(command, **kwargs):
        assert command == ["taskkill", "/PID", str(owned[0].pid), "/T", "/F"]
        assert owned[0].poll() is None  # Parent launcher remains live for tree discovery.
        kills.append(command)
        return original_run(command, **kwargs)

    def atomic(path, value):
        if path.name == "job.json" and value.get("status") in {"timed_out", "cancelled"}:
            assert handles and all(kernel.WaitForSingleObject(handle, 0) == 0 for handle in handles.values())
        return original_atomic(path, value)

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(pipeline, "_atomic_json", atomic)
    try:
        job = pipeline.run_job({})
        assert job["status"] == ("timed_out" if reason == "timeout" else "cancelled")
        assert job["phase"] == "synthetic-ready"
        assert job["stages"] == [{"stage": "completed", "status": "succeeded"}]
        assert len(kills) == 1 and len(handles) >= 3
        assert all(kernel.WaitForSingleObject(handle, 0) == 0 for handle in handles.values())
        assert (output / "completed-artifact.bin").read_bytes() == b"completed artifact is preserved"
    finally:
        # Cleanup is restricted to still-live processes launched by this test.
        for process in owned:
            if process.poll() is None:
                original_run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **api._process_options())
            process.wait(timeout=5)
        for pid, handle in handles.items():
            if kernel.WaitForSingleObject(handle, 0) != 0:
                original_run(["taskkill", "/PID", str(pid), "/T", "/F"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **api._process_options())
                assert kernel.WaitForSingleObject(handle, 5000) == 0
            kernel.CloseHandle(handle)
