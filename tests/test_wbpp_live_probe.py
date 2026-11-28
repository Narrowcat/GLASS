"""CPU/mocked telemetry tests: no GPU operators or external commands."""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "wbpp_live_probe", Path(__file__).parents[1] / "benchmarks" / "wbpp_live_probe.py")
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


class FakeWin:
    def __init__(self):
        self.tick = 0
        self.creation = 123
    def system(self):
        self.tick += 1
        return {"idle_ticks": self.tick * 20, "total_ticks": self.tick * 100,
                "physical_total_bytes": 1000, "physical_available_bytes": 250, "memory_load_percent": 75}
    def tree(self, pid):
        return [{"pid": pid, "parent_pid": 0, "name": "owned"},
                {"pid": pid + 1, "parent_pid": pid, "name": "child"}]
    def process(self, pid):
        return {"creation_ticks": self.creation, "cpu_ticks": self.tick * 10_000_000,
                "working_set_bytes": 100, "private_bytes": 60, "page_faults": self.tick * 10,
                "read_bytes": self.tick * 200, "write_bytes": self.tick * 300}
    def job(self, jobdir):
        return {"status": "running", "phase": "science", "event_count": 4}


class FakeNVML:
    def __init__(self):
        self.closed = False
    def sample(self):
        return [{"index": 0, "gpu_util_percent": 91, "memory_util_percent": 41,
                 "vram_used_bytes": 200, "vram_total_bytes": 400, "errors": []}]
    def close(self):
        self.closed = True


def test_interval_cpu_memory_io_and_first_sample_nulls(tmp_path):
    times = iter((10., 10.001, 11., 11.002))
    cpus = iter((1., 1.0001, 1.01, 1.0102))
    monitor = probe.LiveProbe(1234, tmp_path, win=FakeWin(), nvml=FakeNVML(),
                              clock=lambda: next(times), cpu_clock=lambda: next(cpus))
    monitor.logical_cpus = 4
    first, second = monitor.sample(), monitor.sample()
    assert first["system"]["cpu_percent"] is None
    assert first["process_tree"]["cpu_percent_total_capacity"] is None
    assert second["system"]["cpu_percent"] == 80
    assert second["process_tree"]["cpu_percent_total_capacity"] == 50
    assert second["process_tree"]["working_set_bytes"] == 200
    assert second["process_tree"]["private_bytes"] == 120
    assert second["process_tree"]["read_bytes_per_second"] == 400
    assert second["process_tree"]["write_bytes_per_second"] == 600
    assert second["process_tree"]["page_faults_per_second"] == 20
    assert second["overhead_ms"] == pytest.approx(2)
    assert second["probe_cpu_ms_during_sample"] == pytest.approx(.2)
    assert second["gpus"][0]["gpu_util_percent"] == 91
    assert second["job"]["phase"] == "science"
    json.dumps(second, allow_nan=False)


def test_failures_are_null_with_explicit_errors_and_no_science_action(tmp_path):
    class Broken:
        def __getattr__(self, name):
            def fail(*args):
                raise OSError(name + " unavailable")
            return fail
    result = probe.LiveProbe(1234, tmp_path, win=Broken(), nvml=Broken()).sample()
    assert all(result[key] is None for key in ("system", "processes", "process_tree", "gpus", "job"))
    assert {error["component"] for error in result["errors"]} == {"system", "processes", "nvml", "job"}
    assert result["overhead_ms"] >= 0


def test_reused_root_pid_is_rejected_not_followed(tmp_path):
    win = FakeWin()
    monitor = probe.LiveProbe(1234, tmp_path, win=win, nvml=FakeNVML())
    monitor.sample()
    win.creation += 1
    result = monitor.sample()
    assert result["processes"] is None
    assert any("reused" in error["message"] for error in result["errors"])


def test_job_summary_excludes_history_details_and_sidecar_content():
    job = {"status": "running", "phase": "a", "progress_schema_version": 2,
           "stage_event_counts": {"running": 1}, "stages": [
               {"event_id": 1, "stage": "a", "status": "running", "time": "now",
                "detail": {"forbidden": [1, 2, 3]}, "detail_path": "must-not-read.json"}]}
    result = probe.summarize_job(job)
    assert result["event_count"] == 1
    assert result["last_event"] == {"event_id": 1, "stage": "a", "status": "running", "time": "now"}
    assert "forbidden" not in json.dumps(result) and "must-not-read" not in json.dumps(result)
    assert probe.summarize_job({"stages": [{"status": "succeeded"}]})["stage_event_counts"] == {"succeeded": 1}


def test_publish_small_jsonl_and_atomic_latest(tmp_path):
    stream = io.StringIO()
    for index in range(3):
        probe.publish({"sample_index": index, "errors": []}, tmp_path, stream)
    assert [json.loads(line)["sample_index"] for line in stream.getvalue().splitlines()] == [0, 1, 2]
    assert json.loads((tmp_path / "latest.json").read_text())["sample_index"] == 2
    assert not list(tmp_path.glob(".latest-*.tmp"))


def test_failed_atomic_publish_preserves_prior_latest_and_cleans_temp(tmp_path, monkeypatch):
    stream = io.StringIO()
    probe.publish({"sample_index": 0}, tmp_path, stream)
    def fail(*args):
        raise OSError("read lock")
    monkeypatch.setattr(probe.os, "replace", fail)
    with pytest.raises(OSError):
        probe.publish({"sample_index": 1}, tmp_path, stream)
    assert json.loads((tmp_path / "latest.json").read_text())["sample_index"] == 0
    assert not list(tmp_path.glob(".latest-*.tmp"))


def test_cli_stops_on_terminal_job_and_closes_nvml(tmp_path, monkeypatch, capsys):
    class Stub:
        def __init__(self, *args):
            self.calls = 0
            self.closed = False
        def sample(self):
            self.calls += 1
            return {"job": {"status": "succeeded"}, "errors": []}
        def close(self):
            self.closed = True
    instance = Stub()
    monkeypatch.setattr(probe, "LiveProbe", lambda *args: instance)
    monkeypatch.setattr(probe.time, "sleep", lambda seconds: pytest.fail("terminal job must not sleep"))
    assert probe.main(["--pid", "1234", "--job", str(tmp_path), "--out", str(tmp_path / "probe")]) == 0
    assert instance.calls == 1 and instance.closed
    assert json.loads(capsys.readouterr().out)["samples"] == 1


def test_api_reuses_interval_baselines_only_for_same_pid_and_job(tmp_path, monkeypatch):
    created = []
    class Stub:
        def __init__(self, pid, jobdir):
            self.owned_pid, self.jobdir, self.calls, self.closed = pid, jobdir, 0, False
            created.append(self)
        def sample(self):
            self.calls += 1
            return self.calls
        def close(self):
            self.closed = True
    monkeypatch.setattr(probe, "_default_probe", None)
    monkeypatch.setattr(probe, "LiveProbe", Stub)
    assert probe.sample(1234, tmp_path) == 1
    assert probe.sample(1234, tmp_path) == 2
    assert probe.sample(1235, tmp_path) == 1
    assert len(created) == 2 and created[0].closed


def test_probe_source_never_spawns_tools_or_reads_pixels():
    source = Path(_SPEC.origin).read_text(encoding="utf-8")
    assert "import subprocess" not in source
    assert "nvidia-smi" not in source
    assert "np.load" not in source and "fits.open" not in source
    assert "0x80000000, 7, None, 3" in source  # Shared-delete job read.


@pytest.mark.skipif(os.name != "nt", reason="real Win32 shared-delete handles")
def test_job_read_uses_share7_and_closes_handle_before_json_parsing(tmp_path, monkeypatch):
    path = tmp_path / "job.json"
    replacement = tmp_path / "replacement.json"
    path.write_text(json.dumps({"status": "running", "phase": "old", "stages": []}))
    replacement.write_text(json.dumps({"status": "running", "phase": "new", "stages": []}))
    win = probe.Win32()
    native_open, native_loads = win.create_file, json.loads
    replaced, sharing = [], []
    def open_file(*args):
        sharing.append(args[2])
        return native_open(*args)
    def decode(value):
        # On this Windows host MoveFileEx can reject even a share7 open target.
        # The probe guarantees the handle is closed before parsing the bytes.
        os.replace(replacement, path)
        replaced.append(True)
        return native_loads(value)
    monkeypatch.setattr(win, "create_file", open_file)
    monkeypatch.setattr(probe.json, "loads", decode)
    assert win.job(tmp_path)["phase"] == "old"  # Complete bytes from the opened snapshot.
    assert native_loads(path.read_text())["phase"] == "new"
    assert replaced == [True] and sharing == [7]
