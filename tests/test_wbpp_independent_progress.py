"""Small CPU-only tests for light snapshots and explicitly loaded audit details."""
from __future__ import annotations

import json
from pathlib import Path
import threading

import numpy as np
import pytest

from glass import api
from glass import wbpp_independent as pipeline


def _job():
    return {"api_version": "1", "profile": pipeline.PROFILE, "status": "running",
            "phase": "starting", "stages": [], "result": None, "error": None}


def test_light_snapshot_preserves_json_format_and_explicit_detail_access(tmp_path, monkeypatch, capsys):
    from glass.agent_cli import main

    monkeypatch.setattr(pipeline, "_now", lambda: "fixed timestamp")
    path, baseline = tmp_path / "job.json", tmp_path / "baseline.json"
    job = _job()
    writer = pipeline._ProgressWriter(path, job)
    writer.write()
    api._atomic_json(baseline, job)
    assert path.read_bytes() == baseline.read_bytes()
    events = [("阶段一", "running", None),
              ("stage:2", "running", {"nested": [[1, 2], [3, 4]], "text": 'quote"/newline\n'}),
              ("阶段一", "succeeded", {"audit": {"complete": True}, "source": str(tmp_path)}),
              ("stage:2", "succeeded", {})]
    for index, (stage, status, detail) in enumerate(events, 1):
        writer.progress(stage, status, detail)
        api._atomic_json(baseline, job)
        assert path.read_bytes() == baseline.read_bytes()
        assert api.inspect_job(tmp_path) == job
        assert "detail" not in job["stages"][-1]
        assert api.read_job_event_detail(tmp_path, index) == detail
        assert api.read_job_event_detail(tmp_path, job["stages"][-1]) == detail
    job.update(status="succeeded", phase="complete", result={"outputs": {"pixels": "image.npy"}})
    writer.write()
    api._atomic_json(baseline, job)
    assert path.read_bytes() == baseline.read_bytes()
    assert main(["status", "--out", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == job
    assert job["progress_schema_version"] == 2
    assert job["stage_event_counts"] == {"running": 2, "succeeded": 2}


def test_old_events_encode_once_and_caller_mutations_cannot_change_history(tmp_path, monkeypatch):
    job = _job()
    job["stages"].append({"stage": "existing", "status": "succeeded", "detail": {"values": [7]}})
    encoded = []
    original = pipeline._ProgressWriter._encode_stage

    def encode(event):
        encoded.append(event["stage"])
        return original(event)

    # Only tiny in-memory output: no repeated disk traffic for the scaling test.
    snapshots, sidecars = [], {}
    def capture(path, chunks):
        payload = "".join(chunks)
        if path.parent.name == "progress_details":
            assert str(path) not in sidecars  # One write per detail, even on final updates.
            sidecars[str(path)] = payload
        else:
            snapshots.append(payload)
    monkeypatch.setattr(pipeline, "_atomic_text_chunks", capture)
    monkeypatch.setattr(pipeline._ProgressWriter, "_encode_stage", staticmethod(encode))
    writer = pipeline._ProgressWriter(tmp_path / "unused.json", job)
    detail = {"nested": {"array": np.arange(8).reshape(2, 4), "list": [1, 2]},
              "nonfinite": np.float64(np.nan)}
    for index in range(12):
        writer.progress(str(index), "succeeded", detail)
    detail["nested"]["array"][:] = 99
    detail["nested"]["list"].append(99)
    job.update(status="failed", error={"code": "example", "message": "terminal update"})
    writer.write()
    writer.write()
    assert encoded == ["existing", *(str(index) for index in range(12))]
    latest = json.loads(snapshots[-1])
    assert latest == job
    reference = latest["stages"][1]
    stored = json.loads(sidecars[str(tmp_path / reference["detail_path"])])
    assert stored["nested"] == {"array": [[0, 1, 2, 3], [4, 5, 6, 7]], "list": [1, 2]}
    assert stored["nonfinite"] is None
    assert latest["error"]["code"] == "example"
    assert len(sidecars) == 13 and all("detail" not in event for event in job["stages"])


def test_invalid_new_event_does_not_poison_prior_history(tmp_path):
    path = tmp_path / "job.json"
    job = _job()
    writer = pipeline._ProgressWriter(path, job)
    writer.progress("good", "succeeded", {"complete_audit": [1, 2, 3]})
    previous = path.read_bytes()
    with pytest.raises(TypeError):
        writer.progress("invalid", "succeeded", {"opaque": object()})
    assert path.read_bytes() == previous
    assert len(job["stages"]) == 1 and job["phase"] == "good"
    job.update(status="failed", error={"message": "invalid new event"})
    writer.write()
    assert json.loads(path.read_text())["status"] == "failed"


@pytest.mark.parametrize("mutation", ["replace", "truncate"])
def test_replacing_or_truncating_owned_history_is_rejected(tmp_path, mutation):
    job = _job()
    writer = pipeline._ProgressWriter(tmp_path / "job.json", job)
    writer.progress("one", "succeeded")
    if mutation == "replace":
        job["stages"] = list(job["stages"])
    else:
        job["stages"].clear()
    with pytest.raises(RuntimeError, match="append-only"):
        writer.write()


def test_chunk_generation_failure_preserves_previous_document_and_removes_temporary(tmp_path):
    path = tmp_path / "job.json"
    api._atomic_json(path, {"old": True})
    old = path.read_bytes()
    error = RuntimeError("encoding failed midway")

    def broken():
        yield '{"incomplete": '
        raise error

    with pytest.raises(RuntimeError) as caught:
        api._atomic_text_chunks(path, broken())
    assert caught.value is error
    assert path.read_bytes() == old
    assert not list(tmp_path.glob(".*.tmp"))


def test_cached_snapshot_preserves_atomic_retry_and_never_reencodes_on_retry(tmp_path, monkeypatch):
    path = tmp_path / "job.json"
    job = _job()
    writer = pipeline._ProgressWriter(path, job)
    writer.write()
    old = path.read_bytes()
    original_replace = api.os.replace
    replacements, encoded = [], []
    original_encode = writer._encode_stage

    def encode(event):
        encoded.append(event["stage"])
        return original_encode(event)

    def replace(source, target):
        if target != path:
            return original_replace(source, target)
        replacements.append(source)
        assert path.read_bytes() == old
        content = json.loads(Path(source).read_text())
        assert len(content["stages"]) == 1 and content["phase"] == "new"
        if len(replacements) <= 2:
            error = PermissionError(13, "transient Windows sharing")
            error.winerror = 32
            raise error
        original_replace(source, target)

    monkeypatch.setattr(writer, "_encode_stage", encode)
    monkeypatch.setattr(api.os, "replace", replace)
    monkeypatch.setattr(api.time, "sleep", lambda value: None)
    writer.progress("new", "running", {"audit": [[1, 2], [3, 4]]})
    assert len(replacements) == 3 and len(set(replacements)) == 1
    assert encoded == ["new"]
    assert json.loads(path.read_text()) == job
    assert not list(tmp_path.glob(".*.tmp"))


def test_snapshot_write_failure_propagates_and_final_error_keeps_complete_history(tmp_path, monkeypatch):
    path = tmp_path / "job.json"
    job = _job()
    writer = pipeline._ProgressWriter(path, job)
    writer.progress("first", "succeeded", {"audit": [1, 2]})
    old = path.read_bytes()
    original_replace = api.os.replace
    error = OSError(22, "test persistent write failure")

    def fail(*args):
        if args[1] != path:
            return original_replace(*args)
        raise error

    monkeypatch.setattr(api.os, "replace", fail)
    with pytest.raises(OSError) as caught:
        writer.progress("second", "running")
    assert caught.value is error and path.read_bytes() == old
    assert not list(tmp_path.glob(".*.tmp"))
    monkeypatch.setattr(api.os, "replace", original_replace)
    job.update(status="failed", error={"message": str(error)})
    writer.write()
    restored = json.loads(path.read_text())
    assert restored == job
    assert [event["stage"] for event in restored["stages"]] == ["first", "second"]


@pytest.mark.parametrize("fails", [False, True])
def test_worker_uses_cached_progress_for_terminal_result_and_error(tmp_path, monkeypatch, fails):
    from glass.engine import wbpp_gpu

    prepared = {"request": {"output_dir": str(tmp_path)}, "manifest": {"frames": []}}
    request_path = tmp_path / "prepared_request.json"
    api._atomic_json(request_path, prepared)
    api._atomic_json(tmp_path / "job.json", _job())
    module = tmp_path / "fake_module.bin"
    module.write_bytes(b"CPU-only fixture")
    caller = threading.get_ident()
    original_chunks = pipeline._atomic_text_chunks
    writes = []

    def write(path, chunks):
        assert threading.get_ident() == caller
        writes.append(path)
        return original_chunks(path, chunks)

    def execute(prepared, output, progress):
        progress("one", "running")
        progress("two", "running")  # Overlapping stages are valid; no status assumption.
        progress("one", "succeeded", {"audit": {"nested": [[1, 2], [3, 4]]}})
        if fails:
            raise api.GlassAPIError("specific_error", "CPU test failure")
        progress("two", "succeeded")
        return {"outputs": {"pixels": "output.npy"}, "audit": {"value": 4}}

    monkeypatch.setattr(pipeline.sys, "argv", ["worker", str(request_path)])
    monkeypatch.setattr(wbpp_gpu, "backend_status", lambda: {"available": True, "module_path": str(module)})
    monkeypatch.setattr(pipeline, "_require_independent_backend", lambda status: None)
    monkeypatch.setattr(pipeline, "_execute", execute)
    monkeypatch.setattr(pipeline, "_atomic_text_chunks", write)
    assert pipeline._main() == int(fails)
    job = api.inspect_job(tmp_path)
    assert job["status"] == ("failed" if fails else "succeeded")
    complete_event = next(event for event in job["stages"]
                          if event["stage"] == "one" and event["status"] == "succeeded")
    audit = api.read_job_event_detail(tmp_path, complete_event)["audit"]
    assert audit == {"nested": [[1, 2], [3, 4]]}
    if fails:
        assert job["error"]["code"] == "specific_error" and job["result"] is None
    else:
        assert job["phase"] == "complete" and job["result"]["outputs"]["pixels"] == "output.npy"
    assert writes.count(tmp_path / "job.json") == len(job["stages"]) + 1
    assert len(writes) == len(job["stages"]) + 1 + sum("detail_path" in event for event in job["stages"])


def test_status_never_reads_or_expands_sidecars(tmp_path, monkeypatch):
    writer = pipeline._ProgressWriter(tmp_path / "job.json", _job())
    writer.progress("finished", "succeeded", {"large": list(range(256))})
    original = api._read_json
    reads = []
    def read(path):
        reads.append(path)
        assert path == tmp_path / "job.json"
        return original(path)
    monkeypatch.setattr(api, "_read_json", read)
    job = api.inspect_job(tmp_path)
    assert reads == [tmp_path / "job.json"]
    assert "detail" not in job["stages"][0] and "detail_path" in job["stages"][0]


def test_sidecar_write_failure_never_publishes_missing_detail(tmp_path, monkeypatch):
    job = _job()
    path = tmp_path / "job.json"
    writer = pipeline._ProgressWriter(path, job)
    writer.write()
    old = path.read_bytes()
    original = pipeline._atomic_text_chunks
    error = OSError("sidecar storage failed")
    def fail(path, chunks):
        if path.parent.name == "progress_details":
            raise error
        original(path, chunks)
    monkeypatch.setattr(pipeline, "_atomic_text_chunks", fail)
    with pytest.raises(OSError) as caught:
        writer.progress("one", "succeeded", {"audit": [1, 2]})
    assert caught.value is error
    assert path.read_bytes() == old and not job["stages"]
    job.update(status="failed", error={"message": str(error)})
    writer.write()
    assert api.inspect_job(tmp_path)["status"] == "failed"


def test_failed_event_keeps_bounded_error_and_complete_sidecar(tmp_path):
    writer = pipeline._ProgressWriter(tmp_path / "job.json", _job())
    message = "failure " * 1000
    writer.progress("one", "failed", {"error": {"code": "science", "message": message}, "audit": [1, 2]})
    event = api.inspect_job(tmp_path)["stages"][0]
    assert event["error"] == {"code": "science", "message": message[:1024]}
    assert api.read_job_event_detail(tmp_path, event)["error"]["message"] == message
    assert writer.job["stage_event_counts"] == {"failed": 1}


@pytest.mark.parametrize("corruption", ["byte_count", "hash", "missing"])
def test_explicit_reader_detects_corrupt_or_missing_sidecars(tmp_path, corruption):
    writer = pipeline._ProgressWriter(tmp_path / "job.json", _job())
    writer.progress("one", "succeeded", {"value": "A"})
    event = writer.job["stages"][0]
    path = tmp_path / event["detail_path"]
    if corruption == "missing":
        path.unlink()
    elif corruption == "byte_count":
        path.write_bytes(b"{}")
    else:
        path.write_bytes(path.read_bytes().replace(b"A", b"B"))
    with pytest.raises(api.GlassAPIError) as caught:
        api.read_job_event_detail(tmp_path, event)
    assert caught.value.code == "invalid_event_detail"


def test_explicit_reader_supports_legacy_inline_and_rejects_outside_job(tmp_path):
    job = _job()
    job["stages"] = [{"stage": "old", "detail": {"audit": [1, 2]}}, {"stage": "empty"}]
    api._atomic_json(tmp_path / "job.json", job)
    assert api.read_job_event_detail(tmp_path, 1) == {"audit": [1, 2]}
    assert api.read_job_event_detail(tmp_path, 2) is None
    for event in (0, -1, True, "1", 3):
        with pytest.raises(api.GlassAPIError):
            api.read_job_event_detail(tmp_path, event)
    for relative in ("../outside.json", str(tmp_path / "absolute.json"), "bad\x00path"):
        with pytest.raises(api.GlassAPIError, match="detail_path"):
            api.read_job_event_detail(tmp_path, {"detail_path": relative})


@pytest.mark.parametrize("count", [200, 400])
def test_heavy_work_is_linear_in_new_events_not_history(tmp_path, monkeypatch, count):
    # No real disk writes. Touch-counting deliberately fails if old nested
    # audit objects re-enter serialization, including through a final write.
    heavy_visits, detail_writes, snapshots = [], [], []
    original_value = pipeline._json_value
    def value(item):
        if isinstance(item, dict) and "heavy_marker" in item:
            heavy_visits.append(item["heavy_marker"])
        return original_value(item)
    def write(path, chunks):
        payload = "".join(chunks)
        if path.parent.name == "progress_details":
            detail_writes.append(path)
        else:
            snapshots.append(len(payload))
            assert "heavy_marker" not in payload
    monkeypatch.setattr(pipeline, "_json_value", value)
    monkeypatch.setattr(pipeline, "_atomic_text_chunks", write)
    writer = pipeline._ProgressWriter(tmp_path / "job.json", _job())
    for index in range(count):
        writer.progress(str(index), "succeeded", {"heavy_marker": index, "nested": [list(range(32))] * 4})
    writer.write()
    assert heavy_visits == list(range(count)) and len(detail_writes) == count
    assert len(set(detail_writes)) == count
    assert snapshots[-1] < count * 500  # Metadata size is independent of audit size.
    assert len(writer._encoded_stages) == count


def test_result_schema_exposes_sidecar_progress_without_requiring_it_for_legacy_jobs():
    schema = api.result_schema()
    assert schema["properties"]["progress_schema_version"]["enum"] == [2]
    fields = schema["properties"]["stages"]["items"]["properties"]
    assert {"detail", "detail_path", "detail_bytes", "detail_sha256", "event_id"} <= fields.keys()
    assert "progress_schema_version" not in schema["required"]
