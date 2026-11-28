"""Deterministic CPU tests for bounded calibration I/O, never CUDA execution."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from glass import wbpp_independent as pipeline
from glass.api import GlassAPIError
from glass.engine.wbpp_calibration import CalibrationResult


@pytest.fixture
def executors(monkeypatch):
    created = []

    def create(**kwargs):
        assert kwargs["max_workers"] == 2
        result = ThreadPoolExecutor(**kwargs)
        created.append(result)
        return result

    monkeypatch.setattr(pipeline, "ThreadPoolExecutor", create)
    yield created
    for executor in created:
        assert executor._shutdown
        assert all(not thread.is_alive() for thread in executor._threads)
        assert len(executor._threads) <= 2


def _wait(event):
    assert event.wait(5), "bounded I/O test synchronization timed out"


def test_two_io_workers_and_one_pending_item_per_operation(tmp_path, monkeypatch, executors):
    reading, saving, release = (threading.Event() for _ in range(3))
    workers = set()
    pixels = np.ones((3, 4), np.float32)

    def read(frame):
        workers.add(threading.get_ident())
        reading.set()
        _wait(release)
        return pixels

    def save(*args):
        workers.add(threading.get_ident())
        saving.set()
        _wait(release)
        return {"sha256": "completed"}

    monkeypatch.setattr(pipeline, "_read_frame", read)
    monkeypatch.setattr(pipeline, "_save_array", save)
    with pipeline._CalibrationIO() as io:
        try:
            io.prefetch({"id": "A", "path": "A"})
            _wait(reading)
            with pytest.raises(RuntimeError, match="one.*prefetched"):
                io.prefetch({"id": "B", "path": "B"})
            io.save(tmp_path, "A", pixels)
            _wait(saving)
            with pytest.raises(RuntimeError, match="one.*saving"):
                io.save(tmp_path, "B", pixels)
            assert len(workers) == 2 and threading.get_ident() not in workers
        finally:
            release.set()
        assert io.read() is pixels
        assert io.saved() == {"sha256": "completed"}
        with pytest.raises(RuntimeError, match="no.*prefetched"):
            io.read()
        with pytest.raises(RuntimeError, match="no.*saved"):
            io.saved()
    assert len(executors) == 1


def test_consumption_detects_input_changed_after_completed_prefetch(tmp_path, monkeypatch, executors):
    from astropy.io import fits

    path = tmp_path / "raw.fits"
    fits.writeto(path, np.arange(20, dtype=np.uint16).reshape(4, 5))
    frame = {"id": "A", "path": str(path)}
    pipeline._snapshot_inputs({"manifest": {"frames": [frame]}})
    original_read = pipeline._read_frame
    completed = threading.Event()

    def read(frame):
        pixels = original_read(frame)
        completed.set()
        return pixels

    monkeypatch.setattr(pipeline, "_read_frame", read)
    with pytest.raises(GlassAPIError, match="after prefetch") as caught:
        with pipeline._CalibrationIO() as io:
            io.prefetch(frame)
            _wait(completed)
            with path.open("ab") as stream:
                stream.write(b"changed after decoding")
            io.read()
    assert caught.value.code == "input_changed"


@pytest.mark.parametrize("operation", ["read", "save"])
def test_io_failure_propagates_original_error_and_joins_threads(tmp_path, monkeypatch, executors, operation):
    error = OSError(operation + " failed")

    def fail(*args):
        raise error

    monkeypatch.setattr(pipeline, "_read_frame" if operation == "read" else "_save_array", fail)
    with pytest.raises(OSError) as caught:
        with pipeline._CalibrationIO() as io:
            if operation == "read":
                io.prefetch({"path": "raw"})
                io.read()
            else:
                io.save(tmp_path, "A", np.ones((3, 4)))
                io.saved()
    assert caught.value is error
    assert not getattr(error, "__notes__", [])  # Do not report the same error twice.


def test_primary_science_error_survives_concurrent_io_failures(tmp_path, monkeypatch, executors):
    ready = threading.Barrier(3)
    ended = [threading.Event(), threading.Event()]
    primary = RuntimeError("CUDA primary error")

    def fail(index):
        ready.wait(timeout=5)
        ended[index].set()
        raise OSError("background " + str(index))

    monkeypatch.setattr(pipeline, "_read_frame", lambda *args: fail(0))
    monkeypatch.setattr(pipeline, "_save_array", lambda *args: fail(1))
    with pytest.raises(RuntimeError) as caught:
        with pipeline._CalibrationIO() as io:
            io.prefetch({"path": "A"})
            io.save(tmp_path, "A", np.ones((3, 4)))
            ready.wait(timeout=5)
            for event in ended:
                _wait(event)
            raise primary
    assert caught.value is primary
    assert any("prefetch" in note and "background 0" in note for note in primary.__notes__)
    assert any("save" in note and "background 1" in note for note in primary.__notes__)


def test_unconsumed_background_failure_is_not_silently_discarded(monkeypatch, executors):
    error = OSError("unconsumed read failed")
    entered = threading.Event()

    def fail(*args):
        entered.set()
        raise error

    monkeypatch.setattr(pipeline, "_read_frame", fail)
    with pytest.raises(OSError) as caught:
        with pipeline._CalibrationIO() as io:
            io.prefetch({"path": "A"})
            _wait(entered)
    assert caught.value is error


def _prepared():
    ids = ["L1", "L2", "L3"]
    light = {"id": "L", "group_type": "light", "frame_ids": ids, "binning": 1,
             "shape": [4, 5], "calibration_required": True,
             "calibration": {"master_bias": None, "master_dark": None, "master_flat": None},
             "parameters": {"ccData.enabled": False, "ccData.highSigma": 3,
                            "lightOutputPedestalMode": 0, "lightOutputPedestal": 0,
                            "lightOutputPedestalLimit": .0001}}
    return {"request": {"wbpp_parameters": {
                "imageRegistration": False, "localNormalization": False, "integrate": False,
                "subframeWeightingEnabled": True, "subframesWeightsMethod": 0,
            }}, "groups": [light], "light_groups": [light],
            "manifest": {"frames": [{"id": source_id, "path": source_id} for source_id in ids]}}


@pytest.mark.parametrize("extended", [False, True])
def test_runner_overlaps_only_io_preserves_science_order_and_joins_before_success(
        tmp_path, monkeypatch, executors, extended):
    from glass.engine import wbpp_cosmetic, wbpp_calibration_extensions, wbpp_measurement_gpu, wbpp_gpu

    prepared = _prepared()
    prepared["request"]["wbpp_parameters"]["overscanEnabled"] = extended
    ids = prepared["light_groups"][0]["frame_ids"]
    caller = threading.get_ident()
    read_next, release_next = threading.Event(), threading.Event()
    save_started = {key: threading.Event() for key in ids}
    measured = {key: threading.Event() for key in ids}
    saved = {key: threading.Event() for key in ids}
    events, science_order, read_order, workers, contexts = [], [], [], set(), []
    original_save, original_atomic = pipeline._save_array, pipeline._atomic_json
    arrays = {key: np.full((4, 5), (index + 1) / 10, np.float32) for index, key in enumerate(ids)}

    def forbidden_cuda():
        pytest.fail("orchestration tests must not probe CUDA")

    def read(frame):
        assert threading.get_ident() != caller
        workers.add(threading.get_ident())
        read_order.append(frame["id"])
        if frame["id"] == "L2":
            read_next.set()
            _wait(release_next)
        return arrays[frame["id"]].copy()

    def calibrate(raw, **options):
        assert threading.get_ident() == caller
        key = ids[int(round(float(raw[0, 0]) * 10)) - 1]
        science_order.append("calibrate:" + key)
        if key == "L1":
            try:
                _wait(read_next)  # Next FITS read runs while current science is active.
                assert read_order == ["L1", "L2"]  # Never prefetch two frames.
            finally:
                release_next.set()
        return CalibrationResult(raw + np.float32(.01), {"output_pedestal_dn": 0, "source": key})

    def prepare(shape, **options):
        assert threading.get_ident() == caller and shape == (4, 5)
        context = SimpleNamespace(audit={"fixed": True})
        contexts.append(context)
        return context

    def with_context(raw, context):
        assert context is contexts[0]
        return calibrate(raw)

    def save(directory, name, pixels):
        assert threading.get_ident() != caller
        workers.add(threading.get_ident())
        assert not pixels.flags.writeable
        save_started[name].set()
        _wait(measured[name])  # A serial writer would deadlock this test.
        result = original_save(directory, name, pixels)
        saved[name].set()
        return result

    def measure(pixels, source_id, **kwargs):
        assert threading.get_ident() == caller
        assert not pixels.flags.writeable
        _wait(save_started[source_id])
        science_order.append("ic:" + source_id)
        measured[source_id].set()
        return {"frame_id": source_id, "value": float(pixels[0, 0])}

    def atomic(path, document):
        assert threading.get_ident() == caller
        assert saved[path.name.removesuffix("_ic_measurement.json")].is_set()
        return original_atomic(path, document)

    def progress(stage, status, detail=None):
        assert threading.get_ident() == caller
        events.append((stage, status, detail))
        if stage.startswith("calibrate:") and status == "succeeded":
            key = stage.split(":")[1]
            assert saved[key].is_set()
            assert detail["output"]["sha256"] == pipeline._hash(Path(detail["output"]["path"]))
            assert (tmp_path / "calibrated" / (key + "_ic_measurement.json")).is_file()

    monkeypatch.setattr(wbpp_gpu, "_backend", forbidden_cuda)
    monkeypatch.setattr(pipeline, "_read_frame", read)
    monkeypatch.setattr(pipeline, "_save_array", save)
    monkeypatch.setattr(pipeline, "_atomic_json", atomic)
    monkeypatch.setattr(wbpp_cosmetic, "calibrate_light", calibrate)
    monkeypatch.setattr(wbpp_calibration_extensions, "prepare_calibration_context", prepare)
    monkeypatch.setattr(wbpp_calibration_extensions, "calibrate_with_context", with_context)
    monkeypatch.setattr(wbpp_measurement_gpu, "measure_ic_frame_gpu", measure)
    result = pipeline._execute(prepared, tmp_path, progress)
    assert result["included_source_ids"] == ids and result["last_requested_stage"] == "calibration"
    assert science_order == [event + ":" + key for key in ids for event in ("calibrate", "ic")]
    assert read_order == ids and len(workers) <= 2
    assert len(contexts) == int(extended)
    successes = [stage for stage, status, detail in events if stage.startswith("calibrate:") and status == "succeeded"]
    assert successes == ["calibrate:" + key for key in ids]
    for key, value in arrays.items():
        np.testing.assert_array_equal(np.load(result["frames"][key]), value + np.float32(.01))
        metadata = json.loads((tmp_path / "calibrated" / (key + "_ic_measurement.json")).read_text())
        assert metadata["frame_id"] == key


@pytest.mark.parametrize("failure", ["read", "save", "science", "ic", "progress"])
def test_runner_failure_leaves_no_threads_or_false_success(tmp_path, monkeypatch, executors, failure):
    from glass.engine import wbpp_cosmetic, wbpp_measurement_gpu

    error = RuntimeError(failure + " failed")
    events = []
    entered_io = threading.Event()

    def read(frame):
        if frame["id"] == "L2":
            entered_io.set()
        if failure == "read" and frame["id"] == "L1":
            raise error
        return np.full((4, 5), .2, np.float32)

    def calibrate(raw, **options):
        _wait(entered_io)
        if failure == "science":
            raise error
        return CalibrationResult(raw, {"output_pedestal_dn": 0})

    def save(*args):
        if failure == "save":
            raise error
        return {"path": "saved.npy", "sha256": "finished"}

    def measure(*args, **kwargs):
        if failure == "ic":
            raise error
        return {"frame_id": "L1"}

    def progress(stage, status, detail=None):
        if failure == "progress" and stage == "calibrate:L1" and status == "running":
            raise error
        events.append((stage, status))

    monkeypatch.setattr(pipeline, "_read_frame", read)
    monkeypatch.setattr(pipeline, "_save_array", save)
    monkeypatch.setattr(wbpp_cosmetic, "calibrate_light", calibrate)
    monkeypatch.setattr(wbpp_measurement_gpu, "measure_ic_frame_gpu", measure)
    with pytest.raises(RuntimeError) as caught:
        pipeline._execute(_prepared(), tmp_path, progress)
    assert caught.value is error
    assert not any(status == "succeeded" for stage, status in events)


def test_no_calibration_or_ic_still_saves_in_order_with_identical_bytes(tmp_path, monkeypatch, executors):
    from glass.engine import wbpp_cosmetic, wbpp_measurement_gpu

    prepared = _prepared()
    prepared["light_groups"][0]["calibration_required"] = False
    arrays = {key: np.arange(20, dtype=np.float32).reshape(4, 5) for key in ("L1", "L2", "L3")}
    monkeypatch.setattr(pipeline, "_read_frame", lambda frame: arrays[frame["id"]])

    def unexpected(*args, **kwargs):
        pytest.fail("skipped science must remain skipped")

    monkeypatch.setattr(wbpp_cosmetic, "calibrate_light", unexpected)
    monkeypatch.setattr(wbpp_measurement_gpu, "measure_ic_frame_gpu", unexpected)
    result = pipeline._execute(prepared, tmp_path, lambda *args: None)
    baseline = tmp_path / "sequential"
    baseline.mkdir()
    for key, array in arrays.items():
        expected = pipeline._save_array(baseline, key, array)
        assert pipeline._hash(Path(result["frames"][key])) == expected["sha256"]
        assert array.flags.writeable  # The read-only view never mutates caller flags.
