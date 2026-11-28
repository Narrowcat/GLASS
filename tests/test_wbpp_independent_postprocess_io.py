"""Small CPU-only tests of LPS/CC I/O scheduling; no CUDA or benchmark data."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from glass import wbpp_independent as pipeline


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    from glass.engine import wbpp_gpu

    def forbidden():
        pytest.fail("postprocessing I/O tests must not probe or execute CUDA")

    monkeypatch.setattr(wbpp_gpu, "_backend", forbidden)


@pytest.fixture
def executors(monkeypatch):
    created = []

    def create(**options):
        assert options["max_workers"] == 2
        executor = ThreadPoolExecutor(**options)
        created.append(executor)
        return executor

    monkeypatch.setattr(pipeline, "ThreadPoolExecutor", create)
    yield created
    for executor in created:
        assert executor._shutdown
        assert len(executor._threads) <= 2
        assert all(not thread.is_alive() for thread in executor._threads)


def _wait(event):
    assert event.wait(5), "postprocessing I/O test synchronization timed out"


def _inputs(tmp_path, ids=("F3", "F1", "F2")):
    directory = tmp_path / "input"
    directory.mkdir()
    arrays = {key: np.full((4, 5), index + 1, np.float32) for index, key in enumerate(ids)}
    paths = {key: pipeline._save_array(directory, key, pixels)["path"] for key, pixels in arrays.items()}
    destination = tmp_path / "output"
    destination.mkdir()
    return paths, arrays, destination


def test_postprocess_overlaps_one_eager_read_and_one_save_with_main_thread_science(
        tmp_path, monkeypatch, executors):
    current, arrays, directory = _inputs(tmp_path)
    ids = list(current)
    caller = threading.get_ident()
    second_read, release_read, third_read, first_save, second_science = (threading.Event() for _ in range(5))
    saved = {key: threading.Event() for key in ids}
    read_order, science_order, progress_events, workers = [], [], [], set()
    original_read, original_save = pipeline._read_calibrated_frame, pipeline._save_array

    def read(frame):
        assert threading.get_ident() != caller
        workers.add(threading.get_ident())
        key = Path(frame["path"]).stem
        read_order.append(key)
        if key == ids[1]:
            second_read.set()
            _wait(release_read)
        if key == ids[2]:
            third_read.set()
        pixels = original_read(frame)
        assert type(pixels) is np.ndarray  # A mmap would defer disk faults to the GPU caller.
        return pixels

    def transform(pixels):
        assert threading.get_ident() == caller and not pixels.flags.writeable
        key = ids[int(pixels[0, 0]) - 1]
        science_order.append(key)
        if key == ids[0]:
            try:
                _wait(second_read)
                assert read_order == ids[:2]
            finally:
                release_read.set()
        if key == ids[1]:
            try:
                _wait(first_save)
                _wait(third_read)
                assert read_order == ids
                assert not saved[ids[0]].is_set()
            finally:
                second_science.set()
        return SimpleNamespace(pixels=pixels + np.float32(.25), audit={"source_id": key})

    def save(folder, key, pixels):
        assert threading.get_ident() != caller and not pixels.flags.writeable
        workers.add(threading.get_ident())
        if key == ids[0]:
            first_save.set()
            _wait(second_science)  # Serial write-before-next-GPU scheduling would deadlock.
        result = original_save(folder, key, pixels)
        saved[key].set()
        return result

    def progress(stage, status, detail=None):
        assert threading.get_ident() == caller
        progress_events.append((stage, status, detail))
        if status == "succeeded":
            key = stage.split(":")[1]
            assert saved[key].is_set()
            assert detail["output"]["sha256"] == pipeline._hash(Path(detail["output"]["path"]))
            assert detail["audit"] == {"source_id": key}
            assert detail["inherited_properties"] == ["IC_signal_noise", "PEDESTAL"]

    monkeypatch.setattr(pipeline, "_read_calibrated_frame", read)
    monkeypatch.setattr(pipeline, "_save_array", save)
    pipeline._postprocess_frames(current, directory, "linear_pattern", transform, progress)
    assert read_order == science_order == ids and len(workers) == 2
    assert len(executors) == 1
    for status in ("running", "succeeded"):
        assert [stage for stage, state, _ in progress_events if state == status] == ["linear_pattern:" + key for key in ids]
    for key in ids:
        np.testing.assert_array_equal(np.load(current[key]), arrays[key] + np.float32(.25))
        assert arrays[key].flags.writeable


@pytest.mark.parametrize("count", [0, 1])
def test_empty_or_single_frame_drains_and_preserves_caller_array_flags(tmp_path, monkeypatch, executors, count):
    current, arrays, directory = _inputs(tmp_path, ("only",) if count else ())
    events = []
    monkeypatch.setattr(pipeline, "_read_calibrated_frame", lambda frame: arrays["only"])

    def transform(pixels):
        assert not pixels.flags.writeable
        return SimpleNamespace(pixels=pixels, audit={})

    pipeline._postprocess_frames(current, directory, "cosmetic_template", transform,
                                 lambda *event: events.append(event))
    assert len(events) == 2 * count
    if count:
        assert arrays["only"].flags.writeable
        assert events[-1][1] == "succeeded"
        np.testing.assert_array_equal(np.load(current["only"]), arrays["only"])


@pytest.mark.parametrize("failure", ["read_first", "read_second", "science_second", "save_first", "hash_first",
                                     "running_second", "succeeded_first"])
def test_postprocess_failure_propagates_and_never_publishes_failed_output(
        tmp_path, monkeypatch, executors, failure):
    current, _, directory = _inputs(tmp_path)
    ids = list(current)
    error = OSError(failure)
    events = []
    original_read, original_save, original_hash = pipeline._read_calibrated_frame, pipeline._save_array, pipeline._hash

    def read(frame):
        key = Path(frame["path"]).stem
        if failure == "read_first" and key == ids[0] or failure == "read_second" and key == ids[1]:
            raise error
        return original_read(frame)

    def transform(pixels):
        if failure == "science_second" and pixels[0, 0] == 2:
            raise error
        return SimpleNamespace(pixels=pixels + np.float32(.5), audit={})

    def save(folder, key, pixels):
        if failure == "save_first" and key == ids[0]:
            raise error
        return original_save(folder, key, pixels)

    def digest(path):
        if failure == "hash_first" and path == directory / (ids[0] + ".npy"):
            raise error
        return original_hash(path)

    def progress(stage, status, detail=None):
        if ((failure == "running_second" and stage.endswith(ids[1]) and status == "running")
                or (failure == "succeeded_first" and stage.endswith(ids[0]) and status == "succeeded")):
            raise error
        events.append((stage, status))

    monkeypatch.setattr(pipeline, "_read_calibrated_frame", read)
    monkeypatch.setattr(pipeline, "_save_array", save)
    monkeypatch.setattr(pipeline, "_hash", digest)
    with pytest.raises(OSError) as caught:
        pipeline._postprocess_frames(current, directory, "cosmetic_template", transform, progress)
    assert caught.value is error
    assert not any(status == "succeeded" for _, status in events)


def test_postprocess_science_failure_remains_primary_when_previous_writer_also_fails(
        tmp_path, monkeypatch, executors):
    current, _, directory = _inputs(tmp_path)
    second_science, writer_started = threading.Event(), threading.Event()
    primary, secondary = RuntimeError("science failed"), OSError("writer failed")

    def transform(pixels):
        if pixels[0, 0] == 2:
            _wait(writer_started)
            second_science.set()
            raise primary
        return SimpleNamespace(pixels=pixels + np.float32(.5), audit={})

    def save(*args):
        writer_started.set()
        _wait(second_science)
        raise secondary

    monkeypatch.setattr(pipeline, "_save_array", save)
    with pytest.raises(RuntimeError) as caught:
        pipeline._postprocess_frames(current, directory, "linear_pattern", transform, lambda *args: None)
    assert caught.value is primary
    assert any("save" in note and "writer failed" in note for note in primary.__notes__)


def test_lps_then_template_keeps_pixel_bytes_parameters_metadata_and_stage_barrier(
        tmp_path, monkeypatch, executors):
    from glass.engine import wbpp_final_integration, wbpp_linear_pattern, wbpp_cosmetic_template
    from glass import wbpp_independent_integration

    calibrated, arrays, output = _inputs(tmp_path)
    original_paths = dict(calibrated)
    ids = list(calibrated)
    caller = threading.get_ident()
    calls, events = [], []
    master = np.full((4, 5), .125, np.float32)
    config = {"useMasterDark": True, "hotDarkCheck": True, "masterDarkPath": "template-dark"}
    external = {"path": "template-dark", "input_snapshot": {"bytes": 123}}
    audits = {key: {"output_pedestal_dn": index} for index, key in enumerate(ids)}

    def integrate(paths, models, weights, **options):
        assert threading.get_ident() == caller
        assert paths == list(original_paths.values()) and models == [None] * 3 and weights == [1.] * 3
        assert options["source_ids"] == ids and options["pedestals_dn16"] == [0, 1, 2]
        assert options["normalization"] == "additive_with_scaling" and options["weight_mode"] == "DontCare"
        assert options["wbpp_parameters"]["combination"] == "average"
        return SimpleNamespace(pixels=master, audit={"reference": True})

    def detect(pixels, **options):
        assert threading.get_ident() == caller and pixels is master
        assert options == {"mode": 2, "rejection_limit": 7}
        return SimpleNamespace(audit={"detection": True})

    def lps(pixels, defects):
        assert threading.get_ident() == caller
        calls.append("lps")
        return SimpleNamespace(pixels=pixels + np.float32(.25), audit={"lps": True})

    def reference(path, *, expected):
        assert threading.get_ident() == caller and path == "template-dark" and expected is external
        assert sum(stage.startswith("linear_pattern:") and status == "succeeded" for stage, status, _ in events) == 3
        return master, {"source": path}

    def cosmetic(pixels, parameters, *, master_dark):
        assert threading.get_ident() == caller and parameters is config and master_dark is master
        calls.append("cc")
        return SimpleNamespace(pixels=pixels * np.float32(.5), audit={"cc": True})

    def progress(stage, status, detail=None):
        assert threading.get_ident() == caller
        events.append((stage, status, detail))

    monkeypatch.setattr(wbpp_final_integration, "integrate_gpu", integrate)
    monkeypatch.setattr(wbpp_linear_pattern, "detect", detect)
    monkeypatch.setattr(wbpp_linear_pattern, "apply", lps)
    monkeypatch.setattr(wbpp_cosmetic_template, "cosmetic_correct", cosmetic)
    monkeypatch.setattr(wbpp_independent_integration, "integration_settings", lambda params: {})
    monkeypatch.setattr(pipeline, "_read_reference", reference)
    result = pipeline._postprocess_calibrated(
        calibrated, {"ccData.CCTemplate": "T"},
        {"linearPatternSubtraction": True, "linearPatternSubtractionMode": 2,
         "linearPatternSubtractionRejectionLimit": 7},
        {"options": {"tile_rows": 32}, "process_templates": {"T": {"parameters": config}}},
        output, progress, audits, [external])
    assert calls == ["lps"] * 3 + ["cc"] * 3 and len(executors) == 2
    assert calibrated == original_paths and list(result) == ids
    assert audits == {key: {"output_pedestal_dn": index} for index, key in enumerate(ids)}
    baseline = tmp_path / "sequential"
    baseline.mkdir()
    for key in ids:
        expected = pipeline._save_array(baseline, key, (arrays[key] + np.float32(.25)) * np.float32(.5))
        assert pipeline._hash(Path(result[key])) == expected["sha256"]
