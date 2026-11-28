"""Compute-ready records finalize without a per-frame persistence barrier."""
import hashlib
import json
import threading

import numpy as np
import pytest

from glass.engine.wbpp_job_runtime import JobRuntime
from tests.test_wbpp_frame_store import make_store, device_frame


def test_deferred_metadata_publishes_completed_checkpoint_state(tmp_path, monkeypatch):
    store = make_store(tmp_path / 'cache')
    runtime = JobRuntime(store, output_dir=tmp_path / 'job')
    handle = device_frame(store, 'result', np.ones((2, 4), np.float32))
    gate, started = threading.Event(), threading.Event()
    original = store._write_npy
    def delayed(*args, **kwargs):
        started.set()
        assert gate.wait(3)
        return original(*args, **kwargs)
    monkeypatch.setattr(store, '_write_npy', delayed)
    artifact = runtime.checkpoint(handle, tmp_path / 'result.npy')
    runtime.defer_json(tmp_path / 'job/result.json', {'outputs': {'pixels': artifact}, 'scientific_value': .123})
    try:
        assert started.wait(2)
        assert not (tmp_path / 'job/result.json').exists()
        with pytest.raises(RuntimeError, match='not all completed'):
            runtime.completed_artifacts()
        gate.set()
        runtime.complete_required(timeout=3)
        metadata = json.loads((tmp_path / 'job/result.json').read_text())
        assert metadata['outputs']['pixels']['persistence'] == 'complete'
        assert metadata['outputs']['pixels']['sha256'] == hashlib.sha256((tmp_path / 'result.npy').read_bytes()).hexdigest()
        assert metadata['scientific_value'] == .123
        assert len(runtime.completed_artifacts()) == 1
    finally:
        gate.set()
        runtime.close(timeout=4)


def test_validation_masks_stream_after_discard_without_population_file(tmp_path):
    store = make_store(tmp_path / 'cache', ram_budget_bytes=0, gpu_budget_bytes=256)
    runtime = JobRuntime(store, output_dir=tmp_path / 'job', validation_internal_masks=True)
    masks = [np.array([[0, 1, 2, 3], [3, 2, 1, 0]], np.uint8), np.full((2, 4), 2, np.uint8)]
    handles = {str(i): device_frame(store, str(i), array) for i, array in enumerate(masks)}
    runtime.observe_internal_masks('integration', handles)
    for handle in handles.values():
        runtime.discard(handle)
    runtime.complete_required(timeout=3)
    report = json.loads((tmp_path / 'job/validation_masks/integration.json').read_text())
    assert report['population_shape'] == [2, 2, 4]
    assert report['payload_sha256'] == hashlib.sha256(b''.join(x.tobytes() for x in masks)).hexdigest()
    assert [x['payload_sha256'] for x in report['frames']] == [hashlib.sha256(x.tobytes()).hexdigest() for x in masks]
    assert not list((tmp_path / 'job').rglob('*.npy'))
    assert store.stats()['ram_peak_bytes'] == 0
    runtime.close(timeout=3)


def test_production_does_no_mask_observation_or_readback(tmp_path):
    store = make_store(tmp_path / 'cache')
    with JobRuntime(store, output_dir=tmp_path / 'job') as runtime:
        assert runtime.observe_internal_masks('integration', {}) is None
        assert store.stats()['bytes_d2h'] == 0
        assert store.stats()['bytes_write'] == 0
