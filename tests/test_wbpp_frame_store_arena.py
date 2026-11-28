"""CPU checks that fixed physical quota is passed to the native owner once."""
from types import SimpleNamespace

import pytest

from glass.engine.wbpp_frame_store import CapacityError, GPU_ARENA_GRANULARITY, FrameStore
from tests.test_wbpp_frame_store import FakeBackend


def options(tmp_path, **overrides):
    values = dict(gpu_budget_bytes=3 * GPU_ARENA_GRANULARITY + 12345,
                  ram_budget_bytes=256, write_queue_bytes=256,
                  transient_budget_bytes=16, chunk_bytes=16, temp_root=tmp_path,
                  reserve_gpu_arena=True)
    values.update(overrides)
    return values


def test_native_factory_receives_rounded_fixed_quota_and_device(tmp_path, monkeypatch):
    from glass.engine import wbpp_gpu
    calls, backend = [], FakeBackend()
    def create(**kw):
        calls.append(kw)
        return backend
    monkeypatch.setattr(wbpp_gpu, '_backend', lambda: SimpleNamespace(create_job_transfer_context=create))
    with FrameStore(**options(tmp_path, device_id=7)) as store:
        assert store.gpu_budget_bytes == 3 * GPU_ARENA_GRANULARITY
        assert store.budget_info()['gpu_budget_bytes'] == store.gpu_budget_bytes
    assert calls == [dict(device_id=7, reserved_gpu_bytes=3 * GPU_ARENA_GRANULARITY)]


def test_injected_backend_must_reserve_the_same_arena(tmp_path):
    backend, calls = FakeBackend(), []
    backend.reserve_gpu_arena = calls.append
    with FrameStore(**options(tmp_path, backend=backend)) as store:
        assert calls == [store.gpu_budget_bytes]


@pytest.mark.parametrize('capacity', [0, 1, GPU_ARENA_GRANULARITY - 1])
def test_zero_rounded_capacity_never_creates_unbounded_context(tmp_path, monkeypatch, capacity):
    from glass.engine import wbpp_gpu
    monkeypatch.setattr(wbpp_gpu, '_backend', lambda: pytest.fail('no native call with zero quota'))
    with pytest.raises(CapacityError):
        FrameStore(**options(tmp_path, gpu_budget_bytes=capacity))


def test_reservation_failure_is_not_silently_changed_to_legacy(tmp_path):
    backend, calls = FakeBackend(), []
    primary = MemoryError('fixed reservation failed')
    def reserve(size):
        calls.append(size)
        raise primary
    backend.reserve_gpu_arena = reserve
    with pytest.raises(MemoryError) as caught:
        FrameStore(**options(tmp_path, backend=backend))
    assert caught.value is primary
    assert calls == [3 * GPU_ARENA_GRANULARITY]
