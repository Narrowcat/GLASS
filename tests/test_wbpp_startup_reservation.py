"""Startup races shrink a real physical quota without changing science."""
from types import SimpleNamespace

import pytest

from glass import wbpp_independent_store as assembly
from glass.engine import wbpp_gpu, wbpp_physical_memory
from glass.engine.wbpp_frame_store import CapacityError, GPU_ARENA_GRANULARITY


def prepare(monkeypatch, physical, failures):
    setup, memory, calls = [], [], []
    capacities = iter(physical)
    def configure(**kw):
        setup.append(kw)
        return {'configured': True}
    def query(**kw):
        memory.append(kw)
        return {'free_bytes': 96 * 1024**3, 'pci_bus_id': '0000:01:00.0'}
    monkeypatch.setattr(wbpp_gpu, '_backend', lambda: SimpleNamespace(
        prepare_job_cuda_context=configure, device_memory_info=query))
    def physical_capacity(_):
        capacity = next(capacities)
        return capacity, {'free_bytes': capacity,
                          'physical': {'total_bytes': max(10 * 1024**3, capacity)}}
    monkeypatch.setattr(wbpp_physical_memory, 'initial_physical_capacity', physical_capacity)
    monkeypatch.setattr(assembly, '_available_ram', lambda: 8 * 1024**3)
    def create(**kw):
        calls.append(kw)
        if len(calls) <= failures:
            raise MemoryError('startup allocation race')
        if kw['gpu_budget_bytes'] == 0:
            raise CapacityError('cannot fit fixed arena')
        return SimpleNamespace()
    monkeypatch.setattr(assembly, 'FrameStore', create)
    monkeypatch.setattr(assembly, 'JobRuntime', lambda store, **kw: SimpleNamespace(store=store))
    return setup, memory, calls


def test_failed_reservation_requeries_physical_free_and_rounds_down(tmp_path, monkeypatch):
    setup, memory, calls = prepare(monkeypatch, [8 * 1024**3, 5 * 1024**3 + 12345], 1)
    _, audit = assembly._new_runtime(tmp_path, {})
    assert len(setup) == 1 and len(memory) == 2
    assert [kw['gpu_budget_bytes'] for kw in calls] == [13 * 1024**3 // 2, 7 * 1024**3 // 2]
    assert all(kw['reserve_gpu_arena'] for kw in calls)
    assert audit['budget']['gpu_bytes'] == 7 * 1024**3 // 2
    assert [x['status'] for x in audit['gpu_reservation_attempts']] == ['reservation_failed', 'reserved']


def test_unchanged_free_still_reduces_retry_cap_and_preserves_explicit_upper_limit(tmp_path, monkeypatch):
    _, _, calls = prepare(monkeypatch, [96 * 1024**3] * 2, 1)
    _, audit = assembly._new_runtime(tmp_path, {'gpu_memory_budget_bytes': 4 * 1024**3})
    assert [kw['gpu_budget_bytes'] for kw in calls] == [4 * 1024**3, 3 * 1024**3]
    assert audit['budget']['gpu_bytes'] % GPU_ARENA_GRANULARITY == 0


def test_no_physical_headroom_does_not_use_cuda_only_free(tmp_path, monkeypatch):
    _, _, calls = prepare(monkeypatch, [0], 0)
    with pytest.raises(CapacityError):
        assembly._new_runtime(tmp_path, {})
    assert calls[0]['gpu_budget_bytes'] == 0 and calls[0]['reserve_gpu_arena']


def test_three_failed_reservations_never_open_legacy_context(tmp_path, monkeypatch):
    _, _, calls = prepare(monkeypatch, [8 * 1024**3] * 3, 3)
    with pytest.raises(MemoryError, match='startup allocation race'):
        assembly._new_runtime(tmp_path, {})
    assert len(calls) == 3 and all(kw['reserve_gpu_arena'] for kw in calls)


def test_wddm_reservation_cap_applied_by_default_and_recorded_per_attempt(tmp_path, monkeypatch):
    _, _, calls = prepare(monkeypatch, [90 * 1024**3, 90 * 1024**3], 1)
    cap_bytes = 45 * 1024**3 + 896 * 1024**2  # 45.875 GiB
    cap_calls = []

    def fake_cap(physical_audit):
        cap_calls.append(physical_audit)
        return {'nvml_uuid': 'GPU-test', 'cap_bytes': cap_bytes}

    monkeypatch.setattr(wbpp_physical_memory, 'wddm_reservation_cap', fake_cap)
    _, audit = assembly._new_runtime(tmp_path, {})
    assert len(cap_calls) == 2
    expected_retry = ((cap_bytes * 3 // 4) // GPU_ARENA_GRANULARITY) * GPU_ARENA_GRANULARITY
    assert [kw['gpu_budget_bytes'] for kw in calls] == [cap_bytes, expected_retry]
    assert [r['wddm_reservation']['cap_bytes'] for r in audit['gpu_reservation_attempts']] == [cap_bytes, cap_bytes]


def test_wddm_reservation_cap_respects_smaller_physical_free_and_explicit_budget_precedence(tmp_path, monkeypatch):
    # 1. min(default_from_free, cap): when physical_free is 8 GiB (default 6.5 GiB) < cap (45 GiB), result is 6.5 GiB.
    _, _, calls_small = prepare(monkeypatch, [8 * 1024**3], 0)
    monkeypatch.setattr(wbpp_physical_memory, 'wddm_reservation_cap',
                        lambda _: {'nvml_uuid': 'GPU-test', 'cap_bytes': 45 * 1024**3})
    _, audit_small = assembly._new_runtime(tmp_path, {})
    assert calls_small[0]['gpu_budget_bytes'] == 13 * 1024**3 // 2
    assert audit_small['gpu_reservation_attempts'][0]['wddm_reservation']['cap_bytes'] == 45 * 1024**3

    # 2. Explicit gpu_memory_budget_bytes takes precedence over WDDM cap (even when larger than cap).
    _, _, calls_exp = prepare(monkeypatch, [96 * 1024**3], 0)
    cap_invocations = []
    monkeypatch.setattr(wbpp_physical_memory, 'wddm_reservation_cap',
                        lambda a: cap_invocations.append(a) or {'nvml_uuid': 'GPU-test', 'cap_bytes': 6 * 1024**3})
    _, audit_exp = assembly._new_runtime(tmp_path, {'gpu_memory_budget_bytes': 16 * 1024**3})
    assert calls_exp[0]['gpu_budget_bytes'] == 16 * 1024**3
    assert audit_exp['budget']['gpu_bytes'] == 16 * 1024**3
    assert cap_invocations == []
