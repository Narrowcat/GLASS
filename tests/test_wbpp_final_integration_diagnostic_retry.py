import pytest

from glass.engine.wbpp_final_integration import _diagnostic_with_arena_reclaim


class FakeStore:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def reclaim_gpu_contiguous(self, nbytes, *, protected=(), force_one=False, drain_idle=False):
        self.calls.append((nbytes, tuple(protected), force_one, drain_idle))
        return self.results.pop(0)


def exhausted(requested):
    return MemoryError(f"fixed_gpu_arena_exhausted: requested={requested} available=5 largest=4")


def test_fragmentation_reclaims_then_drains_before_the_last_attempt():
    store, attempts = FakeStore([True, True]), []

    def call():
        attempts.append(1)
        if len(attempts) < 3:
            raise exhausted(122412288)
        return "diagnostics"

    assert _diagnostic_with_arena_reclaim(store, ("pixels",), call) == "diagnostics"
    assert store.calls == [(122412288, ("pixels",), True, False), (122412288, ("pixels",), True, True)]


def test_third_exhaustion_is_raised():
    store = FakeStore([True, True])
    with pytest.raises(MemoryError, match="fixed_gpu_arena_exhausted"):
        _diagnostic_with_arena_reclaim(store, (), lambda: (_ for _ in ()).throw(exhausted(7)))
    assert len(store.calls) == 2


def test_retry_continues_after_an_empty_reclaim_and_other_errors_are_not_retried():
    # Garbage collection between attempts can free hidden owners even when
    # FrameStore has no idle cache to reclaim.
    store, attempts = FakeStore([False, False]), []

    def call():
        attempts.append(1)
        if len(attempts) < 2:
            raise exhausted(7)
        return "diagnostics"

    assert _diagnostic_with_arena_reclaim(store, (), call) == "diagnostics"
    assert len(store.calls) == 1
    store = FakeStore([])
    with pytest.raises(MemoryError, match="out of memory"):
        _diagnostic_with_arena_reclaim(store, (), lambda: (_ for _ in ()).throw(MemoryError("out of memory")))
    assert store.calls == []
