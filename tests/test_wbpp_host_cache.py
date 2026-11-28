import ctypes
import os

import numpy as np
import pytest

from glass import wbpp_independent_store
from glass.engine import wbpp_host_cache
from glass.engine.wbpp_host_cache import HostPlaneCache, host_cache_budget
from glass.engine.wbpp_npy_input import NpyPlane


def test_host_budget_reserves_physical_headroom():
    gib = 1024**3
    assert host_cache_budget(available_bytes=0) == 0
    assert host_cache_budget(available_bytes=7*gib) == 0
    assert host_cache_budget(available_bytes=10*gib) == 2*gib
    assert host_cache_budget(available_bytes=50*gib) == 25*gib
    assert host_cache_budget(available_bytes=100*gib) == 32*gib
    assert host_cache_budget(available_bytes=50*gib, requested_bytes=0) == 0
    assert host_cache_budget(available_bytes=10*gib, requested_bytes=100*gib) == 2*gib


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_invalid_cap(bad):
    with pytest.raises(ValueError):
        host_cache_budget(available_bytes=20*1024**3, requested_bytes=bad)


def test_fixed_subset_is_bit_exact_and_does_not_churn(tmp_path):
    original = np.arange(35, dtype=np.float32).reshape(5, 7)
    original.view(np.uint32)[0, :3] = [0x80000000, 0x7fc01234, 0x7f800000]
    planes = []
    for index in range(4):
        path = tmp_path / f"{index}.npy"
        np.save(path, np.asfortranarray(original) if index%2 else original)
        planes.append(NpyPlane.inspect(path))
    with HostPlaneCache(planes, budget_bytes=original.nbytes*2,
                        available_bytes=20*1024**3) as cache:
        a, b = cache.get(0), cache.get(1)
        for _ in range(3):
            assert cache.get(2) is planes[2]
            assert cache.get(3) is planes[3]
            assert cache.get(0) is a and cache.get(1) is b
        for array in (a, b):
            assert array.flags.c_contiguous and not array.flags.writeable
            np.testing.assert_array_equal(array.view(np.uint32), original.view(np.uint32))
        assert cache.info()["resident_bytes"] == original.nbytes*2
    assert cache.info()["resident_bytes"] == 0
    with pytest.raises(RuntimeError, match="closed"):
        cache.get(0)


def test_does_not_close_caller_mapping(tmp_path):
    path = tmp_path / "borrowed.npy"
    np.save(path, np.ones((3, 4), np.float32))
    array = np.load(path, mmap_mode="r")
    with HostPlaneCache([array], available_bytes=20*1024**3) as cache:
        assert cache.get(0) is array
        assert cache.info()["resident_bytes"] == 0
    assert not array._mmap.closed
    array._mmap.close()


def test_changed_file_is_not_silently_accepted(tmp_path):
    path = tmp_path / "changed.npy"
    np.save(path, np.ones((3, 4), np.float32))
    plane = NpyPlane.inspect(path)
    path.write_bytes(b"truncated")
    with HostPlaneCache([plane], available_bytes=20*1024**3) as cache:
        with pytest.raises(ValueError, match="changed"):
            cache.get(0)


def test_oom_falls_back_to_file_without_retry_churn(tmp_path, monkeypatch):
    path = tmp_path / "oom.npy"
    np.save(path, np.ones((3, 4), np.float32))
    plane = NpyPlane.inspect(path)
    def fail(*args, **kwargs):
        raise MemoryError("injected")
    monkeypatch.setattr("glass.engine.wbpp_host_cache.np.array", fail)
    with HostPlaneCache([plane], available_bytes=20*1024**3) as cache:
        assert cache.get(0) is plane
        assert cache.get(0) is plane
        assert cache.info()["allocation_failures"] == 1


@pytest.mark.skipif(os.name != "nt", reason="Windows commit accounting")
def test_host_headroom_is_capped_by_commit(monkeypatch):
    # 13700 (2026-10-16): 17.5 GB free physical RAM but 5.5 GB commit with a
    # 2 GB page file; a 5080 full200 job sized its RAM tier from physical RAM
    # and died in np.empty.
    gib = 1024**3

    class Query:
        argtypes = restype = None

        def __call__(self, ref):
            status = ref._obj
            fields = dict(type(status)._fields_)
            status.available = 17 * gib
            for name in ("available_page", "page_available"):
                if name in fields:
                    setattr(status, name, 5 * gib)
            return 1

    class Kernel:
        GlobalMemoryStatusEx = Query()

    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: Kernel())
    assert wbpp_independent_store._available_ram() == 5 * gib
    assert wbpp_host_cache.available_host_bytes() == 5 * gib
