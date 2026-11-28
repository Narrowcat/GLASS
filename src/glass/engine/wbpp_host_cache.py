"""Job-local, bounded host fallback for a repeatedly scanned input population.

CUDA residency is attempted by the caller first. This cache admits a fixed
subset of file planes, avoiding a sequential-scan LRU that evicts every image
before its next use. The remaining planes keep bounded disk stripe transport.
"""
from __future__ import annotations

import ctypes
import os

import numpy as np

from glass.engine.wbpp_npy_input import NpyPlane

_GIB = 1024**3


def available_host_bytes() -> int:
    """Query current physical and commit headroom (the smaller one); inability
    to query disables host caching."""
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in (
                    "total", "available", "page_total", "page_available",
                    "virtual_total", "virtual_available", "extended_available")]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
        kernel.GlobalMemoryStatusEx.restype = ctypes.c_int
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
            return 0
        # Allocations are charged against commit, which a small page file can
        # make tighter than free physical RAM.
        return int(min(status.available, status.page_available))
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError, AttributeError):
        return 0


def host_cache_budget(*, available_bytes: int | None = None,
                      requested_bytes: int | None = None) -> int:
    """Leave >=8 GiB and half of currently available RAM for live processing.

    A requested cap can reduce caching, never override headroom protection.
    The default cap is 32 GiB. No page-file capacity is counted as physical RAM.
    """
    if requested_bytes is not None and (type(requested_bytes) is not int or requested_bytes < 0):
        raise ValueError("host cache cap must be a nonnegative integer or None")
    if available_bytes is None:
        available_bytes = available_host_bytes()
    if type(available_bytes) is not int or available_bytes < 0:
        raise ValueError("available host bytes must be a nonnegative integer")
    cap = 32 * _GIB if requested_bytes is None else requested_bytes
    return min(cap, available_bytes // 2, max(0, available_bytes - 8 * _GIB))


class HostPlaneCache:
    """Lazily cache a fixed file subset; caller-owned arrays remain borrowed."""

    def __init__(self, planes, *, budget_bytes: int | None = None,
                 available_bytes: int | None = None):
        self.planes = planes
        self.budget = host_cache_budget(available_bytes=available_bytes, requested_bytes=budget_bytes)
        self._selected = set()
        self._arrays = {}
        self._closed = False
        self._allocation_failures = 0
        self._resident_bytes = 0
        self._peak_bytes = 0
        left = self.budget
        for index, plane in enumerate(planes):
            if isinstance(plane, NpyPlane):
                size = int(plane.shape[0]) * int(plane.shape[1]) * 4
                if size <= left:
                    self._selected.add(index)
                    left -= size

    def get(self, index):
        if self._closed:
            raise RuntimeError("host plane cache is closed")
        if index in self._arrays:
            return self._arrays[index]
        plane = self.planes[index]
        if index not in self._selected:
            return plane
        # A single temporary read-only file mapping is closed immediately.
        # A fresh C-order copy preserves bits, including signed zeros and NaNs.
        try:
            with plane.mapped() as image:
                array = np.array(image, dtype=np.float32, order="C", copy=True)
        except MemoryError:
            self._selected.remove(index)
            self._allocation_failures += 1
            return plane
        array.flags.writeable = False
        self._arrays[index] = array
        self._resident_bytes += array.nbytes
        self._peak_bytes = max(self._peak_bytes, self._resident_bytes)
        return array

    def info(self):
        return {"policy": "fixed_file_subset_after_device_cache",
                "budget_bytes": self.budget, "selected_planes": len(self._selected),
                "resident_planes": len(self._arrays), "resident_bytes": self._resident_bytes,
                "peak_resident_bytes": self._peak_bytes,
                "allocation_failures": self._allocation_failures, "closed": self._closed}

    def close(self):
        self._arrays.clear()
        self._resident_bytes = 0
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
