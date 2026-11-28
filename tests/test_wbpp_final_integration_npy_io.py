"""Small CPU-only tests of II input layout, bounded buffers and resource release."""
from contextlib import contextmanager
import os
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_final_integration as final, wbpp_gpu
from glass.engine.wbpp_npy_input import NpyInputError, NpyPlane


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("version", [(1, 0), (2, 0), (3, 0)])
def test_npy_header_versions_and_row_stripes_preserve_bits(tmp_path, order, version):
    bits = np.arange(77, dtype=np.uint32).reshape(11, 7) + np.uint32(0x3e000000)
    bits[0, :5] = [0, 0x80000000, 0x7fc12345, 0x7f800000, 0xff800000]
    image = np.array(bits.view(np.float32), order=order)
    path = tmp_path / "plane.npy"
    with path.open("wb") as stream:
        np.lib.format.write_array(stream, image, version=version, allow_pickle=False)
    source = NpyPlane.inspect(path)
    assert source.fortran_order == (order == "F") and source.shape == image.shape
    for first, last in [(0, 3), (3, 8), (8, 11)]:
        target = np.empty((last - first, 7), np.float32)
        source.read_rows(first, last, target)
        np.testing.assert_array_equal(target.view(np.uint32), bits[first:last])
    with source.mapped() as mapped:
        np.testing.assert_array_equal(mapped.view(np.uint32), bits)
        mapping = mapped._mmap
        assert not mapping.closed
    assert mapping.closed


@pytest.mark.parametrize("image", [np.ones((3, 4), np.float64), np.ones((3, 4), np.uint16),
                                   np.ones((3, 4), dtype=">f4"), np.ones((2, 3, 4), np.float32),
                                   np.empty((0, 4), np.float32), np.array([[object()]], object)])
def test_unsupported_npy_planes_fail_during_header_inspection(tmp_path, image):
    path = tmp_path / "bad.npy"
    np.save(path, image)
    with pytest.raises(NpyInputError, match="Float32 planes"):
        NpyPlane.inspect(path)


def test_truncated_npy_is_rejected_before_mapping(tmp_path):
    path = tmp_path / "short.npy"
    np.save(path, np.ones((3, 4), np.float32))
    with path.open("r+b") as stream:
        stream.truncate(path.stat().st_size - 1)
    with pytest.raises(NpyInputError, match="truncated"):
        NpyPlane.inspect(path)


@pytest.mark.parametrize("payload", [
    b"\x93NUMPY\x03\x00" + struct.pack("<I", 10001),
    b"\x93NUMPY\x03\x00" + struct.pack("<I", 20) + b"{}",
    b"\x93NUMPY\x03\x00" + struct.pack("<I", 2) + b"{}",
    b"\x93NUMPY\x09\x00",
])
def test_malformed_or_oversized_headers_fail_without_mapping(tmp_path, payload):
    path = tmp_path / "bad.npy"
    path.write_bytes(payload)
    with pytest.raises(NpyInputError, match="header"):
        NpyPlane.inspect(path)


def _tracked_files(monkeypatch, *, short_reads=False, fail_read=False):
    original = Path.open
    state = SimpleNamespace(active=0, peak=0, closed=0, read_sizes=[])

    class Tracked:
        def __init__(self, stream):
            self.stream = stream
            state.active += 1
            state.peak = max(state.peak, state.active)

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            try:
                self.stream.close()
            finally:
                state.active -= 1
                state.closed += 1

        def readinto(self, target):
            if fail_read:
                raise OSError("injected input failure")
            state.read_sizes.append(len(target))
            return self.stream.readinto(target[:3] if short_reads else target)

    monkeypatch.setattr(Path, "open", lambda path, *args, **kwargs: Tracked(original(path, *args, **kwargs)))
    return state


def test_short_readinto_is_completed_and_handle_closed(tmp_path, monkeypatch):
    path = tmp_path / "plane.npy"
    image = np.arange(35, dtype=np.float32).reshape(5, 7)
    np.save(path, image)
    source = NpyPlane.inspect(path)
    state = _tracked_files(monkeypatch, short_reads=True)
    target = np.empty((2, 7), np.float32)
    source.read_rows(2, 4, target)
    np.testing.assert_array_equal(target, image[2:4])
    assert state.peak == 1 and state.active == 0 and state.closed == 1
    assert len(state.read_sizes) > 1


def test_file_change_rejected_and_open_handle_released(tmp_path, monkeypatch):
    path = tmp_path / "plane.npy"
    np.save(path, np.ones((3, 4), np.float32))
    source = NpyPlane.inspect(path)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    state = _tracked_files(monkeypatch)
    with pytest.raises(NpyInputError, match="changed"):
        source.read_rows(0, 1, np.empty((1, 4), np.float32))
    assert state.active == 0 and state.closed == 1


@pytest.mark.parametrize("order", ["C", "F"])
def test_statistics_failure_closes_only_owned_file_mapping(tmp_path, monkeypatch, order):
    path = tmp_path / "plane.npy"
    np.save(path, np.array(np.ones((3, 4), np.float32), order=order))
    source = NpyPlane.inspect(path)
    original = NpyPlane.mapped
    mappings = []

    @contextmanager
    def capture(self):
        with original(self) as mapped:
            mappings.append(mapped._mmap)
            yield mapped

    monkeypatch.setattr(NpyPlane, "mapped", capture)

    def fail(image):
        assert image.flags.c_contiguous
        raise RuntimeError("injected statistics failure")

    with pytest.raises(RuntimeError, match="injected statistics failure"):
        final._reference_statistics(SimpleNamespace(final_integration_reference_statistics=fail), source)
    assert len(mappings) == 1 and mappings[0].closed
    caller_map = np.load(path, mmap_mode="r")
    try:
        with pytest.raises(RuntimeError, match="injected statistics failure"):
            final._reference_statistics(SimpleNamespace(final_integration_reference_statistics=fail), final._image(caller_map))
        assert not caller_map._mmap.closed
        np.testing.assert_array_equal(caller_map, 1)
    finally:
        caller_map._mmap.close()


def _native(monkeypatch):
    contexts, tiles, pointers, statistics = [], [], [], []

    class Workspace:
        def __init__(self, *args, **kwargs):
            self.closed = False
            contexts.append(self)

        def integrate_tile(self, samples, origin_y, **kwargs):
            assert samples.flags.c_contiguous
            tiles.append((origin_y, samples.copy()))
            pointers.append(samples.__array_interface__["data"][0])
            shape = samples.shape[1:]
            return {"pixels": samples[0].copy(), "coverage": np.full(shape, len(samples), np.uint32),
                    "rejection_low": np.zeros(shape, np.float32), "rejection_high": np.zeros(shape, np.float32),
                    "counts": {}, "minimum": 0., "maximum": .9}

        def info(self):
            return {"closed": self.closed, "tile_calls": len(tiles)}

        def close(self):
            self.closed = True

    def stats(image):
        statistics.append(image.copy())
        return np.array([.2, .01, .01, .02, .02, image.size])

    native = SimpleNamespace(cuda_final_integration=True, cuda_expanded_integration=True,
        create_final_integration_workspace=Workspace,
        final_integration_reference_statistics=stats,
        final_integration_metadata=lambda values, *args: {"statistics": values},
        final_integration_weights=lambda values, *args: {"normalized_weights": np.ones(len(values)),
            "selected": np.ones(len(values), np.uint8), "normalized_pedestals": np.zeros(len(values))})
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: native)
    return SimpleNamespace(contexts=contexts, tiles=tiles, pointers=pointers, statistics=statistics)


@pytest.mark.parametrize("normalization", ["none", "additive_with_scaling"])
def test_integration_uses_one_compact_buffer_and_at_most_one_file_mapping(tmp_path, monkeypatch, normalization):
    expected = np.arange(3 * 9 * 7, dtype=np.float32).reshape(3, 9, 7) / np.float32(300)
    paths = []
    for index, order in enumerate(("C", "F", "C")):
        path = tmp_path / f"plane{index}.npy"
        np.save(path, np.array(expected[index], order=order))
        paths.append(path)
    native = _native(monkeypatch)
    original = NpyPlane.mapped
    active, peak, mappings = 0, 0, []

    @contextmanager
    def watch(self):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            with original(self) as mapped:
                mappings.append(mapped._mmap)
                yield mapped
        finally:
            active -= 1

    monkeypatch.setattr(NpyPlane, "mapped", watch)
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("path inputs must not create long-lived np.load mappings"))
    result = final.integrate_gpu(paths, [None] * 3, [1.] * 3, tile_rows=4,
                                normalization=normalization, wbpp_parameters={"rejection": "none"},
                                device_cache_bytes=0, host_cache_bytes=0)
    assert [tile.shape for _, tile in native.tiles] == [(3, 4, 7), (3, 4, 7), (3, 1, 7)]
    assert len(set(native.pointers)) == 1
    np.testing.assert_array_equal(np.concatenate([tile for _, tile in native.tiles], axis=1), expected)
    assert active == 0 and peak == (1 if normalization == "additive_with_scaling" else 0)
    assert all(mapping.closed for mapping in mappings)
    assert all(context.closed for context in native.contexts)
    assert result.audit["input_io"]["transfer_buffer_bytes"] == 3 * 4 * 7 * 4
    assert result.audit["input_io"]["fortran_file_planes"] == 1


def test_mixed_path_strided_array_and_caller_memmap_remain_supported(tmp_path, monkeypatch):
    image = np.arange(35, dtype=np.float32).reshape(5, 7) / np.float32(100)
    path = tmp_path / "plane.npy"
    np.save(path, image)
    caller_map = np.load(path, mmap_mode="r")
    native = _native(monkeypatch)
    try:
        result = final.integrate_gpu([path, image[:, ::-1], caller_map], [None] * 3, [1.] * 3,
                                    normalization="none", tile_rows=2, device_cache_bytes=0, host_cache_bytes=0)
        actual = np.concatenate([tile for _, tile in native.tiles], axis=1)
        np.testing.assert_array_equal(actual, np.stack([image, image[:, ::-1], image]))
        assert not caller_map._mmap.closed and result.audit["input_io"]["file_planes"] == 1
    finally:
        caller_map._mmap.close()


def test_input_read_error_closes_handle_and_gpu_workspace(tmp_path, monkeypatch):
    path = tmp_path / "plane.npy"
    np.save(path, np.full((5, 7), .2, np.float32))
    native = _native(monkeypatch)
    state = _tracked_files(monkeypatch, fail_read=True)
    with pytest.raises(OSError, match="injected input failure"):
        final.integrate_gpu([path] * 3, [None] * 3, [1.] * 3, normalization="none", tile_rows=2,
                            device_cache_bytes=0, host_cache_bytes=0)
    assert state.active == 0 and state.peak == 1
    assert len(native.contexts) == 1 and native.contexts[0].closed
    assert not native.tiles
