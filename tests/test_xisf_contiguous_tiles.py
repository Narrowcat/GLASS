"""Full-width XISF reads preserve image values, writable buffers and EOF errors."""

from pathlib import Path
import struct

import numpy as np
import pytest

from glass.io.xisf_io import XisfImageReader


def _write(path: Path, sample_format: str, dtype: str):
    values = np.arange(63, dtype=np.dtype(dtype)).reshape(7, 9)
    if np.dtype(dtype).kind == "f":
        values = values / np.array(13, dtype=dtype)
        values[2, 3] = np.nan
        values[4, 5] = np.inf
        values[5, 1] = -np.inf
    data = values.tobytes()
    xml = (f'<xisf version="1.0"><Image geometry="9:7:1" sampleFormat="{sample_format}" '
           f'location="attachment:4096:{len(data)}"/></xisf>').encode()
    header = b"XISF0100" + struct.pack("<II", len(xml), 0) + xml
    path.write_bytes(header + bytes(4096 - len(header)) + data)
    return values


class _CountingStream:
    def __init__(self, stream):
        self.stream = stream
        self.seeks = 0
        self.reads = 0
        self.readintos = 0

    def seek(self, *args):
        self.seeks += 1
        return self.stream.seek(*args)

    def read(self, *args):
        self.reads += 1
        return self.stream.read(*args)

    def readinto(self, *args):
        self.readintos += 1
        return self.stream.readinto(*args)

    def close(self):
        self.stream.close()


@pytest.mark.parametrize("sample_format,dtype", [
    ("Float32", "<f4"), ("Float64", "<f8"), ("UInt8", "u1"),
    ("UInt16", "<u2"), ("UInt32", "<u4"), ("Int16", "<i2"), ("Int32", "<i4"),
])
@pytest.mark.parametrize("output_dtype", [np.float32, np.float64, None])
def test_full_width_contiguous_values_dtype_ownership(tmp_path, sample_format, dtype, output_dtype):
    path = tmp_path / "tile.xisf"
    values = _write(path, sample_format, dtype)
    with XisfImageReader(path) as reader:
        stream = _CountingStream(reader._file)
        reader._file = stream
        tile = reader.read_tile(1, 6, 0, 9, dtype=output_dtype)
        expected = np.asarray(values[1:6], dtype=output_dtype)
        np.testing.assert_array_equal(tile, expected)
        assert tile.dtype == expected.dtype
        assert tile.flags.writeable and tile.flags.c_contiguous
        assert stream.seeks == 1 and stream.readintos == 1 and stream.reads == 0
        tile[0, 0] = 0
        assert reader.read_tile(1, 2, 0, 9, dtype=output_dtype)[0, 0] == expected[0, 0]


def test_cropped_tile_keeps_row_reads_and_values(tmp_path):
    path = tmp_path / "cropped.xisf"
    values = _write(path, "Float32", "<f4")
    with XisfImageReader(path) as reader:
        stream = _CountingStream(reader._file)
        reader._file = stream
        tile = reader.read_tile(1, 6, 2, 8, dtype=np.float64)
        np.testing.assert_array_equal(tile, values[1:6, 2:8].astype(np.float64))
        assert stream.seeks == stream.reads == 5
        assert stream.readintos == 0


@pytest.mark.parametrize("x0", [0, 1])
def test_short_attachment_read_is_still_an_error(tmp_path, x0):
    path = tmp_path / "short.xisf"
    _write(path, "Float32", "<f4")
    with path.open("r+b") as stream:
        stream.truncate(path.stat().st_size - 1)
    with XisfImageReader(path) as reader:
        with pytest.raises(ValueError, match="short XISF tile read"):
            reader.read_tile(5, 7, x0, 9)


@pytest.mark.parametrize("bounds", [(-1, 7, 0, 9), (0, 8, 0, 9), (0, 0, 0, 9), (0, 7, 0, 10)])
def test_invalid_bounds_fail_before_read(tmp_path, bounds):
    path = tmp_path / "bounds.xisf"
    _write(path, "Float32", "<f4")
    with XisfImageReader(path) as reader:
        stream = _CountingStream(reader._file)
        reader._file = stream
        with pytest.raises(ValueError, match="bounds"):
            reader.read_tile(*bounds)
        assert stream.seeks == stream.reads == stream.readintos == 0
