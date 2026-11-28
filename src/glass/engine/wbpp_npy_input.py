"""Bounded transport for immutable normalized Float32 NPY image planes.

Descriptors own no file handles or mappings. A statistics call can temporarily
map one complete image; tile reads copy bytes into caller-owned storage without
mapping the complete input population. No pixel arithmetic is performed here.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import struct
from typing import BinaryIO, Iterator

import numpy as np


class NpyInputError(ValueError):
    pass


def _signature(stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _header(stream: BinaryIO, version: tuple[int, int]):
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(stream)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(stream)
    if version != (3, 0):
        raise NpyInputError(f"unsupported NPY format version: {version}")
    # NumPy has no public v3 header reader. v3 keeps the uint32 length field
    # from v2 but encodes its Python-literal dictionary with UTF-8.
    length_bytes = stream.read(4)
    if len(length_bytes) != 4:
        raise NpyInputError("truncated NPY header length")
    length = struct.unpack("<I", length_bytes)[0]
    if length > 10000:  # Same default trust boundary as np.load.
        raise NpyInputError("NPY header exceeds maximum size")
    header_bytes = stream.read(length)
    if len(header_bytes) != length:
        raise NpyInputError("truncated NPY header")
    try:
        header = ast.literal_eval(header_bytes.decode("utf-8"))
    except (SyntaxError, ValueError) as error:
        raise NpyInputError("invalid NPY header dictionary") from error
    if (not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}
            or not isinstance(header["fortran_order"], bool)
            or not isinstance(header["shape"], tuple)
            or not all(isinstance(size, int) for size in header["shape"])):
        raise NpyInputError("invalid NPY header fields")
    return header["shape"], header["fortran_order"], np.lib.format.descr_to_dtype(header["descr"])


def _read_exact(stream: BinaryIO, target: np.ndarray) -> None:
    """Fill a contiguous byte view, including legal short FileIO reads."""
    view = memoryview(target).cast("B")
    try:
        offset = 0
        while offset < len(view):
            count = stream.readinto(view[offset:])
            if not count:
                raise NpyInputError("truncated NPY pixel data")
            offset += count
    finally:
        view.release()


@dataclass(frozen=True)
class NpyPlane:
    path: Path
    shape: tuple[int, int]
    fortran_order: bool
    data_offset: int
    signature: tuple[int, int, int, int, int]

    @classmethod
    def inspect(cls, path: str | Path) -> NpyPlane:
        path = Path(path).resolve(strict=True)
        if path.suffix.casefold() != ".npy":
            raise NpyInputError("file inputs must be normalized Float32 NPY planes")
        # Read only the header; np.load(mmap_mode=...) would keep whole input
        # image mappings alive even though integration consumes row stripes.
        with path.open("rb") as stream:
            signature = _signature(os.fstat(stream.fileno()))
            try:
                version = np.lib.format.read_magic(stream)
                shape, fortran, dtype = _header(stream, version)
            except (ValueError, EOFError, TypeError) as error:
                raise NpyInputError(f"invalid NPY image header: {error}") from error
            if len(shape) != 2 or min(shape) < 1 or dtype != np.dtype(np.float32):
                raise NpyInputError("images must be nonempty two-dimensional normalized Float32 planes")
            offset = stream.tell()
            if offset + int(shape[0]) * int(shape[1]) * 4 > signature[2]:
                raise NpyInputError("truncated NPY pixel data")
            if _signature(os.fstat(stream.fileno())) != signature:
                raise NpyInputError("NPY image changed while reading its header")
        return cls(path, tuple(shape), fortran, offset, signature)

    def _check(self, stream: BinaryIO) -> None:
        if _signature(os.fstat(stream.fileno())) != self.signature:
            raise NpyInputError("NPY image changed after input validation: " + str(self.path))

    @contextmanager
    def mapped(self) -> Iterator[np.memmap]:
        """Borrow one full plane until a synchronous statistics call returns.

        The yielded mapping and its views must not escape this context.
        """
        with self.path.open("rb", buffering=0) as stream:
            self._check(stream)
            plane = np.memmap(stream, dtype=np.float32, mode="r", offset=self.data_offset,
                              shape=self.shape, order="F" if self.fortran_order else "C")
            try:
                yield plane
                self._check(stream)
            finally:
                plane._mmap.close()

    def read_rows(self, first: int, last: int, target: np.ndarray) -> None:
        height, width = self.shape
        if not 0 <= first < last <= height:
            raise NpyInputError("NPY row stripe lies outside image geometry")
        if (target.shape != (last - first, width) or target.dtype != np.dtype(np.float32)
                or not target.flags.c_contiguous or not target.flags.writeable):
            raise NpyInputError("NPY stripe destination must be a writable contiguous Float32 plane")
        with self.path.open("rb", buffering=0) as stream:
            self._check(stream)
            if not self.fortran_order:
                stream.seek(self.data_offset + first * width * 4)
                _read_exact(stream, target)
            else:
                # A Fortran plane stores each column contiguously. Read just
                # the requested rows, with scratch bounded by stripe height.
                column = np.empty(last - first, dtype=np.float32)
                for x in range(width):
                    stream.seek(self.data_offset + (x * height + first) * 4)
                    _read_exact(stream, column)
                    target[:, x] = column
            self._check(stream)
