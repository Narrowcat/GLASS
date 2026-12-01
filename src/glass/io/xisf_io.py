from __future__ import annotations

from base64 import b64decode
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import re
import struct
from tempfile import TemporaryFile
import xml.etree.ElementTree as ET
import zlib
from typing import Any

import numpy as np

from glass.gpu.tile_scheduler import iter_tiles
from glass.io.fits_io import FitsTileWriter

__all__ = [
    "XisfImageReader",
    "XisfImageSpec",
    "cache_xisf_to_fits",
    "read_xisf_data",
    "read_xisf_header_prefix",
    "read_xisf_image_spec",
]


_MAGIC = b"XISF0100"
_LOCATION_RE = re.compile(r"attachment:(\d+):(\d+)")


@dataclass(frozen=True, slots=True)
class XisfImageSpec:
    width: int
    height: int
    channels: int
    sample_format: str
    dtype: np.dtype
    attachment_offset: int
    byte_count: int
    compression: str | None
    image_attributes: dict[str, str]
    fits_keywords: dict[str, str]
    properties: dict[str, str]
    xml_header_bytes: int | None = None
    inline_data: bytes | None = field(default=None, repr=False)

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width


def read_xisf_header_prefix(path: str | Path, max_bytes: int = 8 * 1024 * 1024) -> str:
    """Read only the XML header/prefix from an XISF file.

    Real XISF files begin with an 8-byte magic string and an unsigned 64-bit XML
    header length. Older tests in this repository used a plain XML prefix with
    the magic string embedded in the text; that form is still accepted for
    backwards-compatible fixtures.
    """

    p = Path(path)
    with p.open("rb") as f:
        prefix = f.read(16)
        if prefix.startswith(_MAGIC) and len(prefix) >= 16:
            header_length = struct.unpack("<Q", prefix[8:16])[0]
            file_size = p.stat().st_size
            if 0 < header_length <= file_size - 16:
                return f.read(header_length).decode("utf-8", errors="ignore")
        f.seek(0)
        return f.read(max_bytes).decode("utf-8", errors="ignore")


def _clean_xml_text(text: str) -> str:
    cleaned = text.replace("\x00", "")
    if cleaned.startswith(_MAGIC.decode("ascii")):
        cleaned = cleaned[len(_MAGIC) :]
    start = cleaned.find("<?xml")
    if start < 0:
        start = cleaned.find("<xisf")
    if start > 0:
        cleaned = cleaned[start:]
    end = cleaned.rfind("</xisf>")
    if end >= 0:
        cleaned = cleaned[: end + len("</xisf>")]
    return cleaned.strip()


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _strip_fits_string(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        return text[1:-1]
    return text


def _xml_header_length(path: Path) -> int | None:
    with path.open("rb") as f:
        prefix = f.read(16)
    if prefix.startswith(_MAGIC) and len(prefix) >= 16:
        length = int(struct.unpack("<Q", prefix[8:16])[0])
        if 0 < length <= path.stat().st_size - 16:
            return length
    return None


def _parse_xisf_xml(path: str | Path) -> tuple[ET.Element, int | None]:
    p = Path(path)
    text = _clean_xml_text(read_xisf_header_prefix(p))
    if not text:
        raise ValueError(f"empty XISF XML header: {p}")
    return ET.fromstring(text), _xml_header_length(p)


def _first_image_element(root: ET.Element) -> ET.Element:
    for element in root.iter():
        if _local_name(str(element.tag)) == "Image":
            return element
    raise ValueError("XISF header has no Image element")


def _collect_fits_keywords(root: ET.Element) -> dict[str, str]:
    values: dict[str, str] = {}
    for element in root.iter():
        if _local_name(str(element.tag)) != "FITSKeyword":
            continue
        name = element.attrib.get("name")
        if not name:
            continue
        value = _strip_fits_string(element.attrib.get("value"))
        if value is not None and name.upper() not in values:
            values[name.upper()] = value.strip()
    return values


def _collect_properties(root: ET.Element) -> dict[str, str]:
    values: dict[str, str] = {}
    for element in root.iter():
        if _local_name(str(element.tag)) != "Property":
            continue
        prop_id = element.attrib.get("id")
        if not prop_id:
            continue
        value = element.attrib.get("value")
        if value is None:
            value = element.text
        if value is not None:
            values[prop_id] = _strip_fits_string(value) or ""
    return values


def _dtype_for_sample_format(sample_format: str) -> np.dtype:
    mapping = {
        "Float32": np.dtype("<f4"),
        "Float64": np.dtype("<f8"),
        "UInt8": np.dtype("<u1"),
        "UInt16": np.dtype("<u2"),
        "UInt32": np.dtype("<u4"),
        "Int16": np.dtype("<i2"),
        "Int32": np.dtype("<i4"),
    }
    if sample_format not in mapping:
        raise ValueError(f"unsupported XISF sampleFormat: {sample_format}")
    return mapping[sample_format]


def read_xisf_image_spec(path: str | Path, *, image_index: int | None = None,
                         validate_extent: bool = False) -> XisfImageSpec:
    root, header_bytes = _parse_xisf_xml(path)
    image = _first_image_element(root)
    if image_index is not None and (type(image_index) is not int or image_index != 0):
        raise ValueError("Only explicit XISF image_index=0 is supported")
    geometry = str(image.attrib.get("geometry") or "")
    parts = geometry.split(":")
    if len(parts) < 3:
        raise ValueError(f"unsupported XISF geometry: {geometry!r}")
    width, height, channels = (int(parts[0]), int(parts[1]), int(parts[2]))
    if min(width, height, channels) < 1:
        raise ValueError("XISF image dimensions must be positive")
    sample_format = str(image.attrib.get("sampleFormat") or "")
    dtype = _dtype_for_sample_format(sample_format)
    location = str(image.attrib.get("location") or "")
    match = _LOCATION_RE.fullmatch(location)
    data = image
    inline_data = None
    if match is not None:
        offset, byte_count = (int(value) for value in match.groups())
        if (header_bytes is not None and offset < 16 + header_bytes
                or validate_extent and offset + byte_count > Path(path).stat().st_size):
            raise ValueError("XISF image attachment is outside the file's data section")
    elif location == "embedded" or location.startswith("inline:"):
        if location == "embedded":
            children = [child for child in image if _local_name(str(child.tag)) == "Data"]
            if len(children) != 1:
                raise ValueError("An embedded XISF image requires one Data element")
            data = children[0]
            encoding = data.get("encoding")
        else:
            encoding = location.partition(":")[2]
        payload = "".join((data.text or "").split())
        if encoding == "base64":
            inline_data = b64decode(payload, validate=True)
        elif encoding == "hex":
            inline_data = bytes.fromhex(payload)
        else:
            raise ValueError(f"Unsupported XISF inline encoding: {encoding!r}")
        offset, byte_count = 0, len(inline_data)
    else:
        raise ValueError(f"unsupported XISF location: {location!r}")
    byte_order = data.get("byteOrder", "little").casefold()
    if byte_order not in ("big", "little"):
        raise ValueError(f"Unsupported XISF byte order: {byte_order}")
    if byte_order == "big":
        dtype = dtype.newbyteorder(">")
    compression = data.get("compression")
    attributes = {**image.attrib, **data.attrib}
    expected = width * height * channels * dtype.itemsize
    if compression is None and byte_count != expected:
        raise ValueError(f"XISF image byte count mismatch: {byte_count} != {expected}")
    if byte_count < 1:
        raise ValueError("XISF image data block is empty")
    if compression is not None:
        _compression_blocks(compression, attributes.get("subblocks"), byte_count, expected, dtype.itemsize)
    return XisfImageSpec(
        width=width,
        height=height,
        channels=channels,
        sample_format=sample_format,
        dtype=dtype,
        attachment_offset=offset,
        byte_count=byte_count,
        compression=compression,
        image_attributes=attributes,
        fits_keywords=_collect_fits_keywords(image if image_index is not None else root),
        properties=_collect_properties(image if image_index is not None else root),
        xml_header_bytes=header_bytes,
        inline_data=inline_data,
    )


def _compression_blocks(compression, subblocks, encoded_bytes, expected, itemsize):
    fields = compression.split(":")
    codec = fields[0].lower()
    shuffled = codec.endswith("+sh")
    codec = codec.removesuffix("+sh")
    if codec not in ("zlib", "lz4", "lz4hc", "zstd") or len(fields) != (3 if shuffled else 2):
        raise ValueError(f"Unsupported XISF compression description: {compression}")
    if int(fields[1]) != expected or shuffled and int(fields[2]) != itemsize:
        raise ValueError("XISF compression does not match the image geometry and sample size")
    if subblocks:
        numbers = [int(value) for value in re.split(r"[,;:]", subblocks)]
        if len(numbers) % 2 or min(numbers, default=0) <= 0:
            raise ValueError("Invalid XISF compression subblocks")
        blocks = list(zip(numbers[::2], numbers[1::2], strict=True))
        if sum(pair[0] for pair in blocks) != encoded_bytes or sum(pair[1] for pair in blocks) != expected:
            raise ValueError("XISF subblocks do not cover the image attachment")
    else:
        blocks = [(encoded_bytes, expected)]
    return codec, shuffled, blocks


def _decode_lz4(payload, expected):
    """Decode the byte sequences and offsets described by the LZ4 block format."""
    result = bytearray()
    pos = 0

    def length(initial):
        nonlocal pos
        if initial == 15:
            while True:
                if pos >= len(payload):
                    raise ValueError("Truncated LZ4 length")
                part = payload[pos]
                pos += 1
                initial += part
                if part != 255:
                    break
        return initial

    while pos < len(payload):
        token = payload[pos]
        pos += 1
        literals = length(token >> 4)
        if pos + literals > len(payload) or len(result) + literals > expected:
            raise ValueError("Invalid LZ4 literal run")
        result.extend(payload[pos:pos + literals])
        pos += literals
        if pos == len(payload):
            break
        if pos + 2 > len(payload):
            raise ValueError("Truncated LZ4 match offset")
        distance = payload[pos] + 256 * payload[pos + 1]
        pos += 2
        count = length(token & 15) + 4
        if distance < 1 or distance > len(result) or len(result) + count > expected:
            raise ValueError("Invalid LZ4 match")
        start = len(result) - distance
        if count <= distance:
            result.extend(result[start:start + count])
        else:
            pattern = result[start:]
            repetitions, remainder = divmod(count, distance)
            result.extend(pattern * repetitions)
            result.extend(pattern[:remainder])
    if len(result) != expected:
        raise ValueError("LZ4 decoded byte count does not match the image geometry")
    return result


def decode_xisf_attachment(source, destination, spec):
    """Write decoded native samples into a seekable stream."""
    if spec.inline_data is not None:
        if spec.compression is None:
            destination.write(spec.inline_data)
            return
        source = BytesIO(spec.inline_data)
    expected = spec.width * spec.height * spec.channels * spec.dtype.itemsize
    codec, shuffled, blocks = _compression_blocks(
        spec.compression, spec.image_attributes.get("subblocks"), spec.byte_count, expected, spec.dtype.itemsize)
    source.seek(spec.attachment_offset)
    scratch = TemporaryFile() if shuffled else None
    try:
        writable = scratch if scratch is not None else destination
        for encoded, size in blocks:
            payload = source.read(encoded)
            if len(payload) != encoded:
                raise ValueError("Truncated compressed XISF attachment")
            if encoded == size:
                decoded = payload
            elif codec in ("lz4", "lz4hc"):
                decoded = _decode_lz4(payload, size)
            elif codec == "zlib":
                operation = zlib.decompressobj()
                decoded = operation.decompress(payload, size + 1)
                if not operation.eof or operation.unused_data:
                    raise ValueError("Incomplete or overlong zlib subblock")
            else:
                import zstandard
                decoded = zstandard.ZstdDecompressor().decompress(payload, max_output_size=size)
            if len(decoded) != size:
                raise ValueError("XISF subblock has the wrong decoded byte count")
            writable.write(decoded)
        if scratch is not None:
            scratch.flush()
            samples = expected // spec.dtype.itemsize
            shuffle = np.memmap(scratch, dtype=np.uint8, mode="r", shape=(spec.dtype.itemsize, samples))
            try:
                for start in range(0, samples, 262144):
                    column_slice = shuffle[:, start:start + 262144]
                    destination.write(np.ascontiguousarray(column_slice.T).tobytes())
            finally:
                shuffle._mmap.close()
    finally:
        if scratch is not None:
            scratch.close()


class XisfImageReader:
    """Tile reader for monochrome XISF images."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.spec: XisfImageSpec | None = None
        self.width = 0
        self.height = 0
        self.channels = 0
        self._file: Any | None = None
        self._offset = 0

    def __enter__(self) -> "XisfImageReader":
        self.spec = read_xisf_image_spec(self.path)
        if self.spec.channels != 1:
            raise ValueError(f"only monochrome XISF images are supported by the tile reader: {self.spec.channels}")
        self.width = self.spec.width
        self.height = self.spec.height
        self.channels = self.spec.channels
        self._offset = self.spec.attachment_offset
        if self.spec.compression or self.spec.inline_data is not None:
            self._file = TemporaryFile()
            try:
                with self.path.open("rb") as source:
                    decode_xisf_attachment(source, self._file, self.spec)
                self._offset = 0
            except BaseException:
                self._file.close()
                self._file = None
                raise
        else:
            self._file = self.path.open("rb")
        return self

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    def read_tile(self, y0: int, y1: int, x0: int, x1: int, dtype=np.float32) -> np.ndarray:
        if self.spec is None or self._file is None:
            raise RuntimeError("XisfImageReader is not open")
        if not (0 <= y0 < y1 <= self.height and 0 <= x0 < x1 <= self.width):
            raise ValueError("tile bounds exceed XISF image dimensions")
        itemsize = self.spec.dtype.itemsize
        row_bytes = self.width * itemsize
        tile_width = x1 - x0
        out = np.empty((y1 - y0, tile_width), dtype=self.spec.dtype)
        if x0 == 0 and x1 == self.width:
            # Complete adjacent rows form one contiguous attachment range. Read
            # directly into the writable output buffer, avoiding a seek/read and
            # a temporary bytes object for every row of full-width replay tiles.
            self._file.seek(self._offset + y0 * row_bytes)
            if self._file.readinto(memoryview(out).cast("B")) != out.nbytes:
                raise ValueError(f"short XISF tile read from {self.path}")
            return np.asarray(out, dtype=dtype)
        for row_index, y in enumerate(range(y0, y1)):
            offset = self._offset + y * row_bytes + x0 * itemsize
            self._file.seek(offset)
            payload = self._file.read(tile_width * itemsize)
            if len(payload) != tile_width * itemsize:
                raise ValueError(f"short XISF tile read from {self.path}")
            out[row_index, :] = np.frombuffer(payload, dtype=self.spec.dtype, count=tile_width)
        return np.asarray(out, dtype=dtype)

    def read_full_into(self, output: np.ndarray) -> np.ndarray:
        if output.shape != self.shape:
            raise ValueError("output shape does not match XISF image shape")
        if output.dtype != np.float32:
            raise ValueError("read_full_into currently requires a float32 output buffer")
        for tile in iter_tiles(width=self.width, height=self.height, tile_size=512):
            output[tile.y0 : tile.y1, tile.x0 : tile.x1] = self.read_tile(tile.y0, tile.y1, tile.x0, tile.x1)
        return output

    def read_full(self, dtype=np.float32) -> np.ndarray:
        return self.read_tile(0, self.height, 0, self.width, dtype=dtype)

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._file is not None:
            self._file.close()
        self._file = None
        self.spec = None


def read_xisf_data(path: str | Path, dtype=np.float32) -> np.ndarray:
    """Read an uncompressed attachment-backed monochrome XISF image."""

    with XisfImageReader(path) as reader:
        return reader.read_full(dtype=dtype)


def cache_xisf_to_fits(
    xisf_path: str | Path,
    fits_path: str | Path,
    tile_size: int = 512,
    header: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream a supported XISF image into a GLASS-owned FITS cache file."""

    source = Path(xisf_path)
    target = Path(fits_path)
    with XisfImageReader(source) as reader, FitsTileWriter(
        target,
        width=reader.width,
        height=reader.height,
        header={"IMAGETYP": "xisf_cache", **(header or {})},
    ) as writer:
        tile_count = 0
        for tile in iter_tiles(width=reader.width, height=reader.height, tile_size=tile_size):
            writer.write_tile(
                tile.y0,
                tile.y1,
                tile.x0,
                tile.x1,
                reader.read_tile(tile.y0, tile.y1, tile.x0, tile.x1),
            )
            tile_count += 1
    spec = read_xisf_image_spec(source)
    return {
        "source_path": str(source),
        "cache_path": str(target),
        "width": spec.width,
        "height": spec.height,
        "channels": spec.channels,
        "sample_format": spec.sample_format,
        "tile_size": int(tile_size),
        "tile_count": tile_count,
        "compression": spec.compression,
    }
