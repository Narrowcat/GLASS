"""FP32 stripe reader for XISF frames and installed calibration Masters."""
from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import uuid

import numpy as np

from glass.io.xisf_io import decode_xisf_attachment, read_xisf_image_spec


class XisfFrameReader:
    def __init__(self, output):
        self.output = Path(output)
        self.cache = None
        self.sources = {}
        self.files = []
        self.lock = threading.RLock()

    def recommended_chunk_bytes(self, path, budget):
        return max(4, (int(budget) - 64) // 8 // 4 * 4)

    def transport_workspace_bytes(self, path, offset, nbytes):
        return 7 * nbytes + 64

    def _source(self, path):
        path = Path(path)
        with self.lock:
            if path in self.sources:
                return self.sources[path]
            spec = read_xisf_image_spec(path, image_index=0, validate_extent=True)
            if (spec.dtype.kind not in ("u", "f") or spec.channels not in (1, 3)
                    or spec.channels == 3 and spec.image_attributes.get("colorSpace", "").casefold() != "rgb"):
                raise ValueError("The GLASS calibration path requires real grayscale or RGB XISF samples")
            if spec.compression or spec.inline_data is not None:
                if self.cache is None:
                    self.cache = Path(tempfile.mkdtemp(prefix=".glass-xisf-", dir=self.output))
                decoded = self.cache / (uuid.uuid4().hex + ".samples")
                self.files.append(decoded)
                with path.open("rb") as source, decoded.open("xb") as destination:
                    decode_xisf_attachment(source, destination, spec)
                entry = (decoded, 0, spec)
            else:
                entry = (path, spec.attachment_offset, spec)
            self.sources[path] = entry
            return entry

    def read_bytes_admitted(self, path, offset, nbytes):
        source, start, spec = self._source(path)
        pixels = spec.width * spec.height
        if offset < 0 or nbytes < 1 or offset + nbytes > pixels * spec.channels * 4:
            raise ValueError("XISF read is outside the processing plane")
        first, last = offset // 4, (offset + nbytes + 3) // 4
        stride = spec.dtype.itemsize
        with source.open("rb") as stream:
            if spec.channels > 1 and spec.image_attributes.get("pixelStorage", "Planar").casefold() == "normal":
                values = np.empty(last - first, spec.dtype)
                following = first
                while following < last:
                    channel, pixel = divmod(following, pixels)
                    size = min(last - following, pixels - pixel)
                    stream.seek(start + pixel * spec.channels * stride)
                    encoded = stream.read(size * spec.channels * stride)
                    samples = np.frombuffer(encoded, spec.dtype).reshape(size, spec.channels)
                    values[following - first:following - first + size] = samples[:, channel]
                    following += size
            else:
                stream.seek(start + first * stride)
                values = np.frombuffer(stream.read((last - first) * stride), spec.dtype)
        if values.size != last - first:
            raise ValueError("Truncated XISF processing plane")
        if spec.dtype.kind == "u":
            values = values.astype(np.float64) / np.iinfo(spec.dtype).max
        plane = np.asarray(values, dtype=np.float32)
        if not np.isfinite(plane).all():
            raise ValueError("Non-finite XISF sample in the processing plane")
        first_byte = offset - first * 4
        return plane.view(np.uint8)[first_byte:first_byte + nbytes].copy()

    read_bytes = read_bytes_admitted

    def close(self):
        if self.cache is not None:
            for item in self.files:
                item.unlink(missing_ok=True)
            self.cache.rmdir()
        self.sources.clear()
        self.files.clear()
        self.cache = None
