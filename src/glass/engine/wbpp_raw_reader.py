"""Bounded FITS byte decoder preserving WBPP's distinct raw input profiles."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass
import os
from pathlib import Path
import threading

import numpy as np

from glass.engine.wbpp_job_runtime import RAW_F32, RAW_U16, SA_F32

# Elements decoded per inner block. Scratch is bounded by this constant, not by
# the stripe, so several prefetch workers can decode concurrently.
_BLOCK_ELEMENTS = 256 * 1024
# Raw big-endian codes plus their intp gather indices.
_BLOCK_SCRATCH_PER_ELEMENT = 2 + np.dtype(np.intp).itemsize
# A recommended stripe leaves room for this many concurrent transient users
# (prefetch decoders and writer chunks) inside the job's transient budget.
_TRANSIENT_SHARE = 4


@dataclass(frozen=True)
class _Layout:
    width: int
    height: int
    data_offset: int
    reverse_rows: bool = False


def fits_reverse_rows(header, default: bool, *, use_roworder: bool) -> bool:
    if use_roworder:
        order = str(header.get("ROWORDER", "")).strip().replace("_", "-").replace(" ", "-").upper()
        if order in ("TOP-DOWN", "UP-BOTTOM"):
            return False
        if order == "BOTTOM-UP":
            return True
    return default


def is_rgb_fits(header) -> bool:
    return (header.get("NAXIS") == 3 and header.get("NAXIS3") == 3
            and any(str(header.get(key, "")).strip().casefold() == "rgb" for key in ("COLORSPC", "CTYPE3")))


def _decode_table(reader_profile):
    """Map raw big-endian BZERO=32768 codes, read natively, to output samples.

    Every entry uses the original whole-plane expression for that code, so a
    gather from the table is bitwise identical to the previous decoder.
    """
    codes = np.arange(65536, dtype=np.uint16)
    if reader_profile == RAW_U16:
        values = codes.copy()
    elif reader_profile == SA_F32:
        values = np.ascontiguousarray(codes, dtype=np.float32)
        values *= np.float32(1) / np.float32(65535)
    else:
        values = np.ascontiguousarray(codes.astype(np.float64) / np.iinfo(np.uint16).max,
                                      dtype=np.float32)
    # Raw bytes are read into native uint16 storage. Reinterpret them as the
    # FITS big-endian value; the stored integer is code-32768 (top bit flipped).
    stored = codes.view(np.dtype('>u2')).astype(np.uint16) ^ np.uint16(0x8000)
    return np.ascontiguousarray(values[stored])


class RawFitsReader:
    """Decode only an upcoming stripe, never allocate a complete raw plane.

    File identity remains bound by the job's original checksum/snapshot and
    FrameStore's handle-stat checks. Cached HDU headers are not science results.
    Extra decoder arrays are explicitly admitted to the transient RAM budget.

    Unsigned 16-bit planes (BITPIX=16, BZERO=32768, BSCALE=1, no BLANK) are
    read directly from the file and decoded through a 65536-entry table built
    from the original expressions. The lock only guards header/table caches,
    so concurrent prefetch workers decode in parallel. Other layouts keep the
    original Astropy section decoder.
    """
    def __init__(self, reader_profile=RAW_F32, *, store=None, max_open_files=4,
                 reverse_rows=False, use_roworder=False):
        if reader_profile not in {RAW_F32, RAW_U16, SA_F32}:
            raise ValueError('unsupported raw FITS reader profile')
        if type(max_open_files) is not int or max_open_files <= 0:
            raise ValueError('max_open_files must be a positive integer')
        self.reader_profile, self.store = reader_profile, store
        self.max_open_files = max_open_files
        self.reverse_rows, self.use_roworder = reverse_rows, use_roworder
        self._open = OrderedDict()
        self._layouts = {}
        self._table = None
        self._lock = threading.RLock()
        self._closed = False

    @property
    def _itemsize(self):
        return 2 if self.reader_profile == RAW_U16 else 4

    def _hdu(self, path):
        from astropy.io import fits
        path = Path(path).resolve(strict=True)
        if self._closed:
            raise RuntimeError('raw reader is closed')
        hdus = self._open.pop(path, None)
        if hdus is None:
            # Astropy's section reader performs bounded file reads even with
            # memmap=False; strict memmap rejects scaled unsigned BZERO data.
            hdus = fits.open(path, memmap=False, uint=True, lazy_load_hdus=True)
            if hdus[0].header.get('NAXIS') != 2 and not (self.reader_profile == RAW_F32 and is_rgb_fits(hdus[0].header)):
                hdus.close()
                raise ValueError('independent processing requires one monochrome plane')
        self._open[path] = hdus
        while len(self._open) > self.max_open_files:
            _, old = self._open.popitem(last=False)
            old.close()
        return hdus[0]

    def _layout(self, path):
        """Return the direct-read layout for unsigned 16-bit data, else None."""
        raw_key = Path(path)
        with self._lock:
            if self._closed:
                raise RuntimeError('raw reader is closed')
            if raw_key in self._layouts:
                return self._layouts[raw_key]
        path = raw_key.resolve(strict=True)
        with self._lock:
            if self._closed:
                raise RuntimeError('raw reader is closed')
            if path in self._layouts:
                entry = self._layouts[path]
                self._layouts[raw_key] = entry
                return entry
            from astropy.io import fits
            with fits.open(path, memmap=False, lazy_load_hdus=True) as hdus:
                header = hdus[0].header
                if header.get('NAXIS') != 2 and not (self.reader_profile == RAW_F32 and is_rgb_fits(header)):
                    raise ValueError('independent processing requires one monochrome plane')
                layout = None
                if (header.get('NAXIS') == 2 and header.get('BITPIX') == 16 and header.get('BZERO', 0) == 32768
                        and header.get('BSCALE', 1) == 1 and 'BLANK' not in header):
                    width, height = int(header['NAXIS1']), int(header['NAXIS2'])
                    offset = int(hdus.fileinfo(0)['datLoc'])
                    if os.stat(path).st_size >= offset + 2 * width * height:
                        reverse = fits_reverse_rows(header, self.reverse_rows, use_roworder=self.use_roworder)
                        layout = _Layout(width, height, offset, reverse)
            entry = (path, layout)
            self._layouts[path] = entry
            self._layouts[raw_key] = entry
            if layout is not None and self._table is None:
                self._table = _decode_table(self.reader_profile)
            return entry

    def recommended_chunk_bytes(self, path, transient_budget_bytes):
        _, layout = self._layout(path)
        itemsize = self._itemsize
        if layout is not None:
            share = transient_budget_bytes // _TRANSIENT_SHARE
            # Payload P plus scratch for min(P/itemsize, block) elements.
            small = share * itemsize // (itemsize + _BLOCK_SCRATCH_PER_ELEMENT)
            if small // itemsize >= _BLOCK_ELEMENTS:
                small = share - _BLOCK_ELEMENTS * _BLOCK_SCRATCH_PER_ELEMENT
            maximum = small // itemsize * itemsize
            # Actual admission will reject a stripe that cannot fit; do not
            # allocate it merely to discover system RAM exhaustion.
            return maximum if maximum > 0 else 1
        with self._lock:
            width = int(self._hdu(path).header['NAXIS1'])
        overhead = 64 * width
        maximum = (transient_budget_bytes-overhead) // (1 + 24//itemsize)
        if maximum <= 0:
            return 1
        return maximum

    supports_open_stream = True

    def read_bytes(self, path, offset, nbytes, *, stream=None):
        return self._read_bytes(path, offset, nbytes, admitted=False, stream=stream)

    def read_bytes_admitted(self, path, offset, nbytes, *, stream=None):
        """FrameStore has atomically admitted payload PLUS decoder scratch."""
        return self._read_bytes(path, offset, nbytes, admitted=True, stream=stream)

    def _direct_scratch_bytes(self, offset, nbytes):
        itemsize = self._itemsize
        first, last = offset // itemsize, (offset + nbytes + itemsize - 1) // itemsize
        count = last - first
        aligned = offset % itemsize == 0 and nbytes % itemsize == 0
        return min(count, _BLOCK_ELEMENTS) * _BLOCK_SCRATCH_PER_ELEMENT + (0 if aligned else count * itemsize)

    def transport_workspace_bytes(self, path, offset, nbytes):
        _, layout = self._layout(path)
        if layout is not None:
            return self._direct_scratch_bytes(offset, nbytes)
        with self._lock:
            width = int(self._hdu(path).header['NAXIS1'])
        itemsize = self._itemsize
        first, last = offset // itemsize, (offset + nbytes + itemsize - 1) // itemsize
        count = ((last+width-1)//width-first//width)*width
        return 24*count + max(0, count*itemsize-nbytes)

    def _read_bytes(self, path, offset, nbytes, *, admitted, stream=None):
        if type(offset) is not int or offset < 0 or type(nbytes) is not int or nbytes <= 0:
            raise ValueError('raw byte range must be nonnegative offset/positive size')
        resolved, layout = self._layout(path)
        if layout is None:
            return self._read_bytes_astropy(path, offset, nbytes, admitted=admitted)
        itemsize = self._itemsize
        if offset + nbytes > layout.width * layout.height * itemsize:
            raise ValueError('raw byte range exceeds image geometry')
        extra = self._direct_scratch_bytes(offset, nbytes)
        admission = (self.store.transient_workspace(extra + nbytes)
                     if self.store is not None and not admitted else nullcontext())
        with admission:
            first, last = offset // itemsize, (offset + nbytes + itemsize - 1) // itemsize
            count = last - first
            aligned = offset % itemsize == 0 and nbytes % itemsize == 0
            dtype = np.uint16 if self.reader_profile == RAW_U16 else np.float32
            decoded = np.empty(count, dtype=dtype)
            block = min(count, _BLOCK_ELEMENTS)
            indices = np.empty(block, dtype=np.intp)
            table = self._table
            raw_codes = decoded if itemsize == 2 else decoded.view(np.uint16)[count:2 * count]
            opened = nullcontext(stream) if stream is not None else open(resolved, 'rb', buffering=0)
            with opened as active_stream:
                target = memoryview(raw_codes).cast('B')
                element = first
                while element < last:
                    if layout.reverse_rows:
                        row, column = divmod(element, layout.width)
                        source = (layout.height - 1 - row) * layout.width + column
                        stop = min(last, element + layout.width - column)
                    else:
                        source, stop = element, last
                    active_stream.seek(layout.data_offset + 2 * source)
                    begin, end = 2 * (element - first), 2 * (stop - first)
                    while begin < end:
                        amount = active_stream.readinto(target[begin:end])
                        if not amount:
                            raise ValueError('truncated FITS data')
                        begin += amount
                    element = stop
            for start in range(0, count, block):
                n = min(block, count - start)
                indices[:n] = raw_codes[start:start+n]
                # Indices are always within the 65536-entry table; 'clip'
                # avoids NumPy buffering the output for mode='raise'.
                np.take(table, indices[:n], out=decoded[start:start+n], mode='clip')
            raw = decoded.view(np.uint8)
            if aligned:
                return raw
            lower = offset - first * itemsize
            return raw[lower:lower+nbytes].copy()

    def _read_bytes_astropy(self, path, offset, nbytes, *, admitted):
        with self._lock:
            hdu = self._hdu(path)
            width, height = int(hdu.header['NAXIS1']), int(hdu.header['NAXIS2'])
            if hdu.header.get('NAXIS') == 3:
                return self._read_rgb_fits(hdu, offset, nbytes, width, height, admitted=admitted)
            itemsize = self._itemsize
            if offset + nbytes > width * height * itemsize:
                raise ValueError('raw byte range exceeds image geometry')
            first, last = offset // itemsize, (offset + nbytes + itemsize - 1) // itemsize
            y0, y1 = first // width, (last + width - 1) // width
            count = (y1-y0)*width
            # At worst unsigned→F64 conversion and division simultaneously own
            # two 8-byte temporaries plus decoded raw samples. The returned F32
            # bytes are charged by FrameStore; include row overread separately.
            extra = 24 * count + max(0, count * itemsize - nbytes)
            admission = (self.store.transient_workspace(extra + nbytes)
                         if self.store is not None and not admitted else nullcontext())
            with admission:
                if fits_reverse_rows(hdu.header, self.reverse_rows, use_roworder=self.use_roworder):
                    source = hdu.section[height - y1:height - y0, :][::-1]
                else:
                    source = hdu.section[y0:y1, :]
                if self.reader_profile in {RAW_U16, SA_F32}:
                    if source.dtype.kind != 'u' or source.dtype.itemsize != 2:
                        raise ValueError('integer StarAlignment requires original UInt16 FITS samples')
                    if self.reader_profile == RAW_U16:
                        value = np.ascontiguousarray(source, dtype=np.uint16)
                    else:
                        value = np.ascontiguousarray(source, dtype=np.float32)
                        value *= np.float32(1) / np.float32(65535)
                elif source.dtype.kind == 'u':
                    value = np.ascontiguousarray(source.astype(np.float64) / np.iinfo(source.dtype).max,
                                                 dtype=np.float32)
                elif source.dtype.kind == 'f':
                    value = np.ascontiguousarray(source, dtype=np.float32)
                else:
                    raise ValueError('signed integer FITS without unsigned BZERO is not supported')
                raw = value.reshape(-1).view(np.uint8)
                lower = offset - y0 * width * itemsize
                # Copy the exact range so the returned storage owns only the
                # payload already admitted by FrameStore, not overread rows.
                return raw[lower:lower+nbytes].copy()

    def _read_rgb_fits(self, hdu, offset, nbytes, width, height, *, admitted):
        pixels = width * height
        if offset + nbytes > pixels * 12:
            raise ValueError('raw byte range exceeds image geometry')
        first, last = offset // 4, (offset + nbytes + 3) // 4
        count = ((last + width - 1) // width - first // width) * width
        extra = 24 * count + max(0, count * 4 - nbytes)
        admission = self.store.transient_workspace(extra + nbytes) if self.store is not None and not admitted else nullcontext()
        reverse = fits_reverse_rows(hdu.header, self.reverse_rows, use_roworder=self.use_roworder)
        with admission:
            value = np.empty(last - first, np.float32)
            following = first
            while following < last:
                channel, pixel = divmod(following, pixels)
                samples = min(pixels - pixel, last - following)
                lo, hi = pixel // width, (pixel + samples + width - 1) // width
                section = (hdu.section[channel, height - hi:height - lo, :][::-1] if reverse
                           else hdu.section[channel, lo:hi, :])
                raw = section.reshape(-1)[pixel % width:pixel % width + samples]
                if raw.dtype.kind == 'u':
                    raw = raw.astype(np.float64) / np.iinfo(raw.dtype).max
                value[following - first:following - first + samples] = raw
                following += samples
            gap = offset - 4 * first
            return value.view(np.uint8)[gap:gap + nbytes].copy()

    def close(self):
        with self._lock:
            for hdus in self._open.values():
                hdus.close()
            self._open.clear()
            self._layouts.clear()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
