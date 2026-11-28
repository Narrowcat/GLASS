"""Reader boundaries match original whole-image decoding bit for bit."""
from astropy.io import fits
import numpy as np
import pytest

from glass.engine.wbpp_frame_store import FrameKey, FrameSpec
from glass.engine.wbpp_job_runtime import RAW_F32, RAW_U16, SA_F32
from glass.engine.wbpp_raw_reader import RawFitsReader
from glass.wbpp_independent import _read_image
from tests.test_wbpp_frame_store import make_store


@pytest.mark.parametrize('profile', [RAW_F32, RAW_U16, SA_F32])
def test_all_uint16_codes_and_unaligned_chunks_match_original_reader(tmp_path, profile):
    image = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    path = tmp_path / 'all-codes.fits'
    fits.PrimaryHDU(image).writeto(path)
    expected = _read_image(str(path), raw_uint16=profile == RAW_U16, star_alignment=profile == SA_F32)
    with RawFitsReader(profile) as reader:
        actual = bytearray()
        source = expected.view(np.uint8).reshape(-1)
        for offset in range(0, source.nbytes, 1237):
            count = min(1237, source.nbytes-offset)
            actual.extend(reader.read_bytes(path, offset, count))
        assert bytes(actual) == source.tobytes()


def test_raw_reader_uses_chunk_scratch_and_requires_no_complete_ram_cache(tmp_path):
    path = tmp_path / 'raw.fits'
    image = np.arange(29 * 47, dtype=np.uint16).reshape(29, 47)
    fits.PrimaryHDU(image).writeto(path)
    expected = _read_image(str(path))
    with make_store(tmp_path / 'cache', gpu_budget_bytes=expected.nbytes,
                    ram_budget_bytes=0, transient_budget_bytes=8192, chunk_bytes=509) as store:
        with RawFitsReader(store=store) as reader:
            handle = store.register_source(FrameKey('raw', 0, RAW_F32), path,
                                            FrameSpec(expected.shape, np.float32), reader=reader)
            with store.acquire_device(handle) as tensor:
                np.testing.assert_array_equal(tensor.bytes, expected.view(np.uint8).reshape(-1))
            assert store.stats()['ram_peak_bytes'] == 0
            assert store.stats()['transient_peak_bytes'] <= 8192
            assert store.stats()['bytes_disk_read'] == expected.nbytes


def test_float_raw_values_keep_nan_infinity_negative_zero_and_range(tmp_path):
    image = np.array([[np.nan, np.inf, -np.inf], [-0., -1., 1.5]], dtype=np.float32)
    path = tmp_path / 'float.fits'
    fits.PrimaryHDU(image).writeto(path)
    expected = _read_image(str(path))
    with RawFitsReader() as reader:
        actual = reader.read_bytes(path, 0, expected.nbytes)
    assert actual.tobytes() == expected.tobytes()


def test_raw_reader_rejects_signed_unsupported_and_out_of_range(tmp_path):
    path = tmp_path / 'signed.fits'
    fits.PrimaryHDU(np.arange(35, dtype=np.int16).reshape(5, 7)).writeto(path)
    with RawFitsReader() as reader:
        with pytest.raises(ValueError, match='signed integer'):
            reader.read_bytes(path, 0, 4)
        with pytest.raises(ValueError, match='exceeds'):
            reader.read_bytes(path, 0, 141)
    with RawFitsReader(RAW_U16) as reader:
        with pytest.raises(ValueError, match='UInt16'):
            reader.read_bytes(path, 0, 2)


def test_two_raw_prefetch_consumers_atomically_admit_decoder_and_chunk(tmp_path):
    image = np.arange(29*47, dtype=np.uint16).reshape(29, 47)
    paths = [tmp_path / f'raw-{i}.fits' for i in range(2)]
    for path in paths:
        fits.PrimaryHDU(image).writeto(path)
    with make_store(tmp_path / 'cache', gpu_budget_bytes=2*image.size*4,
                    ram_budget_bytes=0, transient_budget_bytes=8192, chunk_bytes=509,
                    prefetch_workers=2) as store:
        with RawFitsReader(store=store) as reader:
            handles = [store.register_source(FrameKey(str(i), 0, RAW_F32), path,
                                            FrameSpec(image.shape, np.float32), reader=reader)
                       for i, path in enumerate(paths)]
            for future in store.prefetch_device(handles):
                future.result(timeout=3)
            assert store.stats()['transient_peak_bytes'] <= 8192
            assert store.stats()['bytes_h2d'] == 2*image.size*4


def test_frame_store_reuses_single_open_stream_across_raw_fits_stripes(tmp_path, monkeypatch):
    import builtins
    path = tmp_path / 'striped.fits'
    image = np.arange(31 * 53, dtype=np.uint16).reshape(31, 53)
    fits.PrimaryHDU(image).writeto(path)
    expected = _read_image(str(path))
    real_open = builtins.open
    raw_opens = []

    def counting_open(file, *args, **kwargs):
        if str(file) == str(path.resolve()):
            raw_opens.append(1)
        return real_open(file, *args, **kwargs)

    with make_store(tmp_path / 'cache', gpu_budget_bytes=expected.nbytes,
                    ram_budget_bytes=0, transient_budget_bytes=4096, chunk_bytes=256) as store:
        with RawFitsReader(store=store) as reader:
            reader._layout(path)  # Prime header layout cache once before counting stripe reads.
            monkeypatch.setattr(builtins, 'open', counting_open)
            handle = store.register_source(FrameKey('striped', 0, RAW_F32), path,
                                            FrameSpec(expected.shape, np.float32), reader=reader)
            with store.acquire_device(handle) as tensor:
                np.testing.assert_array_equal(tensor.bytes, expected.view(np.uint8).reshape(-1))
    assert raw_opens == []
