"""UInt16 source boundary: integer interpolation precedes Float32 conversion."""

from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_warp_gpu as gpu
from glass.engine.wbpp_gpu import CUDAUnavailableError


def _cuda():
    if not gpu.backend_status().get("uint16_source", False):
        pytest.skip("optional WBPP CUDA UInt16 warp extension/device unavailable")


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16, np.uint8, np.uint32])
def test_cpu_rejects_non_original_uint16_before_backend(dtype, monkeypatch):
    def forbidden():
        raise AssertionError("invalid source reached CUDA")
    monkeypatch.setattr(gpu, "_backend", forbidden)
    with pytest.raises(ValueError, match="original UInt16"):
        gpu.warp_uint16(np.ones((4, 5), dtype=dtype), np.eye(3))


def test_cpu_old_extension_cannot_silently_use_float_warp(monkeypatch):
    monkeypatch.setattr(gpu, "_backend", lambda: SimpleNamespace(cuda_homography_warp=True))
    with pytest.raises(CUDAUnavailableError, match="rebuilt for UInt16"):
        gpu.warp_uint16(np.ones((4, 5), dtype=np.uint16), np.eye(3))


@pytest.mark.parametrize("coordinate_map", [False, True])
def test_cpu_dispatch_preserves_codes_and_endian_without_float_conversion(monkeypatch, coordinate_map):
    source = np.array([[0, 1, 273, 32768, 65535]], dtype=">u2")
    calls = []

    def native_warp(*args):
        calls.append(args)
        assert args[0].dtype == np.dtype(np.uint16)
        np.testing.assert_array_equal(args[0], source)
        return {"pixels": np.zeros((1, 5), dtype=np.float32),
                "valid": np.ones((1, 5), dtype=np.uint8),
                "statistics": {"resolved_interpolation": 4}}

    monkeypatch.setattr(gpu, "_backend", lambda: SimpleNamespace(
        cuda_homography_warp=True, cuda_warp_uint16=True,
        warp_homography_uint16=native_warp, warp_uint16_arithmetic="test",
    ))
    if coordinate_map:
        xy = np.stack((np.arange(5), np.zeros(5)), axis=-1).astype(np.float64)[None]
        result = gpu.warp_coordinates_uint16(source, xy)
        np.testing.assert_array_equal(calls[0][-1], xy)
    else:
        result = gpu.warp_uint16(source, np.eye(3))
        assert calls[0][-1] is None
    assert len(calls) == 1
    assert calls[0][2:9] == (1, 5, 0, 0, 5, .3, 0.)
    assert result.audit["input_dtype"] == "uint16"
    assert result.audit["output_dtype"] == "float32"
    assert result.audit["lut_intervals"] == 65535
    assert result.audit["point_grouping"] is None
    assert result.audit["source_sample_quantization"] == "uint16_round_nearest_even_before_float32_conversion"


@pytest.mark.parametrize("shape", [(1, 1), (1, 2), (2, 1), (13, 15)])
@pytest.mark.parametrize("mode", [0, 4, 5, 6])
def test_integer_identity_preserves_codes_including_small_reflected_support(shape, mode):
    _cuda()
    source = np.random.default_rng(910).integers(0, 65536, shape, dtype=np.uint16)
    source.flat[0] = 65535
    expected = source.astype(np.float32) * (np.float32(1) / np.float32(65535))
    result = gpu.warp_uint16(source, np.eye(3), pixel_interpolation=mode)
    np.testing.assert_array_equal(result.pixels.view(np.uint32), expected.view(np.uint32))
    assert result.valid.all()


def test_all_uint16_codes_survive_nearest_conversion():
    _cuda()
    source = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    expected = source.astype(np.float32) * (np.float32(1) / np.float32(65535))
    result = gpu.warp_uint16(source, np.eye(3), pixel_interpolation=0)
    np.testing.assert_array_equal(result.pixels.view(np.uint32), expected.view(np.uint32))


def test_bilinear_rounds_half_dn_to_even_before_float_output():
    _cuda()
    source = np.array([[0, 1, 2, 3, 65535]], dtype=np.uint16)
    xy = np.array([[[.5, 0], [1.5, 0], [2.5, 0], [4, 0], [-1, 0]]], dtype=np.float64)
    result = gpu.warp_coordinates_uint16(source, xy, pixel_interpolation=1, fill_value=-2)
    expected = np.array([[0, 2, 2, 65535, 0]], dtype=np.float32) * (np.float32(1)/np.float32(65535))
    expected[0, -1] = -2
    np.testing.assert_array_equal(result.pixels.view(np.uint32), expected.view(np.uint32))
    assert result.valid.tolist() == [[True, True, True, True, False]]


@pytest.mark.parametrize("mode", range(11))
def test_all_interpolation_modes_preserve_constant_and_coordinate_crops(mode):
    _cuda()
    source = np.full((19, 23), 273, dtype=np.uint16)
    h = np.array([[1, 0, .125], [0, 1, .375], [0, 0, 1]])
    direct = gpu.warp_uint16(source, h, pixel_interpolation=mode)
    expected = np.float32(273) * (np.float32(1)/np.float32(65535))
    np.testing.assert_array_equal(direct.pixels, np.full(source.shape, expected, dtype=np.float32))
    y, x = np.mgrid[:19, :23]
    xy = np.stack((x+.125, y+.375), axis=-1)
    crop = gpu.warp_coordinates_uint16(source, xy[2:7], global_matrix=h,
                                      reference_shape=source.shape, output_origin=(3, 2),
                                      output_shape=(5, 7), pixel_interpolation=mode)
    np.testing.assert_array_equal(crop.pixels.view(np.uint32), direct.pixels[2:7, 3:10].view(np.uint32))


# Saved native StarAlignment Float32 output from original UInt16 FITS, PI 1.9.5
# build1706. These native integer codes all differ from rounding the previous
# Float32-source warp. Patches retain the complete six-by-six Lanczos support.
_NATIVE_POINTS = [
    ([[284,285,255,339,340,248], [258,316,230,274,235,364],
      [271,272,309,9563,268,338], [302,289,279,283,216,287],
      [249,266,307,278,258,269], [283,260,262,343,344,289]],
     [2.7991407931029357, 2.799509868777769], 2092),
    ([[314,290,314,285,301,276], [312,266,293,318,341,344],
      [328,276,250,282,322,238], [335,264,302,292,308,268],
      [306,255,345,270,256,317], [280,270,294,332,260,316]],
     [2.698561610053247, 2.4557212084164655], 274),
    ([[224,255,338,285,255,223], [261,286,204,299,266,280],
      [299,319,313,238,298,343], [285,326,278,293,235,324],
      [304,286,247,252,274,254], [233,284,280,287,281,310]],
     [2.9406743681643093, 2.7366928775583794], 284),
    ([[300,286,274,290,320,267], [278,238,269,278,255,274],
      [265,345,257,317,240,303], [304,268,345,65535,280,235],
      [289,338,327,333,203,306], [207,252,322,328,284,301]],
     [2.9355305010087704, 2.6763812586767344], 53430),
]


@pytest.mark.parametrize("patch,xy,code", _NATIVE_POINTS)
def test_native_uint16_lanczos_quantization_counterexamples(patch, xy, code):
    _cuda()
    result = gpu.warp_coordinates_uint16(np.array(patch, dtype=np.uint16),
                                        np.array([[xy]], dtype=np.float64))
    expected = np.array([[code]], dtype=np.float32) * (np.float32(1)/np.float32(65535))
    np.testing.assert_array_equal(result.pixels.view(np.uint32), expected.view(np.uint32))
