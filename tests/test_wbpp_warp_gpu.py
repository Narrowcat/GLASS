"""CUDA resampling invariants, dispatch contract and native corpus checks."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from glass.engine import wbpp_warp_gpu as gpu
from glass.engine.wbpp_gpu import CUDAUnavailableError
from glass.engine.wbpp_resampling import HomographyAlignment, resample_homography


def _cuda():
    if not gpu.backend_status()["available"]:
        pytest.skip("optional WBPP CUDA warp extension/device unavailable")


@pytest.mark.parametrize("shape", [(1, 1), (1, 2), (2, 1), (8, 9), (13, 15)])
def test_identity_and_small_reflected_support(shape):
    _cuda()
    source = np.random.default_rng(9).uniform(.1, .9, shape).astype(np.float32)
    result = gpu.warp(source, np.eye(3))
    np.testing.assert_array_equal(result.pixels.view(np.uint32), source.view(np.uint32))
    assert result.valid.dtype == np.bool_
    assert result.valid.all()
    assert result.audit["statistics"]["inside"] == source.size
    assert result.audit["statistics"]["outside"] == 0


def test_direction_invalid_mask_and_fill_not_clipped():
    _cuda()
    source = np.arange(64, dtype=np.float32).reshape(8, 8) / 64
    alignment = HomographyAlignment([[1, 0, 2], [0, 1, -1], [0, 0, 1]], 8, 8)
    result = gpu.warp(source, alignment, fill_value=-5)
    np.testing.assert_allclose(result.pixels[1:, :6], source[:-1, 2:], rtol=0, atol=2e-16)
    assert np.all(result.pixels[0] == -5)
    assert np.all(result.pixels[:, 6:] == -5)
    assert not result.valid[0].any()
    assert not result.valid[:, 6:].any()
    assert result.audit["statistics"]["outside"] == 22


def test_projective_singularity_is_invalid():
    _cuda()
    result = gpu.warp(np.ones((4, 4), dtype=np.float32),
                      [[1, 0, 1], [0, 1, 0], [1, 0, 0]], fill_value=-1)
    assert np.all(result.pixels[:, 0] == -1)
    assert not result.valid[:, 0].any()
    assert np.isfinite(result.pixels).all()


@pytest.mark.parametrize("dtype,lut", [(np.float32, True), (np.float64, False), (np.float64, True)])
def test_fractional_homography_agrees_with_independent_reference(dtype, lut):
    _cuda()
    source = np.random.default_rng(29).uniform(.02, .9, (21, 23)).astype(dtype)
    alignment = HomographyAlignment([[1.001, .01, .125], [-.015, .999, .41],
                                      [1e-5, 2e-5, 1]], 23, 21)
    result = gpu.warp(source, alignment, use_lut=lut)
    reference = resample_homography(source, alignment, use_lut=lut)
    # The scalar NumPy reference has a different compiler-contraction profile.
    np.testing.assert_allclose(result.pixels, reference, rtol=0,
                               atol=8e-8 if dtype == np.float32 else 1e-14)


def test_crop_preserves_absolute_reference_coordinates():
    _cuda()
    source = np.random.default_rng(17).uniform(.1, .7, (19, 21)).astype(np.float32)
    h = [[1, .002, .33], [.01, 1, .17], [0, 0, 1]]
    full = gpu.warp(source, h)
    crop = gpu.warp(source, h, output_origin=(3, 2), output_shape=(11, 13))
    np.testing.assert_array_equal(crop.pixels.view(np.uint32), full.pixels[2:13, 3:16].view(np.uint32))
    np.testing.assert_array_equal(crop.valid, full.valid[2:13, 3:16])


@pytest.mark.parametrize("shape", [(3, 3), (3, 4), (4, 5), (4, 6)])
def test_compiled_pcl_valid_pair_and_odd_last_oracle(shape):
    _cuda()
    # Independently compiled original installed PCL, MSVC /O2 /fp:fast /arch:AVX2.
    # A real-derived support makes the paired/singleton FMA choice observable.
    source = np.zeros((13, 15), dtype=np.float32)
    source[:6, :6] = [
        [.02561163157224655, 0, 0, 0, 0, 0],
        [.23993472754955292, .5241213440895081, 0, 1, 0, .00041895441245287657],
        [0, .44335103034973145, .71333909034729, 0, 0, .00039501424180343747],
        [.5821990966796875, .6477481722831726, .03422832489013672, 0, 0, .0007276087417267263],
        [0, 1, .023677796125411987, 0, 1, 2.517259054002352e-5],
        [0, .7870579957962036, 0, 1, 0, .000126134225865826],
    ]
    matrix = [[1, 0, .9999999999976446], [0, 1, .9999999999968519], [0, 0, 1]]
    expected = np.array([
        [1057369297, 731871357, 1065353216, 738986074, 970696476, 696584115],
        [1055063784, 1060543844, 747180696, 716203591, 969873898, 643772445],
        [1059443411, 1024209664, 725467948, 690614709, 977190143, 651005393],
        [1065353216, 1019344880, 705425243, 1065353216, 936585659, 610504882],
    ], dtype=np.uint32)[:shape[0], :shape[1]].copy()
    if shape[1] == 3:
        expected[2, 2] = 725467947
    result = gpu.warp(source, matrix, reference_shape=shape)
    np.testing.assert_array_equal(result.pixels.view(np.uint32), expected)
    crop = gpu.warp(source, matrix, reference_shape=shape, output_origin=(2, 2), output_shape=(1, 1))
    np.testing.assert_array_equal(crop.pixels.view(np.uint32), expected[2:3, 2:3])


def test_cuda_pipeline_does_not_call_cpu_image_functions(monkeypatch):
    _cuda()
    from glass.engine import wbpp_resampling

    def forbidden(*args, **kwargs):
        raise AssertionError("CPU numerical fallback was called")

    for name in ("interpolate_lanczos3", "lanczos3_weights", "resample_homography", "_real_lut"):
        monkeypatch.setattr(wbpp_resampling, name, forbidden)
    result = gpu.warp(np.full((10, 12), .2, dtype=np.float32), np.eye(3))
    assert result.audit["actual_backend"] == "cuda"
    assert result.audit["cpu_fallback"] is False
    assert result.audit["execution"]["pixel_statistics"] == "cuda"
    assert np.all(result.pixels == np.float32(.2))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_source_rejected_on_gpu_even_outside_support(value):
    _cuda()
    source = np.ones((12, 13), dtype=np.float32)
    source[-1, -1] = value
    with pytest.raises(ValueError, match="nonfinite"):
        gpu.warp(source, np.eye(3), output_shape=(1, 1))


def test_clamp_statistics_and_output_dtype():
    _cuda()
    source = np.full((10, 11), 1.5, dtype=np.float64)
    result = gpu.warp(source, np.eye(3), dtype=np.float32)
    np.testing.assert_array_equal(result.pixels, np.ones_like(source))
    assert result.audit["statistics"]["clipped_high"] == source.size
    assert result.pixels.dtype == np.float32
    raw = gpu.warp(source, np.eye(3), clip_output=False)
    np.testing.assert_allclose(raw.pixels, 1.5, rtol=0, atol=2e-15)


@pytest.mark.parametrize("kwargs", [
    {"output_shape": (0, 2)}, {"output_shape": (True, 2)},
    {"output_origin": (-1, 0)}, {"output_origin": (1, 1)},
    {"clamping_threshold": 2}, {"clamping_threshold": 10**1000},
    {"fill_value": np.inf}, {"fill_value": 1e100},
    {"clip_output": 1}, {"use_lut": "yes"}, {"dtype": np.int16},
])
def test_invalid_parameters_fail_before_cuda(kwargs, monkeypatch):
    def forbidden():
        raise AssertionError("invalid input reached CUDA")
    monkeypatch.setattr(gpu, "_backend", forbidden)
    with pytest.raises(ValueError):
        gpu.warp(np.zeros((4, 5), dtype=np.float32), np.eye(3), **kwargs)


@pytest.mark.parametrize("matrix", [np.zeros((3, 3)), np.eye(4), [[np.inf]*3]*3,
                                     np.eye(3).astype(complex) * (1+1j)])
def test_invalid_homography(matrix):
    with pytest.raises(ValueError, match="homography"):
        gpu.warp(np.zeros((4, 5), dtype=np.float32), matrix)


def test_old_extension_is_not_a_fallback(monkeypatch):
    monkeypatch.setattr(gpu, "_backend", lambda: object())
    with pytest.raises(CUDAUnavailableError, match="rebuilt"):
        gpu.warp(np.zeros((3, 4), dtype=np.float32), np.eye(3))


@pytest.mark.parametrize("mode", range(11))
def test_all_native_interpolation_enums_execute_cuda(mode):
    _cuda()
    if not gpu.backend_status()["interpolation_modes"]:
        pytest.skip("rebuild optional extension for interpolation modes")
    source = np.full((19, 23), .4, dtype=np.float32)
    result = gpu.warp(source, [[1, 0, .23], [0, 1, .42], [0, 0, 1]], pixel_interpolation=mode)
    assert result.audit["actual_backend"] == "cuda"
    assert result.audit["resolved_interpolation"] == (4 if mode == 10 else mode)
    np.testing.assert_array_equal(result.pixels, np.full_like(source, .4))


@pytest.mark.parametrize("scale,mode,radius", [(1, 4, 2), (2.5, 7, 3), (3.5, 7, 4), (5, 9, 6)])
def test_auto_selection_uses_native_filter_radius(scale, mode, radius):
    _cuda()
    if not gpu.backend_status()["interpolation_modes"]:
        pytest.skip("rebuild optional extension for interpolation modes")
    h = np.diag([scale, scale, 1.0])
    result = gpu.warp(np.ones((32, 32), dtype=np.float32), h, output_shape=(3, 3), pixel_interpolation=10)
    assert result.audit["resolved_interpolation"] == mode
    assert result.audit["statistics"]["filter_radius"] == radius
    direct = gpu.warp(np.ones((32, 32), dtype=np.float32), h, output_shape=(3, 3), pixel_interpolation=mode)
    np.testing.assert_array_equal(result.pixels.view(np.uint32), direct.pixels.view(np.uint32))


@pytest.mark.parametrize("mode", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
def test_explicit_coordinate_maps_match_homography_and_crop(mode):
    _cuda()
    if not gpu.backend_status()["coordinate_maps"]:
        pytest.skip("rebuild optional extension for coordinate maps")
    source = np.random.default_rng(51).uniform(.01, .9, (13, 15)).astype(np.float32)
    h = np.array([[1, 0, .125], [0, 1, .375], [0, 0, 1]])
    y, x = np.mgrid[:13, :15]
    xy = np.stack((x + .125, y + .375), axis=-1)
    direct = gpu.warp(source, h, pixel_interpolation=mode)
    mapped = gpu.warp_coordinates(source, xy, global_matrix=h, pixel_interpolation=mode)
    np.testing.assert_array_equal(mapped.pixels.view(np.uint32), direct.pixels.view(np.uint32))
    crop = gpu.warp_coordinates(source, xy[2:7], global_matrix=h, reference_shape=(13, 15),
                                output_origin=(3, 2), output_shape=(5, 7), pixel_interpolation=mode)
    np.testing.assert_array_equal(crop.pixels.view(np.uint32), direct.pixels[2:7, 3:10].view(np.uint32))


def test_coordinate_map_nonfinite_is_invalid_and_auto_requires_geometry():
    _cuda()
    if not gpu.backend_status()["coordinate_maps"]:
        pytest.skip("rebuild optional extension for coordinate maps")
    xy = np.zeros((3, 4, 2), dtype=np.float64)
    xy[1, 2, 0] = np.nan
    result = gpu.warp_coordinates(np.ones((4, 4), dtype=np.float32), xy, fill_value=-2)
    assert not result.valid[1, 2]
    assert result.pixels[1, 2] == -2
    with pytest.raises(ValueError, match="global_matrix"):
        gpu.warp_coordinates(np.ones((4, 4), dtype=np.float32), xy, pixel_interpolation=10)


@pytest.mark.parametrize("mode", [-1, 11, True, 4.0, "Lanczos3"])
def test_invalid_interpolation_rejected(mode):
    with pytest.raises(ValueError, match="pixel_interpolation"):
        gpu.warp(np.ones((4, 4), dtype=np.float32), np.eye(3), pixel_interpolation=mode)


@pytest.mark.parametrize("shape", [(1, 1), (5, 7), (17, 21), (79, 101)])
def test_coordinate_grid_preserves_affine_field_and_crop(shape):
    _cuda()
    if not gpu.backend_status()["coordinate_grid"]:
        pytest.skip("rebuild optional extension for distortion grids")
    height, width = shape
    y, x = np.mgrid[:1 + (height + 7)//8, :1 + (width + 7)//8]
    nodes = np.stack((8*x + 4*y + .25, 8*y - 2*x + .375), axis=-1)
    actual = gpu.interpolate_coordinate_grid(nodes, reference_shape=shape)
    yy, xx = np.mgrid[:height, :width]
    expected = np.stack((xx + .5*yy + .25, yy - .25*xx + .375), axis=-1)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=6e-14)
    if height > 2 and width > 3:
        crop = gpu.interpolate_coordinate_grid(nodes, reference_shape=shape,
                                               output_origin=(3, 2), output_shape=(height-2, width-3))
        np.testing.assert_array_equal(crop.view(np.uint64), actual[2:, 3:].view(np.uint64))


def test_coordinate_grid_validation_occurs_on_device():
    _cuda()
    if not gpu.backend_status()["coordinate_grid"]:
        pytest.skip("rebuild optional extension for distortion grids")
    nodes = np.zeros((3, 3, 2), dtype=np.float64)
    nodes[-1, -1, 1] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        gpu.interpolate_coordinate_grid(nodes, reference_shape=(16, 16))
    with pytest.raises(ValueError, match="node geometry"):
        gpu.interpolate_coordinate_grid(nodes, reference_shape=(17, 16))
    with pytest.raises(ValueError, match="delta"):
        gpu.interpolate_coordinate_grid(nodes, reference_shape=(16, 16), delta=0)


def test_coordinate_grid_original_compiled_pcl_golden():
    _cuda()
    if not gpu.backend_status()["coordinate_grid"]:
        pytest.skip("rebuild optional extension for distortion grids")
    # Original PointGridInterpolation header compiled with native MSVC flags;
    # includes both padded borders and separated channel evaluation.
    nodes = np.random.default_rng(82).uniform(-1500, 2000, (2, 2, 2))
    actual = gpu.interpolate_coordinate_grid(nodes, reference_shape=(5, 7))
    expected = np.array([
        [4656474561399641440, 4654275635727480613],
        [13856399388572108131, 4655722871615469465],
        [4648910845772316701, 4654228151449470496],
        [4651663368695966823, 4654924334131391392],
        [13867447086185854149, 4651761113573358661],
    ], dtype=np.uint64)
    np.testing.assert_array_equal(actual.view(np.uint64)[[0, 0, 2, 4, 4], [0, 6, 3, 0, 6]], expected)


def test_fractional_grid_points_and_integer_path_agree():
    _cuda()
    if not gpu.backend_status()["coordinate_grid_points"]:
        pytest.skip("rebuild optional extension for fractional grid points")
    nodes = np.random.default_rng(910).uniform(-20, 70, (4, 5, 2))
    y, x = np.mgrid[:24, :32]
    queries = np.stack((x.ravel(), y.ravel()), axis=-1).astype(np.float64)
    full = gpu.interpolate_coordinate_grid(nodes, reference_shape=(24, 32))
    points = gpu.interpolate_grid_points(nodes, queries)
    np.testing.assert_array_equal(points.view(np.uint64), full.reshape(-1, 2).view(np.uint64))
    y, x = np.mgrid[:4, :5]
    affine = np.stack((8*x + 4*y + .25, 8*y - 2*x + .375), axis=-1)
    queries = np.array([[-.5, -.5], [31.5, 23.5], [1.25, 3.75]], dtype=np.float64)
    expected = np.stack((queries[:, 0] + .5*queries[:, 1] + .25,
                         queries[:, 1] - .25*queries[:, 0] + .375), axis=-1)
    np.testing.assert_allclose(gpu.interpolate_grid_points(affine, queries), expected, rtol=0, atol=2e-14)
    assert gpu.interpolate_grid_points(affine, np.empty((0, 2), dtype=np.float64)).shape == (0, 2)


def test_fractional_grid_points_native_double_bspline_golden():
    _cuda()
    if not gpu.backend_status()["coordinate_grid_points"]:
        pytest.skip("rebuild optional extension for fractional grid points")
    # Direct installed DoubleBicubicBSpline operator, independent of both this
    # implementation and the separately compiled original-header oracle.
    nodes = np.random.default_rng(912).uniform(-1500, 2000, (7, 7, 2))
    points = np.array([[10.3, 13.875], [21.5, 31.75], [37.125, 17.25]], dtype=np.float64)
    expected = np.array([
        [4642655445787449487, 4649933798341600576],
        [4646318719109712061, 13870752961109671980],
        [13856846577665528716, 13871454277890632434],
    ], dtype=np.uint64)
    np.testing.assert_array_equal(gpu.interpolate_grid_points(nodes, points).view(np.uint64), expected)


@pytest.mark.parametrize("point", [[np.nan, 0], [0, np.inf], [-8.0001, 0], [32., 0]])
def test_grid_points_reject_nonfinite_and_outside_support_on_device(point):
    _cuda()
    if not gpu.backend_status()["coordinate_grid_points"]:
        pytest.skip("rebuild optional extension for fractional grid points")
    with pytest.raises(ValueError, match="nonfinite|support"):
        gpu.interpolate_grid_points(np.zeros((3, 4, 2), dtype=np.float64),
                                    np.array([point], dtype=np.float64))


def test_native_registered_corpus():
    base_string = os.environ.get("GLASS_WBPP_NATIVE_BENCHMARK")
    if not base_string:
        pytest.skip("set GLASS_WBPP_NATIVE_BENCHMARK for native registered corpus")
    _cuda()
    from glass.engine.wbpp_resampling import read_xdrz_alignment
    from glass.io.xisf_io import read_xisf_image_spec

    base = Path(base_string)
    rows = json.loads((base / "evidence/pcl_lanczos_probe/real_registered_fma_patch_comparison.json").read_text())
    folder = base / "wbpp/registered/Light_BIN-1_9600x6422_EXPOSURE-600.00s_FILTER-H_mono"
    for row in rows:
        path = folder / f"LIGHT_H_{row['frame']:04d}_c_r.xisf"
        alignment = read_xdrz_alignment(path.with_suffix(".xdrz"))
        spec = read_xisf_image_spec(alignment.source_image)
        source = np.memmap(alignment.source_image, mode="r", dtype=spec.dtype,
                           offset=spec.attachment_offset, shape=(spec.height, spec.width))
        spec = read_xisf_image_spec(path)
        native = np.memmap(path, mode="r", dtype=spec.dtype,
                           offset=spec.attachment_offset, shape=(spec.height, spec.width))
        x, y = row["origin"]
        result = gpu.warp(source, alignment, output_origin=(x, y), output_shape=(64, 64))
        np.testing.assert_array_equal(result.pixels.view(np.uint32),
                                      native[y:y+64, x:x+64].view(np.uint32))
