"""Numerical invariants and golden values from the installed PCL 2.11 oracle."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from glass.engine.wbpp_resampling import (
    HomographyAlignment,
    interpolate_lanczos3,
    lanczos3_weights,
    read_xdrz_alignment,
    resample_homography,
)


@pytest.mark.parametrize("use_lut", [False, True])
def test_filter_reproduces_zeroth_and_first_moments(use_lut):
    phase = np.r_[0, 1, np.random.default_rng(2).random(1000)]
    weights = lanczos3_weights(phase, use_lut=use_lut)
    np.testing.assert_allclose(weights.sum(axis=-1), 1, rtol=0, atol=5e-16)
    np.testing.assert_allclose(weights @ np.arange(-2, 4), phase, rtol=0, atol=6e-16)


@pytest.mark.parametrize("use_lut", [False, True])
def test_planar_ramp_is_preserved_interior(use_lut):
    y, x = np.mgrid[:15, :17]
    source = (x / 64 + y / 128 + .1).astype(np.float64)
    u, v = np.array([3.1234, 4.5, 8.77777]), np.array([3.6543, 7.4, 9.0123])
    result = interpolate_lanczos3(source, u, v, use_lut=use_lut, clamping_threshold=-1)
    np.testing.assert_allclose(result, u / 64 + v / 128 + .1, rtol=0, atol=5e-16)


# These numbers are emitted by compiling the installed, unmodified PCL header
# AND LanczosInterpolation.cpp, not by this module. See the parity document.
_NATIVE_GOLDEN = {
    (False, -1): [4.634158099078759e-17, .09381751647700143, .0005547246624160709,
                  .22419650628470572, .5907711714975703, 1.002781208134097,
                  .40071585213735283, .4451150315549039],
    (False, .3): [4.634158099078759e-17, .11349176933546884, .0005695656349128273,
                  .22419650628470572, .5907711714975703, 1.002781208134097,
                  .40071585213735283, .4451150315549039],
    (False, 0): [4.7109463226528655e-17, .128527437202271, .0006329596695876026,
                 .22434223737627976, .5907164259280575, 1.0027811651007408,
                 .40086780017856044, .44441009097580814],
    (True, -1): [4.634158099078759e-17, .0938175293692734, .0005547321506027605,
                 .22419651122695802, .5907711597972518, 1.0027811671748434,
                 .4007158587968669, .44511502822672205],
    (True, .3): [4.634158099078759e-17, .11349177359526262, .000569571858386472,
                 .22419651122695802, .5907711597972518, 1.0027811671748434,
                 .4007158587968669, .44511502822672205],
    (True, 0): [4.7109463226528655e-17, .12852744056028828, .0006329647236098904,
                .2243422422428145, .5907164142451313, 1.0027811241414364,
                .40086780685727763, .4444100876950467],
}


@pytest.mark.parametrize("settings,expected", _NATIVE_GOLDEN.items())
def test_original_pcl_lanczos_oracle(settings, expected):
    y, x = np.mgrid[:7, :9]
    source = ((x * 17 + y * 13) % 23 / 32).astype(np.float32)
    source[3, 4], source[3, 3] = 1, 0
    coordinates = np.array([[0, 0], [.17, .28], [8.999, 6.999], [8.8, 0], [0, 6.9],
                            [4.01113, 3.01031], [4.91, 3.23], [2.718281828, 4.14159265]])
    result = interpolate_lanczos3(source, *coordinates.T, use_lut=settings[0],
                                  clamping_threshold=settings[1])
    np.testing.assert_allclose(result, expected, rtol=0, atol=7e-16)


@pytest.mark.parametrize("shape", [(1, 1), (1, 2), (2, 1), (2, 2)])
def test_mirrored_support_is_clipped_on_small_images(shape):
    image = np.full(shape, .25, dtype=np.float32)
    result = interpolate_lanczos3(image, [0, shape[1] - .01], [0, shape[0] - .01])
    np.testing.assert_allclose(result, .25, rtol=0, atol=3e-16)


def test_lut_default_tracks_float32_not_float64():
    image = np.random.default_rng(1).random((8, 8))
    for dtype, lut in ((np.float32, True), (np.float64, False)):
        image = image.astype(dtype)
        actual = interpolate_lanczos3(image, 3.1234, 4.5678)
        expected = interpolate_lanczos3(image, 3.1234, 4.5678, use_lut=lut)
        assert actual == expected
    direct = interpolate_lanczos3(image, 3.1234, 4.5678, use_lut=False)
    tabulated = interpolate_lanczos3(image, 3.1234, 4.5678, use_lut=True)
    assert abs(direct - tabulated) > 1e-10


def test_zero_input_and_empty_coordinate_batches():
    source = np.zeros((4, 4), dtype=np.float32)
    assert interpolate_lanczos3(source, 2.4, 3.7) == 0
    assert interpolate_lanczos3(source, [], []).shape == (0,)


@pytest.mark.parametrize("x,y", [(-.01, 1), (4, 0), (0, 4), (0, -1), (np.nan, 0)])
def test_rejects_evaluation_outside_image(x, y):
    with pytest.raises(ValueError, match="coordinates"):
        interpolate_lanczos3(np.ones((4, 4), dtype=np.float32), x, y)


@pytest.mark.parametrize("phase", [-.1, 1.1, np.inf, np.nan])
def test_rejects_invalid_phases(phase):
    with pytest.raises(ValueError, match="phases"):
        lanczos3_weights(phase)


def test_rejects_nonfinite_support_and_integer_adu():
    image = np.ones((7, 7), dtype=np.float32)
    image[3, 3] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        interpolate_lanczos3(image, 3.1, 3.1)
    with pytest.raises(ValueError, match="Float32"):
        interpolate_lanczos3(np.ones((7, 7), dtype=np.uint16), 3, 3)


def test_transform_uses_fma_without_a_half_pixel_shift():
    epsilon = 2.0 ** -27
    matrix = [[1 + epsilon, 0, -1], [0, 1, 0], [0, 0, 1]]
    alignment = HomographyAlignment(matrix, 10, 10, (.5, .5))
    x, y = alignment.source_coordinates(1 - epsilon, 2)
    assert x == -(epsilon * epsilon)
    assert y == 2
    x_unfused, _ = alignment.source_coordinates(1 - epsilon, 2, fused=False)
    assert x_unfused == 0
    # The .5 is metadata for drizzle geometry; changing it cannot move pixels.
    other = HomographyAlignment(matrix, 10, 10, (0, 0))
    assert other.source_coordinates(1 - epsilon, 2) == (x, y)


def test_homography_direction_and_source_bounds():
    source = np.arange(64, dtype=np.float32).reshape(8, 8) / 64
    alignment = HomographyAlignment([[1, 0, 2], [0, 1, -1], [0, 0, 1]], 8, 8)
    output = resample_homography(source, alignment, fill_value=-5)
    np.testing.assert_allclose(output[1:, :6], source[:-1, 2:], atol=2e-16)
    assert np.all(output[0] == -5)
    assert np.all(output[:, 6:] == -5)


def test_homography_crop_chunking_and_output_clipping():
    source = np.full((8, 8), 1.5, dtype=np.float32)
    alignment = HomographyAlignment(np.eye(3), 8, 8)
    cropped = resample_homography(source, alignment, output_origin=(1, 2),
                                  output_shape=(4, 5), rows_per_chunk=1)
    np.testing.assert_array_equal(cropped, np.ones((4, 5), dtype=np.float32))
    raw = resample_homography(source, alignment, clip_output=False, dtype=np.float64)
    np.testing.assert_allclose(raw, 1.5, atol=1e-15)
    with pytest.raises(ValueError, match="crop exceeds"):
        resample_homography(source, alignment, output_origin=(1, 1))


def test_projective_singularities_are_filled():
    alignment = HomographyAlignment([[1, 0, 1], [0, 1, 0], [1, 0, 0]], 4, 4)
    output = resample_homography(np.ones((4, 4), dtype=np.float32), alignment, fill_value=-1)
    assert np.all(output[:, 0] == -1)
    assert np.isfinite(output).all()


def test_matrix_validation_and_immutability():
    matrix = np.eye(3)
    alignment = HomographyAlignment(matrix, 8, 8)
    matrix[0, 0] = 2
    assert alignment.matrix[0, 0] == 1
    with pytest.raises(ValueError):
        alignment.matrix[0, 0] = 2
    with pytest.raises(ValueError, match="invertible"):
        HomographyAlignment(np.zeros((3, 3)), 8, 8)


def test_xdrz_parser_keeps_origin_metadata_and_rejects_splines(tmp_path):
    path = tmp_path / "alignment.xdrz"
    xml = '''<xdrz xmlns="http://www.pixinsight.com/xdrz" version="1.1">
      <SourceImage>C:/source.xisf</SourceImage>
      <AlignmentTargetImage>C:/registered.xisf</AlignmentTargetImage>
      <ReferenceGeometry width="9" height="7" numberOfChannels="1"/>
      <AlignmentOrigin x="0.5" y="0.5"/>
      <AlignmentMatrix>1,0,2,0,1,-3,0,0,1</AlignmentMatrix>
    </xdrz>'''
    path.write_text(xml)
    alignment = read_xdrz_alignment(path)
    assert alignment.reference_width == 9 and alignment.reference_height == 7
    assert alignment.source_image == "C:/source.xisf"
    assert alignment.alignment_target_image == "C:/registered.xisf"
    assert alignment.alignment_origin == (.5, .5)
    assert alignment.source_coordinates(0, 0) == (2, -3)
    path.write_text(xml.replace("</xdrz>", "<AlignmentSpline/></xdrz>"))
    with pytest.raises(NotImplementedError, match="splines"):
        read_xdrz_alignment(path)


@pytest.mark.parametrize("frame", [2, 3, 50, 100, 200])
def test_optional_real_registered_patches(frame):
    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    if not root:
        pytest.skip("set GLASS_WBPP_PARITY_ROOT for installed real-image parity evidence")
    from glass.io.xisf_io import read_xisf_image_spec

    directory = Path(root) / "wbpp/registered/Light_BIN-1_9600x6422_EXPOSURE-600.00s_FILTER-H_mono"
    path = directory / f"LIGHT_H_{frame:04d}_c_r.xisf"
    alignment = read_xdrz_alignment(path.with_suffix(".xdrz"))

    def read_mmap(filename):
        spec = read_xisf_image_spec(filename)
        assert spec.compression is None and spec.channels == 1
        return np.memmap(filename, dtype=spec.dtype, mode="r", offset=spec.attachment_offset,
                         shape=spec.shape)

    source, native = read_mmap(alignment.source_image), read_mmap(path)
    for x, y in [(0, 0), (9536, 0), (0, 6358), (9536, 6358), (4800, 3200), (3200, 2100)]:
        result = resample_homography(source, alignment, output_origin=(x, y), output_shape=(64, 64))
        # One ordinary pixel differs by one Float32 ULP. Near-zero outputs of
        # the almost-identity reference transform differ below 4.4e-19 units.
        np.testing.assert_allclose(result, native[y:y + 64, x:x + 64], rtol=1.3e-7, atol=5e-19)
