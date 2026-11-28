from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from glass.engine.wbpp_calibration import (
    DN16_MAX,
    UnsupportedCalibration,
    apply_output_pedestal,
    automatic_pedestal_dn,
    calibrate_flat,
    calibrate_light,
    flat_normalization_coefficients,
    flat_reciprocal_coefficients,
    flat_scale,
    normalize_master_flat,
    remove_input_pedestal,
    resolve_input_pedestal_dn,
)


def test_each_flat_is_calibrated_then_normalized_before_combination():
    bias = np.full((3, 3), 0.1, dtype=np.float32)
    a = np.full((3, 3), 0.2, dtype=np.float32)
    b = np.full((3, 3), 0.6, dtype=np.float32)
    a[0, 0] = 0.3
    b[0, 0] = 0.3
    raw_a, raw_b = a + bias, b + bias
    before = raw_a.copy()
    ca = calibrate_flat(raw_a, master_bias=bias)
    cb = calibrate_flat(raw_b, master_bias=bias)
    coeff = flat_normalization_coefficients([ca.pixels, cb.pixels])
    np.testing.assert_array_equal(raw_a, before)
    np.testing.assert_allclose(coeff.output_scale, [1, 1 / 3], rtol=2e-7)
    np.testing.assert_array_equal(coeff.output_scale, coeff.rejection_scale)
    corrected = np.mean(
        np.stack([ca.pixels, cb.pixels]) * coeff.output_scale[:, None, None], axis=0
    )
    np.testing.assert_allclose(corrected, np.full((3, 3), 0.2), atol=3e-8)
    legacy = (raw_a + raw_b) / 2 - bias
    legacy *= np.median(ca.pixels) / np.median(legacy)
    assert abs(float(legacy[0, 0]) - float(corrected[0, 0])) > 0.04
    assert coeff.audit["reference_location"] == np.median(ca.pixels.astype(np.float64))


def test_calibrated_flat_truncation_occurs_before_location_estimation():
    raw = np.array([[0, 0.1, 0.2], [0.3, 0.4, 0.5], [0.6, 0.7, 1]], dtype=np.float32)
    out = calibrate_flat(raw, master_bias=np.full_like(raw, 0.2))
    np.testing.assert_array_equal(out.pixels, np.clip(raw - np.float32(0.2), 0, 1))
    assert out.audit["clipped_low_count"] == 2
    coefficients = flat_normalization_coefficients([out.pixels])
    valid = out.pixels[(out.pixels > 1 / DN16_MAX) & (out.pixels < 1 - 1 / DN16_MAX)]
    assert coefficients.locations[0] == np.median(valid.astype(np.float64))


def test_reference_brightness_is_preserved_and_location_evidence_can_be_injected():
    frames = [np.full((3, 3), level, dtype=np.float32) for level in (0.2, 0.4, 0.6)]
    result = flat_normalization_coefficients(
        frames, reference_index=1, location_estimates=[0.2, 0.4, 0.6]
    )
    np.testing.assert_allclose(result.output_scale, [2, 1, 2 / 3])
    assert result.audit["location_estimator"] == "provided"
    assert result.output_scale is not result.rejection_scale


def test_flat_scale_is_tail_trimmed_mean_not_median_or_divisor_floor():
    flat = np.linspace(0.01, 0.8, 100, dtype=np.float32).reshape(10, 10) ** 2
    flat.flat[0] = 0
    flat.flat[1] = 1e-6
    scalar = flat_scale(flat, clipping_fraction=0.05)
    assert scalar == np.mean(np.sort(flat.ravel())[5:-5], dtype=np.float64)
    assert abs(scalar - float(np.median(flat))) > 0.02
    light = np.full_like(flat, 1e-6)
    result = calibrate_light(light, master_flat=flat)
    divisor = flat * np.float32(1 / scalar)
    divisor.ravel()[96:] = flat.ravel()[96:] * (np.float32(1) / np.float32(scalar))
    expected = np.clip(light / np.maximum(divisor, np.float32(1e-15)), 0, 1)
    np.testing.assert_array_equal(result.pixels, expected)
    assert result.pixels.flat[0] == 1
    assert result.pixels.flat[1] > 0.1
    assert result.audit["flat_divisor_guarded_pixels"] == 1


def test_native_trimmed_mean_retains_boundary_ties_with_nominal_denominator():
    flat = np.full((128, 128), 0.5, dtype=np.float32)
    n = flat.size
    assert flat_scale(flat) == n * 0.5 / (n - 2 * int(0.05 * n))
    # Do not silently replace the observed native tie rule by np.mean(sorted[t:-t]).
    assert flat_scale(flat) > 0.55


def test_raw_dark_includes_bias_and_precalibrated_dark_have_explicit_semantics():
    light = np.full((3, 3), 0.6, dtype=np.float32)
    bias = np.full_like(light, 0.1)
    raw_dark = np.full_like(light, 0.2)
    direct = calibrate_light(light, master_dark=raw_dark)
    calibrated_dark = calibrate_light(
        light, master_bias=bias, master_dark=raw_dark, calibrate_dark=True
    )
    np.testing.assert_array_equal(direct.pixels, calibrated_dark.pixels)
    assert direct.audit["dark_scale_factor"] == 1
    # Exposure-ratio scaling is deliberately absent for unoptimized native darks.
    with pytest.raises(UnsupportedCalibration, match="dark optimization"):
        calibrate_light(light, master_dark=raw_dark, optimize_darks=True)


def test_pedestal_uses_dn16_units_before_truncation_and_records_keyword():
    data = np.array([[-0.001, 0, 0.2], [0.99, 1, 1.1]], dtype=np.float32)
    out = apply_output_pedestal(data, literal_dn=100)
    expected = np.clip(data + np.float32(100 / DN16_MAX), 0, 1)
    np.testing.assert_array_equal(out.pixels, expected)
    assert out.audit["keywords"] == {"PEDESTAL": 100}
    assert out.audit["clipped_low_count"] == 0
    assert out.audit["clipped_high_count"] == 2
    assert out.pixels[0, 0] < out.pixels[0, 1]


def test_input_pedestal_keyword_sign_and_no_premature_clipping():
    assert resolve_input_pedestal_dn({"pedestal": "-100"}) == 100
    assert resolve_input_pedestal_dn({"X": -100}, mode="custom_keyword", keyword="X") == -100
    assert resolve_input_pedestal_dn({}) == 0
    assert resolve_input_pedestal_dn({}, mode="literal", literal_dn=12) == 12
    data = np.zeros((2, 2), dtype=np.float32)
    corrected = remove_input_pedestal(data, 100)
    np.testing.assert_array_equal(corrected, np.full_like(data, -np.float32(100 / DN16_MAX)))
    with pytest.raises(ValueError, match="numeric pedestal"):
        resolve_input_pedestal_dn({"PEDESTAL": "broken"})


def test_auto_pedestal_uses_tail_order_statistic_and_caps_huge_offsets():
    data = np.full((100, 100), 0.1, dtype=np.float32)
    data.flat[:20] = -np.arange(1, 21, dtype=np.float32) / 10000
    # 10th lowest sample is -0.0011, not the minimum -0.002.
    expected = int(np.rint(abs(float(data.flat[10])) * DN16_MAX))
    assert automatic_pedestal_dn(data, limit=0.001) == expected
    assert automatic_pedestal_dn(data, limit=0.01) == 0  # fewer than allowed negative samples
    assert automatic_pedestal_dn(np.full((100, 100), -0.1, dtype=np.float32), limit=0.001) == 1000
    assert automatic_pedestal_dn(np.full((2, 2), 0.1, dtype=np.float32)) == 0
    with pytest.raises(UnsupportedCalibration, match="rank is zero"):
        automatic_pedestal_dn(np.full((64, 64), -0.001, dtype=np.float32))


@pytest.mark.parametrize("bad", [np.array([1]), np.ones((2, 2, 3)), np.full((2, 2), np.nan)])
def test_invalid_images_are_not_silently_repaired(bad):
    with pytest.raises(ValueError):
        calibrate_flat(bad)


def test_invalid_geometry_scaling_and_pedestal_are_rejected():
    with pytest.raises(ValueError, match="shape"):
        calibrate_light(np.zeros((2, 2)), master_bias=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="scaling factor"):
        flat_scale(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        flat_scale(np.ones((3, 3)), clipping_fraction=0.5)
    with pytest.raises(ValueError):
        apply_output_pedestal(np.zeros((2, 2)), literal_dn=0.5)
    with pytest.raises(ValueError):
        flat_normalization_coefficients([np.zeros((2, 2))])


ORACLE_ROOT = Path("C:/wbpp195_benchmark_20261008/native_probes")


@pytest.mark.parametrize("version", ["native_v2", "native_v4"])
@pytest.mark.parametrize(
    "name,kwargs,expected_dn",
    [
        ("ic_literal0", {}, 0),
        ("ic_literal100", {"output_pedestal_dn": 100}, 100),
        ("ic_auto_0.0001", {"output_pedestal_mode": "auto", "auto_pedestal_limit": 0.0001}, 254),
        ("ic_auto_0.001", {"output_pedestal_mode": "auto", "auto_pedestal_limit": 0.001}, 209),
        ("ic_auto_0.01", {"output_pedestal_mode": "auto", "auto_pedestal_limit": 0.01}, 155),
    ],
)
def test_installed_native_pedestal_oracle_is_bitwise_equal(version, name, kwargs, expected_dn):
    from astropy.io import fits

    root = ORACLE_ROOT / version
    oracle = root / name / "negative_tail_c.npy"
    if not oracle.is_file():
        pytest.skip("locally captured PixInsight 1.9.5 build 1706 oracle is unavailable")
    result = calibrate_light(
        fits.getdata(root / "input/negative_tail.fits"),
        master_bias=np.load(root / "input/bias.npy").squeeze(),
        **kwargs,
    )
    assert result.audit["output_pedestal_dn"] == expected_dn
    np.testing.assert_array_equal(result.pixels, np.load(oracle).squeeze())


@pytest.mark.parametrize("version", ["native_v2", "native_v4"])
@pytest.mark.parametrize("fraction", [0.0, 0.05, 0.25])
def test_installed_native_flat_scaling_oracle(version, fraction):
    from astropy.io import fits

    root = ORACLE_ROOT / version
    oracle = root / f"ic_flat_{fraction}" / "constant_c.npy"
    if not oracle.is_file():
        pytest.skip("locally captured PixInsight 1.9.5 build 1706 oracle is unavailable")
    result = calibrate_light(
        fits.getdata(root / "input/constant.fits"),
        master_flat=np.load(root / "input/flat.npy").squeeze(),
        flat_scale_clipping_factor=fraction,
    )
    native = np.load(oracle).squeeze()
    np.testing.assert_array_equal(result.pixels.view(np.uint32), native.view(np.uint32))


@pytest.mark.parametrize("case", ["flat_constant", "flat_step"])
def test_native_flat_boundary_tie_oracle(case):
    from astropy.io import fits
    from glass.io.xisf_io import read_xisf_data

    root = ORACLE_ROOT / "calibration_edge_v2"
    oracle = root / case / "constant_c.npy"
    if not oracle.is_file():
        pytest.skip("native tie-boundary oracle unavailable")
    config = json.loads((root / "config.json").read_text())
    parameters = next(row["parameters"] for row in config["cases"] if row["name"] == case)
    result = calibrate_light(
        fits.getdata(parameters["targetFrames"][0][1]),
        master_flat=read_xisf_data(parameters["masterFlatPath"]),
    )
    np.testing.assert_array_equal(
        result.pixels.view(np.uint32), np.load(oracle).squeeze().view(np.uint32)
    )


@pytest.mark.parametrize("case", ["ic_positive_auto", "ic_dim_flat", "ic_dark_hot_False"])
def test_native_positive_auto_dim_flat_and_unoptimized_dark(case):
    from astropy.io import fits
    from glass.io.xisf_io import read_xisf_data

    root = ORACLE_ROOT / "native_v4"
    config_path = root / "config.json"
    if not config_path.is_file():
        pytest.skip("native calibration oracle unavailable")
    config = json.loads(config_path.read_text())
    parameters = next(row["parameters"] for row in config["cases"] if row["name"] == case)
    source = Path(parameters["targetFrames"][0][1])
    oracle = root / case / f"{source.stem}_c.npy"
    if not oracle.is_file():
        pytest.skip("native calibration oracle unavailable")
    kwargs = {}
    for kind in ("bias", "dark", "flat"):
        prefix = f"master{kind.title()}"
        if parameters.get(f"{prefix}Enabled"):
            path = Path(parameters[f"{prefix}Path"])
            exported = path.with_suffix(".npy")
            kwargs[f"master_{kind}"] = (
                np.load(exported).squeeze() if exported.is_file() else read_xisf_data(path)
            )
    if case == "ic_positive_auto":
        kwargs["output_pedestal_mode"] = "auto"
    result = calibrate_light(fits.getdata(source), **kwargs)
    native = np.load(oracle).squeeze()
    np.testing.assert_array_equal(result.pixels.view(np.uint32), native.view(np.uint32))
    assert result.audit["output_pedestal_dn"] == 0


@pytest.mark.parametrize(
    "scale,vector,tail",
    [
        (0.45500000000250612, 2.1978023052215576, 2.1978020668029785),
        (0.26050579343434482, 3.838685989379883, 3.838686227798462),
        (0.66664858846122466, 1.5000407695770264, 1.5000407695770264),
    ],
)
def test_native_reciprocal_estimate_fma_and_scalar_remainder(scale, vector, tail):
    actual_vector, actual_tail = flat_reciprocal_coefficients(scale)
    assert actual_vector.view(np.uint32) == np.float32(vector).view(np.uint32)
    assert actual_tail.view(np.uint32) == np.float32(tail).view(np.uint32)


def test_flat_trim_count_multiplies_in_float32_before_truncation():
    data = np.linspace(0.01, 0.9, 200, dtype=np.float32).reshape(10, 20) ** 2
    assert int(0.145 * data.size) == 28  # Python double is not the native IC count.
    assert (
        flat_scale(data, clipping_fraction=0.145)
        == np.sum(data.ravel()[29:171], dtype=np.float64) / 142
    )
    with pytest.raises(ValueError, match="0.25"):
        flat_scale(data, clipping_fraction=0.29)


def test_normalized_flat_only_uses_scalar_reciprocal_for_final_remainder():
    flat = np.full((1, 17), 0.455, dtype=np.float32)
    scale = flat_scale(flat)
    vector, tail = flat_reciprocal_coefficients(scale)
    expected = np.full_like(flat, np.float32(flat[0, 0] * vector))
    expected[0, -1] = np.float32(flat[0, -1] * tail)
    np.testing.assert_array_equal(
        normalize_master_flat(flat).view(np.uint32), expected.view(np.uint32)
    )


def test_automatic_pedestal_native_float32_limit_and_int32_overflow():
    # Native converts the limit to float32, then multiplies by N in float64.
    tail = -np.arange(1, 101, dtype=np.float32) / 10000
    data = np.full((100, 100), 0.1, dtype=np.float32)
    data.ravel()[:100] = tail
    # .01f * 10000 = 99.99999776..., so native selects rank 99, value -.0002.
    assert automatic_pedestal_dn(data, limit=0.01) == 13
    with pytest.raises(UnsupportedCalibration, match="rank is zero"):
        automatic_pedestal_dn(data, limit=0.0001)
    # SSE conversion overflow becomes INT_MIN before Max(1, ...), not 1000.
    assert automatic_pedestal_dn(np.full((128, 128), -40000, dtype=np.float32)) == 1
    assert automatic_pedestal_dn(np.full((128, 128), -30000, dtype=np.float32)) == 1000


def test_extreme_numeric_controls_raise_stable_validation_errors():
    with pytest.raises(ValueError, match="finite number"):
        apply_output_pedestal(np.ones((2, 2)), literal_dn=10**1000)
    with pytest.raises(UnsupportedCalibration, match="reciprocal domain"):
        flat_reciprocal_coefficients(2.0**63)


@pytest.mark.parametrize(
    "version,case",
    [
        ("flat_scalar_rounding_v1", "tail1"),
        ("flat_scalar_rounding_v2", "trim29_tail8"),
    ],
)
def test_native_flat_float32_trim_count_and_vector_tail_are_bitwise_equal(version, case):
    from astropy.io import fits

    root = ORACLE_ROOT / version
    config_path = root / "config.json"
    if not config_path.is_file():
        pytest.skip("native flat scalar-rounding oracle unavailable")
    config = json.loads(config_path.read_text())
    parameters = next(row["parameters"] for row in config["cases"] if row["name"] == case)
    target_path = Path(parameters["targetFrames"][0][1])
    master_path = Path(parameters["masterFlatPath"])
    oracle = root / case / f"{target_path.stem}_c.npy"
    if not oracle.is_file():
        pytest.skip("native flat scalar-rounding oracle unavailable")
    result = calibrate_light(
        fits.getdata(target_path),
        master_flat=np.load(master_path.with_suffix(".npy")).squeeze(),
        flat_scale_clipping_factor=parameters["flatScaleClippingFactor"],
    )
    native = np.load(oracle).squeeze().astype(np.float32, copy=False)
    np.testing.assert_array_equal(result.pixels.view(np.uint32), native.view(np.uint32))
