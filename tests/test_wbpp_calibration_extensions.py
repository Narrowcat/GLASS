from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from glass.engine.wbpp_calibration import UnsupportedCalibration
from glass.engine.wbpp_calibration_extensions import (
    calibrate_light, overscan, validate_cfa_pattern, validate_overscan_config,
)
from glass.engine.wbpp_gpu import available_cuda


def _config():
    return {"overscanEnabled": True, "overscanImageX0": 2, "overscanImageY0": 1,
            "overscanImageX1": 10, "overscanImageY1": 9,
            "overscanRegions": [[True, 0, 0, 1, 10, 2, 0, 10, 10]]}


def test_overscan_pure_configuration_preserves_native_rows():
    config = _config()
    config["overscanRegions"].append([False, 0, 0, 0, 0, 0, 0, 0, 0])
    assert validate_overscan_config(config, (10, 10)) == config


@pytest.mark.parametrize("patch", [
    {"overscanEnabled": 1}, {"overscanImageX0": -1}, {"overscanImageX1": 2},
    {"overscanImageX1": 11}, {"overscanImageY0": True}, {"overscanImageY1": 9.0},
    {"overscanRegions": [[True, 0, 0, 2, 10, 2, 0, 11, 10]]},
    {"overscanRegions": [[True, 0, 0, 0, 10, 2, 0, 10, 10]]},
    {"overscanRegions": [[1, 0, 0, 1, 10, 2, 0, 10, 10]]},
    {"overscanRegions": [[True]]}, {"overscanRegions": [None]},
    {"overscanRegions": [[False, 0, 0, 0, 0, 0, 0, 0, 0]] * 5},
    {"misspelled_control": 1},
])
def test_invalid_overscan_controls_reject(patch):
    with pytest.raises(UnsupportedCalibration):
        validate_overscan_config({**_config(), **patch}, (10, 10))


def test_overscan_gpu_group_medians_and_crop():
    if not available_cuda():
        pytest.skip("optional CUDA module/device unavailable")
    image = np.full((10, 10), .75, np.float32)
    image[:, 0] = .1
    image[:, 1] = .3
    config = _config()
    config["overscanRegions"].append([True, 1, 0, 2, 10, 2, 0, 10, 10])
    output = overscan(image, config)
    assert output.pixels.shape == (8, 8)
    np.testing.assert_array_equal(output.pixels, np.full((8, 8), np.float32(.75)-np.float32(.2)))
    assert output.audit["crop_origin"] == [2, 1]
    assert output.audit["group_levels"] == [[float(np.float32(.2))]]
    assert output.audit["truncated"] is False


def test_overscan_gpu_keeps_negative_samples_for_calibration():
    if not available_cuda():
        pytest.skip("optional CUDA module/device unavailable")
    image = np.full((10, 10), .01, np.float32)
    image[:, 0] = .5
    output = overscan(image, _config())
    np.testing.assert_array_equal(output.pixels, np.full((8, 8), np.float32(.01)-np.float32(.5)))


@pytest.mark.parametrize("case", ["single", "group_two", "group_three", "crop", "overlap", "pedestal",
                                 "rgb", "empty_source", "crop_only", "constant_three"])
def test_native_overscan_complete_outputs(case):
    if not available_cuda():
        pytest.skip("optional CUDA module/device unavailable")
    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    folder = Path(root)/"expansion_v2/calibration/overscan_native_v1" if root else None
    if folder is None or not (folder/"native_report.json").exists():
        pytest.skip("external overscan native oracle unavailable")
    from astropy.io import fits

    config = json.loads((folder/"config.json").read_text(encoding="utf-8-sig"))
    report = json.loads((folder/"native_report.json").read_text(encoding="utf-8-sig"))
    assert next(c for c in report["cases"] if c["name"] == case)["ok"]
    case_config = next(c for c in config["cases"] if c["name"] == case)
    p = case_config["parameters"]
    image = fits.getdata(Path(p["targetFrames"][0][1]).with_suffix(".fits")).astype(np.float32)
    controls = {k: v for k, v in p.items() if k.startswith("overscan")}
    output = overscan(image, controls, channel_axis=0 if image.ndim == 3 else None,
                      input_pedestal_dn=p["pedestal"])
    oracle = np.load(next((folder/case).glob("*.npy")))
    np.testing.assert_array_equal(np.clip(output.pixels, 0, 1).view(np.uint32), oracle.view(np.uint32))


@pytest.mark.parametrize("pattern", ["RGGB", "BGGR", "GRBG", "GBRG", "RGGBGR"*6, None, ""])
def test_resolved_cfa_pattern_validation(pattern):
    assert validate_cfa_pattern(pattern) == (pattern or None)


@pytest.mark.parametrize("pattern", ["auto", "rrrr", "RGBG", "RRRR", "RGB", 1, [], {}])
def test_bad_cfa_pattern_rejects(pattern):
    with pytest.raises(UnsupportedCalibration):
        validate_cfa_pattern(pattern)


def _native_calibration_case(folder, case):
    from astropy.io import fits
    config = json.loads((folder/"config.json").read_text(encoding="utf-8-sig"))
    case_config = next(c for c in config["cases"] if c["name"] == case)
    p = case_config["parameters"]

    def load(path):
        return fits.getdata(Path(path).with_suffix(".fits")).astype(np.float32)

    raw = load(p["targetFrames"][0][1])
    options = dict(
        calibrate_bias=p.get("calibrateBias", False), calibrate_dark=p.get("calibrateDark", False),
        calibrate_flat=p.get("calibrateFlat", False), optimize_darks=p.get("optimizeDarks", False),
        input_pedestal_dn=p.get("pedestal", 0),
        output_pedestal_mode="auto" if p["outputPedestalMode"]["enum"] == "OutputPedestal_Auto" else "literal",
        output_pedestal_dn=p.get("outputPedestal", 0), auto_pedestal_limit=p.get("autoPedestalLimit", .0001),
        cfa_pattern=(case_config.get("glass_cfa_pattern") or p["cfaPattern"]["enum"])
                    if p.get("enableCFA", False) else None,
        separate_cfa_flat_scaling_factors=p.get("separateCFAFlatScalingFactors", True),
        overscan_config={k: v for k, v in p.items() if k.startswith("overscan")},
        cosmetic_low=p.get("cosmeticCorrectionLow", False), cosmetic_high=p.get("cosmeticCorrectionHigh", False),
        cosmetic_low_sigma=p.get("cosmeticLowSigma", 5), cosmetic_high_sigma=p.get("cosmeticHighSigma", 10),
        cosmetic_kernel_radius=p.get("cosmeticKernelRadius", 1), channel_axis=0 if raw.ndim == 3 else None,
        dark_optimization_low=p.get("darkOptimizationLow", 3),
        dark_optimization_threshold=p.get("darkOptimizationThreshold", 0),
        dark_optimization_window=p.get("darkOptimizationWindow", 1024),
    )
    for name in ("Bias", "Dark", "Flat"):
        options["master_"+name.lower()] = load(p["master"+name+"Path"]) if p.get("master"+name+"Enabled") else None
    result = calibrate_light(raw, **options)
    outputs = list((folder/case).glob("*_c.npy"))
    assert len(outputs) == 1
    oracle = np.load(outputs[0])
    np.testing.assert_array_equal(result.pixels.view(np.uint32), oracle.view(np.uint32))
    return result


@pytest.mark.parametrize("case", ["rggb", "bggr", "gbrg", "grbg", "shared", "cc", "bias_dark"])
def test_native_cfa_calibration(case):
    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    folder = Path(root)/"expansion_v2/calibration/cfa_native_v1" if root else None
    if not available_cuda() or folder is None or not (folder/"native_report.json").exists():
        pytest.skip("external CFA native oracle or CUDA unavailable")
    _native_calibration_case(folder, case)


@pytest.mark.parametrize("case", ["all_raw", "bias_prepared", "dark_prepared", "flat_prepared", "all_prepared",
                                 "cfa_odd_crop", "cfa_raw_flat", "rgb", "rgb_mono_masters"])
def test_native_calibration_combinations(case):
    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    folder = Path(root)/"expansion_v2/calibration/combinations_native_v1" if root else None
    if not available_cuda() or folder is None or not (folder/"native_report.json").exists():
        pytest.skip("external combined calibration oracle or CUDA unavailable")
    _native_calibration_case(folder, case)


def test_extended_calibration_retains_default_a3_arithmetic():
    if not available_cuda():
        pytest.skip("optional CUDA module/device unavailable")
    from glass.engine.wbpp_gpu import calibrate_light as original
    rng = np.random.default_rng(121)
    raw = rng.uniform(.12, .8, (64, 67)).astype(np.float32)
    options = dict(master_bias=rng.uniform(.005, .008, raw.shape).astype(np.float32),
                   master_dark=rng.uniform(.009, .011, raw.shape).astype(np.float32),
                   master_flat=rng.uniform(.4, .5, raw.shape).astype(np.float32),
                   calibrate_dark=True, input_pedestal_dn=20, bias_pedestal_dn=1,
                   dark_pedestal_dn=2, flat_pedestal_dn=3, output_pedestal_dn=100)
    np.testing.assert_array_equal(calibrate_light(raw, **options).pixels.view(np.uint32),
                                  original(raw, **options).pixels.view(np.uint32))


@pytest.mark.parametrize("case", ["xtrans_flat", "xtrans_cc", "rgb_cc"])
def test_native_calibration_channels(case):
    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    folder = Path(root)/"expansion_v2/calibration/channels_native_v1" if root else None
    if not available_cuda() or folder is None or not (folder/"native_report.json").exists():
        pytest.skip("external channel calibration oracle or CUDA unavailable")
    _native_calibration_case(folder, case)


def test_native_unsafe_mono_dark_rgb_cosmetic_is_stably_rejected():
    if not available_cuda():
        pytest.skip("optional CUDA module/device unavailable")
    with pytest.raises(UnsupportedCalibration, match="dark channel for each target"):
        calibrate_light(np.full((3, 8, 8), .4, np.float32),
                        master_dark=np.full((8, 8), .1, np.float32),
                        channel_axis=0, cosmetic_high=True)


@pytest.mark.parametrize("case", ["no_bias", "bias", "flat", "bias_flat", "bias_raw_flat", "bias_dark_uncalibrated"])
def test_native_optimized_calibration_combinations(case):
    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    folder = Path(root)/"expansion_v2/calibration/optimized_combinations_native_v1" if root else None
    if not available_cuda() or folder is None or not (folder/"native_report.json").exists():
        pytest.skip("external optimized calibration oracle or CUDA unavailable")
    _native_calibration_case(folder, case)


@pytest.mark.parametrize("case", ["rgb_flat", "rgb_optimized_flat", "rgb_mono_masters"])
def test_native_rgb_flat_calibration(case):
    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    folder = Path(root)/"expansion_v2/calibration/rgb_flat_native_v1" if root else None
    if not available_cuda() or folder is None or not (folder/"native_report.json").exists():
        pytest.skip("external RGB-flat calibration oracle or CUDA unavailable")
    _native_calibration_case(folder, case)


@pytest.mark.parametrize("edge", ["low", "high"])
def test_native_overscan_strict_range_boundaries(edge):
    if not available_cuda():
        pytest.skip("optional CUDA module/device unavailable")
    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    folder = Path(root)/"expansion_v2/calibration/overscan_boundaries_v1" if root else None
    if folder is None or not (folder/"native_report.json").exists():
        pytest.skip("external overscan boundary oracle unavailable")
    from astropy.io import fits

    config = json.loads((folder/"config.json").read_text(encoding="utf-8-sig"))
    p = next(c for c in config["cases"] if c["name"] == edge)["parameters"]
    image = fits.getdata(Path(p["targetFrames"][0][1]).with_suffix(".fits")).astype(np.float32)
    output = overscan(image, {k: v for k, v in p.items() if k.startswith("overscan")})
    oracle = np.load(next((folder/edge).glob("*.npy")))
    np.testing.assert_array_equal(np.clip(output.pixels, 0, 1).view(np.uint32), oracle.view(np.uint32))
