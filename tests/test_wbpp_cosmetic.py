from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from glass.engine.wbpp_cosmetic import (
    CosmeticMap, UnsupportedCosmetic, apply_cosmetic_map, build_cosmetic_map, calibrate_light,
)
from glass.engine.wbpp_gpu import available_cuda


def _cuda():
    if not available_cuda():
        pytest.skip("optional WBPP CUDA module/device unavailable")


def _fixture():
    y, x = np.indices((29, 37))
    rng = np.random.default_rng(1706195)
    dark = np.asarray(.1+.001*x+.0001*y+rng.normal(0, .003, x.shape), np.float32)
    dark[12:15, 12:15] = .9
    dark[:2, :2] = .85
    dark[-1, -1] = .8
    dark[20, 25:29] = .001
    return dark


@pytest.mark.parametrize("low,high", [(False, True), (True, False), (True, True), (False, False)])
@pytest.mark.parametrize("sigmas", [(1, 1), (5, 10), (100, 100)])
def test_map_gpu_has_exact_reference_statistics(low, high, sigmas):
    _cuda()
    dark = _fixture()
    controls = dict(low=low, high=high, low_sigma=sigmas[0], high_sigma=sigmas[1])
    cpu = build_cosmetic_map(dark, backend="cpu_reference", **controls)
    gpu = build_cosmetic_map(dark, **controls)
    np.testing.assert_array_equal(gpu.mask, cpu.mask)
    for key in ("center", "mad_low", "mad_high", "sigma_low", "sigma_high",
                "threshold_low", "threshold_high"):
        assert gpu.audit[key] == cpu.audit[key]


@pytest.mark.parametrize("radius", [1, 2, 3, 10])
def test_apply_gpu_matches_ordered_clipped_neighborhood(radius):
    _cuda()
    rng = np.random.default_rng(1789)
    image = rng.normal(.2, .1, (19, 21)).astype(np.float32)
    mask = np.asarray(rng.random(image.shape) < .4, dtype=np.uint8)
    mask[0, 0] = mask[-1, -1] = 2
    model = CosmeticMap(mask, {})
    reference = apply_cosmetic_map(image, model, kernel_radius=radius, backend="cpu_reference")
    result = apply_cosmetic_map(image, model, kernel_radius=radius)
    np.testing.assert_array_equal(result.pixels.view(np.uint32), reference.pixels.view(np.uint32))
    assert result.audit["placement"].startswith("after_master_calibration_before")


def test_neighboring_corrections_observe_preceding_updates():
    model = CosmeticMap(np.asarray([[0, 0, 0], [0, 2, 2], [0, 0, 0]], np.uint8), {})
    image = np.asarray([[1, 2, 3], [4, 100, 200], [7, 8, 9]], np.float32)
    result = apply_cosmetic_map(image, model, backend="cpu_reference")
    assert result.pixels[1, 1] == 5.5
    assert result.pixels[1, 2] == 5.5
    # Simultaneous replacement would read the old center 100 and yield 8.
    assert np.median([2, 3, 100, 8, 9]) == 8


def test_zero_scales_and_high_precedence_are_not_silently_disabled():
    dark = np.full((9, 11), .1, np.float32)
    for backend in ("cpu_reference", "cuda"):
        if backend == "cuda":
            _cuda()
        result = build_cosmetic_map(dark, low=True, high=True, backend=backend)
        np.testing.assert_array_equal(result.mask, np.full(dark.shape, 2, np.uint8))


@pytest.mark.parametrize("options", [
    {"low_sigma": 0}, {"high_sigma": 101}, {"low_sigma": 1.5},
    {"high_sigma": True}, {"low": 1}, {"backend": "automatic"},
])
def test_invalid_controls_are_rejected_before_execution(options):
    with pytest.raises(UnsupportedCosmetic):
        build_cosmetic_map(_fixture(), **options)


@pytest.mark.parametrize("image", [np.zeros((3, 3)), np.full((8, 8), np.nan),
                                   np.zeros((8, 8), complex), np.zeros((2, 8, 8))])
def test_invalid_map_inputs(image):
    with pytest.raises(UnsupportedCosmetic):
        build_cosmetic_map(image, backend="cpu_reference")


def test_unimplemented_branches_do_not_fall_back():
    for options in ({"cfa": True}, {"overscan": True}, {"optimize_darks": True}, {}):
        with pytest.raises(UnsupportedCosmetic):
            calibrate_light(np.ones((9, 9), np.float32), **options)


@pytest.mark.parametrize("case_name", ["both_r1", "both_r2", "both_r3", "low_only",
                                      "high_only", "both_dense", "both_bias", "constant",
                                      "flat", "auto", "flat_auto", "disabled"])
def test_native_calibration_cosmetic_oracles(case_name):
    _cuda()
    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    folder = Path(root)/"native_probes/independent_cc_v4" if root else None
    if folder is None or not (folder/"native_report.json").exists():
        pytest.skip("external native cosmetic calibration fixtures unavailable")
    from glass.io.xisf_io import read_xisf_data

    config = json.loads((folder/"config.json").read_text(encoding="utf-8-sig"))
    case = next(c for c in config["cases"] if c["name"] == case_name)
    p = case["parameters"]
    report = json.loads((folder/"native_report.json").read_text(encoding="utf-8-sig"))
    assert next(c for c in report["cases"] if c["name"] == case_name)["ok"]
    raw = read_xisf_data(p["targetFrames"][0][1])
    dark = read_xisf_data(p["masterDarkPath"])
    bias = read_xisf_data(p["masterBiasPath"]) if p["masterBiasEnabled"] else None
    flat = read_xisf_data(p["masterFlatPath"]) if p["masterFlatEnabled"] else None
    result = calibrate_light(
        raw, master_dark=dark, master_bias=bias, master_flat=flat,
        calibrate_dark=p["calibrateDark"],
        cosmetic_low=p["cosmeticCorrectionLow"], cosmetic_high=p["cosmeticCorrectionHigh"],
        cosmetic_low_sigma=p["cosmeticLowSigma"], cosmetic_high_sigma=p["cosmeticHighSigma"],
        cosmetic_kernel_radius=p["cosmeticKernelRadius"],
        output_pedestal_mode="auto" if p["outputPedestalMode"]["enum"].endswith("Auto") else "literal",
        output_pedestal_dn=p["outputPedestal"], auto_pedestal_limit=p.get("autoPedestalLimit", .0001),
    )
    expected = np.load(folder/case_name/"raw_c.npy")
    np.testing.assert_array_equal(result.pixels.view(np.uint32), expected.view(np.uint32))
    if case_name != "disabled":
        prepared = dark-bias if p["calibrateDark"] else dark
        model = build_cosmetic_map(prepared, low=p["cosmeticCorrectionLow"],
                                  high=p["cosmeticCorrectionHigh"],
                                  low_sigma=p["cosmeticLowSigma"], high_sigma=p["cosmeticHighSigma"])
        # The GUI rescales nonconstant map codes to uint8 display intensities.
        display = model.mask
        if display.min() != display.max():
            display = np.rint((display.astype(float)-display.min()) *
                              (255/(int(display.max())-int(display.min())))).astype(np.uint8)
        np.testing.assert_array_equal(display, np.load(folder/case_name/"IC_CC_map.npy"))


@pytest.mark.parametrize("sigma", [1, 10])
def test_tiny_nonzero_dispersion_is_not_treated_as_zero(sigma):
    _cuda()
    rng = np.random.default_rng(333)
    dark = np.asarray(2e-20+rng.normal(0, 1e-22, (43, 47)), np.float32)
    dark[20:22, 20:22] = 1e-18
    gpu = build_cosmetic_map(dark, low=True, low_sigma=sigma, high_sigma=sigma)
    cpu = build_cosmetic_map(dark, low=True, low_sigma=sigma, high_sigma=sigma,
                             backend="cpu_reference")
    assert 0 < gpu.audit["mad_low"] < np.finfo(float).eps
    assert gpu.audit["sigma_low"] > 0
    np.testing.assert_array_equal(gpu.mask, cpu.mask)
    assert (gpu.audit["low_count"], gpu.audit["high_count"]) == ((343, 313) if sigma == 1 else (0, 4))
    root = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    if root:
        path = Path(root)/f"native_probes/independent_cc_tiny_v1/tiny_{sigma}/IC_CC_map.npy"
        if path.exists():
            display = np.rint(gpu.mask.astype(float)*127.5).astype(np.uint8)
            np.testing.assert_array_equal(display, np.load(path))
