"""CPU-only orchestration tests; scientific CUDA parity is checked separately.

The fake backend intentionally has simple arithmetic. These tests verify
ownership, immutable reuse and which operations must still run per target;
they are not numerical evidence for ImageCalibration.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import FrozenInstanceError
import inspect
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_calibration_extensions as extension
from glass.engine.wbpp_calibration import CalibrationResult, UnsupportedCalibration
from glass.engine.wbpp_cosmetic import CosmeticMap


@pytest.fixture
def fake_science(monkeypatch):
    calls = Counter()

    def scan(image, parameters, *, channel_axis=None, input_pedestal_dn=0):
        calls["overscan"] += 1
        pedestal = extension._finite(input_pedestal_dn, "input_pedestal_dn")
        config = extension.validate_overscan_config(parameters, image.shape[-2:])
        image = np.asarray(image, np.float32).copy() - np.float32(pedestal / 65535)
        if not np.all(np.isfinite(image)):
            raise ValueError("nonfinite overscan samples")
        origin = [0, 0]
        if config["overscanEnabled"]:
            x0, y0, x1, y1 = [config[k] for k in (
                "overscanImageX0", "overscanImageY0", "overscanImageX1", "overscanImageY1")]
            image = image[..., y0:y1, x0:x1]
            origin = [x0, y0]
        return CalibrationResult(np.ascontiguousarray(image), {
            "crop_origin": origin, "configuration": config, "input_pedestal_dn": pedestal,
        })

    def prepared(image, bias, dark, flat, factors):
        calls["prepared"] += 1
        image = image.copy()
        if bias is not None:
            image -= bias
        if dark is not None:
            image -= factors[:, None, None] * dark
        if flat is not None:
            image /= flat
        return image

    def normalize(flat, clipping, pattern):
        calls["normalize"] += 1
        calls["last_clipping"] = clipping
        calls["last_pattern"] = pattern.tolist()
        scales = flat.mean(axis=(1, 2), dtype=np.float64)
        return {"pixels": (flat / scales[:, None, None]).astype(np.float32), "scales": scales}

    def optimize(image, dark, **kwargs):
        calls["optimize"] += 1
        calls["last_cfa_bin"] = kwargs["cfa_bin"]
        factors = (1 + image.mean(axis=(1, 2))).astype(np.float32)
        return SimpleNamespace(factors=factors, audit={"image_mean": image.mean().item()})

    def build_map(dark, **kwargs):
        calls["map_build"] += 1
        mask = np.zeros(dark.shape, np.uint8)
        mask[0, 0] = 2
        return CosmeticMap(mask, {"threshold": float(dark.mean()), "nested": {"values": [1, 2]}})

    def apply_map(image, defect_map, **kwargs):
        calls["map_apply"] += 1
        image = image.copy()
        image[defect_map.mask > 0] = image[-1, -1]
        return CalibrationResult(image, {})

    def finalize(image, automatic, literal, limit):
        calls["finalize"] += 1
        pedestal = int(abs(float(image.min())) * 100) if automatic else literal
        return {"pixels": (image + pedestal / 65535).astype(np.float32),
                "output_pedestal_dn": pedestal, "clipped_low_count": 0,
                "clipped_high_count": 0, "auto_tail_count": 0}

    native = SimpleNamespace(calibration_prepared=prepared, calibration_normalize_flat=normalize,
                             calibration_finalize=finalize)
    def forbidden_backend():
        pytest.fail("CPU orchestration tests must not load or probe a CUDA backend")

    monkeypatch.setattr("glass.engine.wbpp_gpu._backend", forbidden_backend)
    monkeypatch.setattr(extension, "_native", lambda: native)
    monkeypatch.setattr(extension, "overscan", scan)
    monkeypatch.setattr("glass.engine.wbpp_dark_optimization.optimize_dark", optimize)
    monkeypatch.setattr("glass.engine.wbpp_cosmetic.build_cosmetic_map", build_map)
    monkeypatch.setattr("glass.engine.wbpp_cosmetic.apply_cosmetic_map", apply_map)
    return calls


def _options(shape=(8, 9)):
    return {"master_bias": np.full(shape, .01, np.float32),
            "master_dark": np.full(shape, .03, np.float32),
            "master_flat": np.linspace(.4, .6, np.prod(shape), dtype=np.float32).reshape(shape),
            "calibrate_dark": True, "calibrate_flat": True, "optimize_darks": True,
            "cosmetic_high": True, "output_pedestal_mode": "auto"}


def test_fixed_master_work_runs_once_target_work_runs_for_every_frame(fake_science):
    context = extension.prepare_calibration_context((8, 9), **_options())
    assert fake_science["overscan"] == 3
    assert fake_science["prepared"] == 2  # dark-bias and flat calibration
    assert fake_science["optimize"] == 1  # flat only, before any target exists
    assert fake_science["normalize"] == fake_science["map_build"] == 1
    first = extension.calibrate_with_context(np.full((8, 9), .2, np.float32), context)
    second = extension.calibrate_with_context(np.full((8, 9), .4, np.float32), context)
    assert fake_science["overscan"] == 5
    assert fake_science["prepared"] == 4
    assert fake_science["optimize"] == 3
    assert fake_science["normalize"] == fake_science["map_build"] == 1
    assert fake_science["finalize"] == fake_science["map_apply"] == 2
    assert first.audit["flat_scaling_factors"] == second.audit["flat_scaling_factors"]
    assert first.audit["dark_factors"] != second.audit["dark_factors"]
    assert first.audit["output_pedestal_dn"] != second.audit["output_pedestal_dn"]
    assert "target" not in context.audit["dark_optimization"]


def test_context_owns_sealed_master_pixels_masks_and_options(fake_science):
    options = _options()
    overscan = {"overscanRegions": [[False, 0, 0, 0, 0, 0, 0, 0, 0]]}
    context = extension.prepare_calibration_context((8, 9), overscan_config=overscan, **options)
    expected = extension.calibrate_with_context(np.full((8, 9), .2, np.float32), context)
    for value in options.values():
        if isinstance(value, np.ndarray):
            value[:] = 100
    overscan["overscanRegions"][0][0] = True
    actual = extension.calibrate_with_context(np.full((8, 9), .2, np.float32), context)
    np.testing.assert_array_equal(actual.pixels, expected.pixels)
    assert actual.audit == expected.audit
    for array in (context._bias, context._dark, context._flat, context._maps[0].mask):
        with pytest.raises(ValueError):
            array.flat[0] = 0
        with pytest.raises(ValueError):
            array.setflags(write=True)
    with pytest.raises(TypeError):
        context._options["optimize_darks"] = False
    with pytest.raises(FrozenInstanceError):
        context.input_shape = (9, 8)
    with pytest.raises(TypeError, match="job-local"):
        pickle.dumps(context)


def test_audits_are_detached_json_safe_and_unchanged_by_reuse(fake_science):
    context = extension.prepare_calibration_context((8, 9), **_options())
    raw = np.full((8, 9), .2, np.float32)
    first = extension.calibrate_with_context(raw, context)
    baseline = json.dumps(first.audit, sort_keys=True)
    first.audit["master_preparation"]["bias"]["crop_origin"][0] = 123
    first.audit["cosmetic_maps"][0]["nested"]["values"].append(3)
    first.audit["dark_optimization"]["flat"]["image_mean"] = -1
    summary = context.audit
    summary["flat_scaling_factors"].clear()
    second = extension.calibrate_with_context(raw, context)
    assert json.dumps(second.audit, sort_keys=True) == baseline
    assert context.audit["flat_scaling_factors"]
    json.dumps(context.audit, allow_nan=False)


@pytest.mark.parametrize("shape,axis,pattern", [((8, 9), None, None), ((8, 9), None, "RGGB"),
                                              ((3, 8, 9), 0, None), ((8, 9, 3), -1, None)])
def test_one_shot_compatibility_with_reused_context(fake_science, shape, axis, pattern):
    options = _options(shape)
    options.update(channel_axis=axis, cfa_pattern=pattern)
    raw = np.linspace(.1, .7, np.prod(shape), dtype=np.float32).reshape(shape)
    context = extension.prepare_calibration_context(shape, **options)
    reused = extension.calibrate_with_context(raw, context)
    standalone = extension.calibrate_light(raw, **options)
    np.testing.assert_array_equal(reused.pixels.view(np.uint32), standalone.pixels.view(np.uint32))
    assert reused.audit == standalone.audit
    assert reused.pixels.shape == raw.shape
    assert fake_science["last_cfa_bin"] == (2 if pattern else 1)
    assert fake_science["last_pattern"] == ([0, 1, 1, 2] if pattern else [])


def test_per_target_input_pedestal_override_does_not_mutate_context(fake_science):
    context = extension.prepare_calibration_context((8, 9), input_pedestal_dn=2, **_options())
    raw = np.full((8, 9), .2, np.float32)
    default = extension.calibrate_with_context(raw, context)
    overridden = extension.calibrate_with_context(raw, context, input_pedestal_dn=20)
    repeated = extension.calibrate_with_context(raw, context)
    assert overridden.audit["master_preparation"]["target"]["input_pedestal_dn"] == 20
    assert default.audit == repeated.audit
    assert overridden.audit["dark_factors"] != default.audit["dark_factors"]
    with pytest.raises(UnsupportedCalibration):
        extension.calibrate_with_context(raw, context, input_pedestal_dn=True)


def test_context_type_shape_and_numeric_input_guards(fake_science):
    context = extension.prepare_calibration_context((8, 9), **_options())
    calls_before = dict(fake_science)
    for raw in (np.ones((9, 8)), np.ones((1, 8, 9)), np.ones((8, 9), complex),
                np.full((8, 9), "text")):
        with pytest.raises(UnsupportedCalibration):
            extension.calibrate_with_context(raw, context)
    with pytest.raises(UnsupportedCalibration, match="context must"):
        extension.calibrate_with_context(np.ones((8, 9)), {})
    assert dict(fake_science) == calls_before
    with pytest.raises(ValueError, match="nonfinite"):
        extension.calibrate_with_context(np.full((8, 9), np.nan), context)


@pytest.mark.parametrize("shape,axis", [((0, 9), None), ((8, True), None), ((8, 9.0), None),
                                      ((8,), None), ((3, 8, 9), None), ((2, 8, 9), 0),
                                      ((3, 8, 9), True), ((3, 8, 9), 3)])
def test_invalid_context_shape_rejects_before_science(fake_science, shape, axis):
    with pytest.raises(UnsupportedCalibration):
        extension.prepare_calibration_context(shape, channel_axis=axis)
    assert not fake_science


def test_context_cropped_geometry_and_unsafe_cosmetic_guards(fake_science):
    config = {"overscanEnabled": True, "overscanImageX0": 1, "overscanImageY0": 2,
              "overscanImageX1": 8, "overscanImageY1": 8}
    context = extension.prepare_calibration_context((8, 9), master_bias=np.full((8, 9), .01),
                                                   calibrate_bias=True, overscan_config=config)
    result = extension.calibrate_with_context(np.full((8, 9), .2), context)
    assert result.pixels.shape == (6, 7)
    assert result.audit["crop_origin"] == [1, 2]
    with pytest.raises(UnsupportedCalibration, match="cropped target"):
        extension.prepare_calibration_context((8, 9), master_bias=np.ones((8, 9)), overscan_config=config)
    with pytest.raises(UnsupportedCalibration, match="dark channel for each"):
        extension.prepare_calibration_context((3, 8, 9), channel_axis=0,
                                               master_dark=np.ones((8, 9)), cosmetic_high=True)


def test_independent_contexts_never_share_master_storage_or_results(fake_science):
    options = _options()
    a = extension.prepare_calibration_context((8, 9), **options)
    b = extension.prepare_calibration_context((8, 9), **options)
    assert fake_science["normalize"] == fake_science["map_build"] == 2
    for name in ("_bias", "_dark", "_flat"):
        assert not np.shares_memory(getattr(a, name), getattr(b, name))


def test_preparation_and_original_api_have_identical_options():
    original = inspect.signature(extension.calibrate_light)
    prepared = inspect.signature(extension.prepare_calibration_context)
    assert list(original.parameters.values())[1:] == list(prepared.parameters.values())[1:]
