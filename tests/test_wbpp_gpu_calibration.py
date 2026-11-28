"""Actual CUDA calibration checks, including independent native IC oracles."""

from pathlib import Path
import json

import numpy as np
import pytest

from glass.engine import wbpp_calibration as reference
from glass.engine import wbpp_gpu


@pytest.fixture
def gpu():
    if not wbpp_gpu.available_cuda():
        pytest.skip("optional WBPP CUDA module/device unavailable")
    if not wbpp_gpu.backend_status().get("cuda_calibration"):
        pytest.skip("WBPP CUDA module was built without independent calibration")
    return wbpp_gpu


@pytest.mark.parametrize("flat_enabled", [False, True])
@pytest.mark.parametrize("dark_enabled", [False, True])
@pytest.mark.parametrize("calibrate_dark", [False, True])
def test_gpu_calibration_order_and_all_input_pedestals(gpu, flat_enabled, dark_enabled, calibrate_dark):
    rng = np.random.default_rng(904)
    raw = rng.uniform(-0.04, 1.1, (43, 59)).astype(np.float32)
    bias = rng.uniform(0.02, 0.03, raw.shape).astype(np.float32)
    dark = rng.uniform(0.03, 0.08, raw.shape).astype(np.float32) if dark_enabled else None
    flat = rng.uniform(0.1, 0.9, raw.shape).astype(np.float32) if flat_enabled else None
    before = [value.copy() for value in (raw, bias, dark, flat) if value is not None]
    settings = dict(master_bias=bias, master_dark=dark, master_flat=flat,
                    calibrate_dark=calibrate_dark, input_pedestal_dn=23.5,
                    bias_pedestal_dn=-10, dark_pedestal_dn=19, flat_pedestal_dn=21,
                    output_pedestal_dn=150)
    actual = gpu.calibrate_light(raw, **settings)
    expected = reference.calibrate_light(raw, **settings)
    np.testing.assert_array_equal(actual.pixels, expected.pixels)
    for name in ("output_pedestal_dn", "clipped_low_count", "clipped_high_count",
                 "flat_divisor_guarded_pixels"):
        assert actual.audit[name] == expected.audit[name]
    assert actual.audit["actual_backend"] == "cuda"
    assert actual.audit["pixel_statistics_backend"] == "cuda_thrust_sort_reduce"
    for old, value in zip(before, (value for value in (raw, bias, dark, flat) if value is not None)):
        np.testing.assert_array_equal(old, value)


@pytest.mark.parametrize("fraction", [0.0, 0.05, 0.25])
def test_gpu_flat_scale_keeps_boundary_ties_and_divisor_guard(gpu, fraction):
    flat = np.repeat(np.array([0, 0.25, 0.5, 0.75, 1], dtype=np.float32), 100).reshape(20, 25)
    raw = np.full_like(flat, 0.01)
    actual = gpu.calibrate_light(raw, master_flat=flat, flat_scale_clipping_factor=fraction)
    expected = reference.calibrate_light(raw, master_flat=flat, flat_scale_clipping_factor=fraction)
    np.testing.assert_array_equal(actual.pixels, expected.pixels)
    assert actual.audit["flat_divisor_guarded_pixels"] == 100
    assert actual.audit["flat_scale"] == expected.audit["flat_scale"]


@pytest.mark.parametrize("limit", [0.0001, 0.001, 0.01])
def test_gpu_auto_pedestal_tail_rank_and_counts(gpu, limit):
    raw = np.full((128, 128), 0.1, dtype=np.float32)
    raw.flat[:300] = -np.linspace(0.00001, 0.01, 300, dtype=np.float32)
    actual = gpu.calibrate_light(raw, output_pedestal_mode="auto", auto_pedestal_limit=limit)
    expected = reference.calibrate_light(raw, output_pedestal_mode="auto", auto_pedestal_limit=limit)
    np.testing.assert_array_equal(actual.pixels, expected.pixels)
    assert actual.audit["output_pedestal_dn"] == expected.audit["output_pedestal_dn"]
    assert actual.audit["auto_tail_count"] == 300
    assert actual.audit["clipped_low_count"] == expected.audit["clipped_low_count"]


def test_gpu_calibration_does_not_call_numpy_statistics_or_cpu_reference(gpu, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU image statistics must not execute in the CUDA API")

    raw = np.linspace(0.02, 0.8, 10000, dtype=np.float32).reshape(100, 100)
    flat = np.linspace(0.1, 0.9, 10000, dtype=np.float32).reshape(100, 100)
    for name in ("flat_scale", "automatic_pedestal_dn", "calibrate_light", "calibrate_flat"):
        monkeypatch.setattr(reference, name, forbidden)
    with monkeypatch.context() as context:
        for name in ("sort", "partition", "median", "mean", "sum", "count_nonzero", "isfinite"):
            context.setattr(np, name, forbidden)
        result = gpu.calibrate_light(raw, master_flat=flat, output_pedestal_mode="auto")
    assert result.pixels.shape == raw.shape
    assert result.audit["cpu_fallback"] is False


def test_gpu_calibration_rejects_unimplemented_modes_before_device_work():
    for option in ("optimize_darks", "overscan", "cfa"):
        with pytest.raises(reference.UnsupportedCalibration):
            wbpp_gpu.calibrate_light(np.ones((3, 4)), **{option: True})
    with pytest.raises(ValueError, match="shape"):
        wbpp_gpu.calibrate_light(np.ones((3, 4)), master_bias=np.ones((2, 4)))
    with pytest.raises(ValueError, match="integer"):
        wbpp_gpu.calibrate_light(np.ones((3, 4)), output_pedestal_dn=1.5)
    with pytest.raises(ValueError, match="finite"):
        wbpp_gpu.calibrate_light(np.ones((3, 4)), input_pedestal_dn=10**1000)
    with pytest.raises(ValueError, match="clipping fraction"):
        wbpp_gpu.calibrate_light(np.ones((3, 4)), flat_scale_clipping_factor=0.29)
    with pytest.raises(ValueError, match="pedestal limit"):
        wbpp_gpu.calibrate_light(np.ones((3, 4)), auto_pedestal_limit=0.02)


def test_gpu_calibration_rejects_nonfinite_and_ambiguous_zero_rank_on_device(gpu):
    with pytest.raises(ValueError, match="nonfinite"):
        gpu.calibrate_light(np.full((10, 10), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="scaling factor"):
        gpu.calibrate_light(np.ones((10, 10)), master_flat=np.zeros((10, 10)))
    with pytest.raises(ValueError, match="tail rank is zero"):
        gpu.calibrate_light(np.full((10, 10), -0.001), output_pedestal_mode="auto")
    assert gpu.calibrate_light(np.full((10, 10), 0.1), output_pedestal_mode="auto").audit["output_pedestal_dn"] == 0


def test_gpu_calibration_fails_explicitly_without_optional_extension(monkeypatch):
    def unavailable():
        raise wbpp_gpu.CUDAUnavailableError("missing")

    monkeypatch.setattr(wbpp_gpu, "_backend", unavailable)
    with pytest.raises(wbpp_gpu.CUDAUnavailableError):
        wbpp_gpu.calibrate_light(np.ones((10, 10)))


def test_gpu_native_auto_pedestal_int32_overflow_and_float32_rank(gpu):
    # ImageCalibration's native Float32 multiplication overflows its Int32
    # conversion here; the native fallback is one DN, not the normal1000 cap.
    result = gpu.calibrate_light(np.full((128, 128), -1e10, dtype=np.float32),
                                 output_pedestal_mode="auto")
    assert result.audit["output_pedestal_dn"] == 1
    assert result.audit["clipped_low_count"] == 128 * 128
    # float32(.0001)*double(10000) is just below1, hence native rank zero.
    with pytest.raises(ValueError, match="tail rank is zero"):
        gpu.calibrate_light(np.full((100, 100), -0.001, dtype=np.float32),
                            output_pedestal_mode="auto", auto_pedestal_limit=0.0001)


ORACLES = Path("C:/wbpp195_benchmark_20261008/native_probes")


@pytest.mark.parametrize("version", ["native_v2", "native_v4"])
@pytest.mark.parametrize("case,options,pedestal", [
    ("ic_literal0", {}, 0),
    ("ic_literal100", {"output_pedestal_dn": 100}, 100),
    ("ic_auto_0.0001", {"output_pedestal_mode": "auto", "auto_pedestal_limit": 0.0001}, 254),
    ("ic_auto_0.001", {"output_pedestal_mode": "auto", "auto_pedestal_limit": 0.001}, 209),
    ("ic_auto_0.01", {"output_pedestal_mode": "auto", "auto_pedestal_limit": 0.01}, 155),
])
def test_gpu_native_pedestal_oracle(gpu, version, case, options, pedestal):
    from astropy.io import fits

    root = ORACLES / version
    oracle = root / case / "negative_tail_c.npy"
    if not oracle.exists():
        pytest.skip("local native IC oracle unavailable")
    result = gpu.calibrate_light(
        fits.getdata(root / "input/negative_tail.fits"),
        master_bias=np.load(root / "input/bias.npy").squeeze(), **options,
    )
    assert result.audit["output_pedestal_dn"] == pedestal
    np.testing.assert_array_equal(result.pixels.view(np.uint32), np.load(oracle).squeeze().view(np.uint32))


@pytest.mark.parametrize("version", ["native_v2", "native_v4"])
@pytest.mark.parametrize("fraction", [0.0, 0.05, 0.25])
def test_gpu_native_flat_scale_oracle(gpu, version, fraction):
    from astropy.io import fits

    root = ORACLES / version
    oracle = root / f"ic_flat_{fraction}" / "constant_c.npy"
    if not oracle.exists():
        pytest.skip("local native IC flat oracle unavailable")
    result = gpu.calibrate_light(
        fits.getdata(root / "input/constant.fits"),
        master_flat=np.load(root / "input/flat.npy").squeeze(),
        flat_scale_clipping_factor=fraction,
    )
    np.testing.assert_array_equal(result.pixels.view(np.uint32), np.load(oracle).squeeze().view(np.uint32))


@pytest.mark.parametrize("version,case", [
    ("calibration_edge_v2", "flat_constant"), ("calibration_edge_v2", "flat_step"),
    ("native_v4", "ic_positive_auto"), ("native_v4", "ic_dim_flat"),
    ("native_v4", "ic_dark_hot_False"),
])
def test_gpu_native_flat_edges_and_raw_dark(gpu, version, case):
    from astropy.io import fits
    from glass.io.xisf_io import read_xisf_data

    root = ORACLES / version
    config = root / "config.json"
    if not config.exists():
        pytest.skip("local native IC edge oracle unavailable")
    settings = next(row["parameters"] for row in json.loads(config.read_text())["cases"] if row["name"] == case)
    source = Path(settings["targetFrames"][0][1])
    oracle = root / case / f"{source.stem}_c.npy"
    options = {}
    for kind in ("bias", "dark", "flat"):
        name = f"master{kind.title()}"
        if settings.get(f"{name}Enabled"):
            path = Path(settings[f"{name}Path"])
            cached = path.with_suffix(".npy")
            options[f"master_{kind}"] = np.load(cached).squeeze() if cached.exists() else read_xisf_data(path)
    if case == "ic_positive_auto":
        options["output_pedestal_mode"] = "auto"
    actual = gpu.calibrate_light(fits.getdata(source), **options)
    np.testing.assert_array_equal(actual.pixels.view(np.uint32), np.load(oracle).squeeze().view(np.uint32))


@pytest.mark.parametrize("version,case,target,flat,fraction", [
    ("flat_scalar_rounding_v1", "tail1", "tail1_target", "tail1_flat", 0.05),
    ("flat_scalar_rounding_v2", "trim29_tail8", "target", "flat", 0.145),
])
def test_gpu_native_flat_vector_tail_and_trim_parameter_precision(
    gpu, version, case, target, flat, fraction,
):
    from astropy.io import fits

    root = ORACLES / version
    oracle = root / case / f"{target}_c.npy"
    if not oracle.exists():
        pytest.skip("local native vector-tail oracle unavailable")
    actual = gpu.calibrate_light(
        fits.getdata(root / "input" / f"{target}.fits"),
        master_flat=np.load(root / "input" / f"{flat}.npy").squeeze(),
        flat_scale_clipping_factor=fraction,
    )
    np.testing.assert_array_equal(actual.pixels.view(np.uint32), np.load(oracle).squeeze().view(np.uint32))


def test_native_binding_rejects_outside_imagecalibration_parameter_limits(gpu):
    image = np.ones((3, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="outside supported range"):
        gpu._backend().calibrate(image, flat_clipping_fraction=0.29)
    with pytest.raises(ValueError, match="outside supported range"):
        gpu._backend().calibrate(image, auto_limit=0.02)
