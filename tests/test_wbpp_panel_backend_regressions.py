import hashlib
from pathlib import Path
import struct

from astropy.io import fits
import numpy as np
import pytest

from glass.api import preflight_wbpp_independent_job, read_job_event_detail, run_wbpp_independent_job


@pytest.fixture
def cuda():
    from glass.engine.wbpp_gpu import backend_status

    status = backend_status()
    if not status.get("available"):
        pytest.skip("Independent CUDA module or GPU unavailable")


def _stars(rng):
    y, x = np.mgrid[:320, :384]
    image = np.zeros(x.shape)
    for sy in range(24, 300, 31):
        for sx in range(23, 364, 35):
            amplitude = rng.uniform(.15, .5)
            center_x, center_y = (sx + rng.uniform(-2, 2), sy + rng.uniform(-2, 2))
            radius = rng.uniform(1.4, 2.0)
            image += amplitude * np.exp(-((x - center_x) ** 2 + (y - center_y) ** 2) / (2 * radius ** 2))
    return image


def _request(root, frames, **parameters):
    return {"api_version": "1", "output_dir": str(root / "result"),
            "processing": {"mode": "multi_group", "frames": [
                {"source_id": f"L{index + 1}", "path": str(file)} for index, file in enumerate(frames)]},
            "wbpp_parameters": {"autocrop": False, "platesolve": False, "fitsCoordinateConvention": 1,
                "pixelInterpolation": 4, "imageRegistration": False, "localNormalization": False,
                "subframeWeightingEnabled": False, "rejection_4": 0, **parameters},
            "options": {"checkpoint_policy": "final", "tile_rows": 32}}


def _run(request):
    frames = request["processing"]["frames"]
    before = [hashlib.sha256(Path(row["path"]).read_bytes()).digest() for row in frames]
    result = run_wbpp_independent_job(request)
    assert before == [hashlib.sha256(Path(row["path"]).read_bytes()).digest() for row in frames]
    assert result["status"] == "succeeded", result.get("error")
    return result, next(iter(result["result"]["groups"].values()))


def test_cfa_final_weight_rejection_locks_all_planes_and_keeps_requested_ln_images(tmp_path, cuda):
    rng = np.random.default_rng(6128)
    image = _stars(rng)
    paths = []
    for index in range(5):
        ordinary = .075 + image + rng.normal(0, .0017, size=image.shape)
        green = .075 + image * (.44 if index == 4 else 1) + rng.normal(
            0, .0037 if index == 4 else .0017, size=image.shape)
        mosaic = ordinary.copy()
        mosaic[::2, 1::2] = green[::2, 1::2]
        mosaic[1::2, ::2] = green[1::2, ::2]
        path = tmp_path / f"bayer-{index}.fits"
        fits.writeto(path, np.rint(np.clip(mosaic, 0, 1) * 65535).astype(np.uint16),
                     fits.Header({"IMAGETYP": "Light", "EXPTIME": 60, "XBINNING": 1,
                                  "YBINNING": 1, "BAYERPAT": "RGGB", "FILTER": "OSC"}))
        paths.append(path)
    request = _request(tmp_path, paths, localNormalization=True, localNormalizationGenerateImages=True,
                       localNormalizationPsfMinSNR=18, localNormalizationReferenceFrameGenerationMethod=0,
                       subframeWeightingEnabled=True, subframesWeightsMethod=2, minWeight=.57)
    request["processing"]["cfa"] = {"pattern": "RGGB", "method": "bilinear", "output": "both"}
    _, group = _run(request)
    retained = ["L1", "L2", "L3", "L4"]
    assert group["frame_selection_rejected_source_ids"] == group["ln_failed_source_ids"] == []
    assert group["included_source_ids"] == retained
    assert set(group["color_channels"]) == set("RGB")
    for channel, result in group["color_channels"].items():
        assert result["included_source_ids"] == retained
        images = result["normalized_images"]
        assert set(images) == {*retained, "L5"}
        assert all(Path(artifact["path"]).is_file() for artifact in images.values())
    with fits.open(group["outputs"]["rgb_fits"]) as hdus:
        assert hdus[0].data.shape == (3, *image.shape)
        assert np.isfinite(hdus[0].data).all()


def _rgb_xisf(path, image):
    import zstandard

    planes = np.ascontiguousarray(image, dtype="<f4")
    size = planes.nbytes
    payload = zstandard.ZstdCompressor().compress(planes.tobytes())
    header = (f'<xisf version="1.0"><Image geometry="{planes.shape[2]}:{planes.shape[1]}:3" '
              f'colorSpace="RGB" sampleFormat="Float32" compression="zstd:{size}" '
              f'location="attachment:4096:{len(payload)}">'
              '<FITSKeyword name="IMAGETYP" value="Light"/><FITSKeyword name="EXPTIME" value="60"/>'
              '<FITSKeyword name="XBINNING" value="1"/><FITSKeyword name="YBINNING" value="1"/>'
              '<FITSKeyword name="FILTER" value="RGB"/></Image></xisf>').encode()
    prefix = b"XISF0100" + struct.pack("<II", len(header), 0) + header
    path.write_bytes(prefix + bytes(4096 - len(prefix)) + payload)


def _master(path, data, role, **keywords):
    header = fits.Header({"IMAGETYP": "Master " + role, "EXPTIME": 60 if role == "Dark" else 0,
                          "XBINNING": 1, "YBINNING": 1, "FILTER": "RGB", **keywords})
    if data.ndim == 3:
        header["COLORSPC"] = "RGB"
    fits.writeto(path, data, header)
    return path


@pytest.mark.parametrize("channels", (1, 3))
def test_rgb_zstd_xisf_calibrates_with_mono_or_rgb_master_dark(tmp_path, cuda, channels):
    y, x = np.mgrid[:64, :72].astype(np.float32)
    signal = np.stack([base + .002 * x + .001 * y for base in (.19, .28, .41)])
    rng = np.random.default_rng(4301)
    mono = np.asarray(.01 + rng.normal(0, .00020, x.shape), dtype=np.float32)
    mono[24, 30] = .08
    dark = mono if channels == 1 else np.stack([mono * scale for scale in (.8, 1.0, 1.3)])
    master_dark = _master(tmp_path / "dark.fits", dark, "Dark")
    master_flat = _master(tmp_path / "flat.fits", np.full(x.shape, .5, np.float32), "Flat")
    lights = [tmp_path / f"rgb-{index}.xisf" for index in range(3)]
    for path in lights:
        _rgb_xisf(path, signal + dark)
    request = _request(tmp_path, [*lights, master_dark, master_flat])
    job, group = _run(request)
    audit_event = next(row for row in job["stages"] if row["stage"].endswith("/calibrate:L1")
                       and row["status"] == "succeeded")
    detail = read_job_event_detail(job["output_dir"], audit_event["event_id"])
    maps = detail["audit"]["cosmetic_maps"]
    assert len(maps) == channels
    assert all(0 < item["defect_count"] < x.size // 10 for item in maps)
    assert sum(item["apply_count"] for item in maps) == 3
    assert set(group["included_source_ids"]) == {"L1", "L2", "L3"}
    master = np.load(group["outputs"]["pixels"])
    assert master.shape == signal.shape
    assert np.isfinite(master).all() and np.all(np.diff(master[:, 2:12, 2:12].mean(axis=(1, 2))) > 0)

    # Check numerical calibration before ImageIntegration's additive scaling.
    request["output_dir"] = str(tmp_path / "calibration-only")
    request["wbpp_parameters"]["integrate"] = False
    calibrated_job, _ = _run(request)
    event = next(row for row in calibrated_job["stages"] if row["stage"].endswith("/calibrate:L1")
                 and row["status"] == "succeeded")
    detail = read_job_event_detail(calibrated_job["output_dir"], event["event_id"])
    calibrated = np.load(detail["output"]["path"])
    (flat_scale,) = detail["audit"]["flat_scaling_factors"]
    np.testing.assert_allclose(calibrated[:, 2:12, 2:12], signal[:, 2:12, 2:12] * (flat_scale / .5),
                               rtol=0, atol=5e-7)


def test_preflight_rejects_subtracting_rgb_bias_from_mono_dark(tmp_path):
    mono = np.full((32, 36), .02, dtype=np.float32)
    rgb = np.stack([mono * scale for scale in (1, 2, 3)])
    dark = _master(tmp_path / "dark.fits", mono, "Dark")
    bias = _master(tmp_path / "bias.fits", rgb, "Bias")
    lights = [tmp_path / f"rgb-{index}.xisf" for index in range(3)]
    for path in lights:
        _rgb_xisf(path, rgb)
    request = _request(tmp_path, [*lights, dark, bias])
    request["group_overrides"] = [{"selector": {"image_type": 4},
                                   "parameters": {"optimizeMasterDark": True}}]
    with pytest.raises(ValueError, match="cannot subtract an RGB Master Bias from a mono Master Dark"):
        preflight_wbpp_independent_job(request)
    assert not Path(request["output_dir"]).exists()


def _fast_stars(rng):
    image = np.full((1080, 1440), .027, dtype=np.float64)
    y, x = np.mgrid[-12:13, -12:13]
    for sy in range(90, 1010, 150):
        for sx in range(95, 1360, 163):
            cy, cx = sy + rng.integers(-13, 14), sx + rng.integers(-13, 14)
            radius = rng.uniform(2.3, 3.2)
            image[cy - 12:cy + 13, cx - 12:cx + 13] += (
                rng.uniform(.24, .66) * np.exp(-(x * x + y * y) / (2 * radius * radius)))
    return image


@pytest.mark.parametrize("stage", ("calibration", "registration", "inactive_fast", "fast"))
def test_final_checkpoints_retain_the_requested_terminal_images(tmp_path, cuda, stage):
    rng = np.random.default_rng(6128)
    image = _fast_stars(rng) if stage == "fast" else .075 + _stars(rng)
    lights = []
    for index in range(4):
        data = image + rng.normal(0, .00055 if stage == "fast" else .0017, size=image.shape)
        path = tmp_path / f"light-{index}.fits"
        fits.writeto(path, np.rint(np.clip(data, 0, 1) * 65535).astype(np.uint16),
                     fits.Header({"IMAGETYP": "Light", "EXPTIME": 60, "XBINNING": 1, "YBINNING": 1}))
        lights.append(path)
    request = _request(tmp_path, lights, integrate=stage == "fast", imageRegistration=stage != "calibration",
                       bestFrameReferenceMethod=0, referenceImage=str(lights[0]))
    if stage in ("inactive_fast", "fast"):
        request["group_overrides"] = [{"selector": {"image_type": 4, "mode": 2}, "parameters": {
            "fastIntegrationData.enabled": True, "fastIntegrationData.saveRegisteredImages": True}}]
    _, group = _run(request)
    images = group["registered_images"] if stage == "fast" else group["frames"]
    assert set(images) == {"L1", "L2", "L3", "L4"}
    expected_folder = "registered" if stage in ("fast", "registration") else "calibrated"
    assert all(Path(path).is_file() and Path(path).parent.name == expected_folder for path in images.values())
