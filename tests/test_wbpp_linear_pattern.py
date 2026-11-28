from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from glass.engine import wbpp_linear_pattern as lps


def test_wbpp_native_parameter_domain_and_order():
    schema = lps.parameter_schema()
    assert schema["properties"]["linearPatternSubtractionMode"]["enum"] == [0, 1, 2]
    assert schema["properties"]["linearPatternSubtractionRejectionLimit"]["minimum"] == 0
    assert schema["properties"]["linearPatternSubtractionRejectionLimit"]["maximum"] == 15
    assert schema["mode_order"]["2"] == ["columns", "rows"]


@pytest.mark.parametrize("mode", [True, -1, 3, 1.5, "1"])
def test_bad_mode_is_rejected_before_cuda(mode):
    with pytest.raises(lps.UnsupportedLinearPattern, match="mode"):
        lps.detect(np.full((258, 258), .2, dtype=np.float32), mode=mode)


@pytest.mark.parametrize("limit", [False, -1, 16, float("inf"), 1.5])
def test_bad_rejection_limit_is_rejected_before_cuda(limit):
    with pytest.raises(lps.UnsupportedLinearPattern, match="rejection_limit"):
        lps.detect(np.full((258, 258), .2, dtype=np.float32), rejection_limit=limit)


@pytest.mark.parametrize("image", [np.zeros((257, 300)), np.zeros((300, 300, 3)),
                                  np.full((258, 258), np.nan), np.zeros((258, 258), complex)])
def test_bad_geometry_or_samples_fail_explicitly(image):
    with pytest.raises(lps.UnsupportedLinearPattern):
        lps.detect(image)


@pytest.mark.parametrize("lines", [((300, 0, 10),), ((2, 0, 300),), ((2, 20, 10),),
                                  ((2, 0, 10), (2, 5, 20)), ((True, 0, 10),)])
def test_invalid_defect_segments_fail_before_cuda(lines):
    image = np.full((258, 258), .2, dtype=np.float32)
    with pytest.raises(lps.UnsupportedLinearPattern):
        lps.apply(image, lps.LinearDefects(image.shape, 0, 5, lines))


def test_combined_mode_reestimates_row_pattern_after_column_correction(monkeypatch):
    calls = []

    class Backend:
        def linear_pattern_apply(self, image, columns, limit, lines, diagnostics):
            calls.append((columns, image.copy(), tuple(lines), limit, diagnostics))
            return {"pixels": image + np.float32(.125 if columns else .25), "layers": []}

    monkeypatch.setattr(lps, "_backend", lambda: Backend())
    image = np.full((258, 259), .25, dtype=np.float32)
    defects = lps.LinearDefects(image.shape, 2, 7, ((3, 0, 257),), ((4, 0, 258),))
    result = lps.apply(image, defects)
    assert [c[0] for c in calls] == [True, False]
    np.testing.assert_array_equal(calls[1][1], image + np.float32(.125))
    np.testing.assert_array_equal(result.pixels, image + np.float32(.375))
    assert result.audit["global_rejection_limit"] == 7
    assert result.audit["output_truncation"] is False


def test_detection_uses_original_reference_for_both_orientations(monkeypatch):
    calls = []

    class Backend:
        def linear_pattern_detect(self, image, columns, limit, diagnostics):
            calls.append((columns, image.copy()))
            return {"lines": [[12, 20, 200]], "statistics": [], "layers": []}

    monkeypatch.setattr(lps, "_backend", lambda: Backend())
    image = np.full((258, 259), .25, dtype=np.float32)
    result = lps.detect(image, mode=2)
    assert result.columns == result.rows == ((12, 20, 200),)
    np.testing.assert_array_equal(calls[0][1], calls[1][1])


def test_missing_cuda_capability_does_not_fallback(monkeypatch):
    from glass.engine import wbpp_gpu
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: object())
    with pytest.raises(wbpp_gpu.CUDAUnavailableError, match="linear pattern"):
        lps.detect(np.full((258, 258), .2, dtype=np.float32))


@pytest.mark.parametrize("shape,axis", [((3, 258, 259), None), ((3, 258, 259), True),
                                      ((3, 258, 259), 1), ((4, 258, 259), 0),
                                      ((258, 259), 0)])
def test_rgb_requires_unambiguous_channel_axis(shape, axis):
    with pytest.raises(lps.UnsupportedLinearPattern):
        lps.detect(np.full(shape, .2, dtype=np.float32), channel_axis=axis)


def test_rgb_and_mono_defect_tables_cannot_be_mixed():
    with pytest.raises(lps.UnsupportedLinearPattern, match="channels"):
        lps.apply(np.full((3, 258, 259), .2, dtype=np.float32),
                  lps.LinearDefects((258, 259), 0, 5), channel_axis=0)


def test_missing_rgb_capability_does_not_call_mono_backend(monkeypatch):
    from glass.engine.wbpp_gpu import CUDAUnavailableError
    monkeypatch.setattr(lps, "_backend", lambda: object())
    with pytest.raises(CUDAUnavailableError, match="RGB linear pattern"):
        lps.detect(np.full((3, 258, 259), .2, dtype=np.float32), channel_axis=0)


def _cuda():
    from glass.engine.wbpp_gpu import available_cuda
    if not available_cuda():
        pytest.skip("optional WBPP CUDA module/device unavailable")


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("mode", [0, 1])
def test_cooperative_device_lines_match_legacy_statistics_and_release_cuda(channels, mode):
    _cuda()
    import gc

    native = lps._backend()
    if not getattr(native, "cuda_linear_pattern_device_context", False):
        pytest.skip("device LPS context unavailable")
    rng = np.random.default_rng(1706)
    shape = (259, 263) if channels == 1 else (3, 259, 263)
    reference = (.2 + rng.normal(0, .001, shape)).astype(np.float32)
    reference[..., 14, :] += .07
    reference[..., :, 31] += .05
    image = (.2 + rng.normal(0, .004, shape)).astype(np.float32)
    image[..., 14, :] += .08
    image[..., :, 31] += .06
    image[..., 30:35, 40:45] = np.float32(-.02)
    image[..., 35:40, 40:45] = np.float32(-0.0)
    image[..., 40:43, 40:45] = np.float32(1.4)
    transfer = native.create_job_transfer_context(pinned_slot_bytes=4096)
    context = source = target = result = None
    try:
        source = transfer.upload(reference)
        context = lps.prepare_device_context(source, mode=mode)
        source = None
        legacy = lps.apply(image, context.defects, channel_axis=0 if channels == 3 else None)
        target = transfer.upload(image)
        result = context.apply_device(target)
        actual = transfer.download(result.pixels)
        np.testing.assert_array_equal(actual.view(np.uint8), legacy.pixels.view(np.uint8))
        assert result.audit["stages"] == legacy.audit["stages"]
        assert result.audit["execution"]["image_upload_bytes"] == 0
        assert result.audit["execution"]["image_download_bytes"] == 0
    finally:
        source = target = result = None
        if context is not None:
            context.close()
        gc.collect()
        transfer.close()
    assert all(transfer.info()[key] == 0 for key in
               ("live_tensors", "live_device_bytes", "live_events", "leaked_device_bytes", "pinned_bytes"))


def test_empty_defect_map_leaves_every_pixel_unchanged_cuda():
    _cuda()
    rng = np.random.default_rng(3526)
    image = rng.uniform(.1, .5, (258, 263)).astype(np.float32)
    before = image.copy()
    result = lps.apply(image, lps.LinearDefects(image.shape, 2, 5))
    np.testing.assert_array_equal(result.pixels.view(np.uint32), before.view(np.uint32))
    np.testing.assert_array_equal(image.view(np.uint32), before.view(np.uint32))


def test_zero_background_is_native_processing_failure_cuda():
    _cuda()
    image = np.zeros((258, 263), dtype=np.float32)
    with pytest.raises(ValueError, match="background level is zero"):
        lps.apply(image, lps.LinearDefects(image.shape, 1, 5))


@pytest.mark.parametrize("columns", [True, False])
def test_native_full_detection_and_correction_oracle(columns):
    _cuda()
    parent = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    folder = Path(parent)/"expansion_v2/calibration/linear_pattern" if parent else None
    if folder is None or not (folder/"v2/native_report.json").exists():
        pytest.skip("external native LDD/LPS fixture unavailable")
    from glass.io.xisf_io import read_xisf_data

    report = json.loads((folder/"v2/native_report.json").read_text())
    assert report["error"] is None
    case = next(c for c in report["cases"] if c["columns"] == columns)
    image = np.load(folder/"source.npy")
    mode = 0 if columns else 1
    defects = lps.detect(image, mode=mode, rejection_limit=5)
    assert [list(v) for v in (defects.columns if columns else defects.rows)] == case["lines"]
    result = lps.apply(image, defects)
    prefix = "col" if columns else "row"
    expected = read_xisf_data(folder/f"v2/{prefix}_corrected.xisf")
    np.testing.assert_array_equal(result.pixels.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("case_name", ["mode0_limit0", "mode1_limit15", "mode2_limit3", "mode2_limit15"])
def test_native_control_boundaries_and_sequential_orientations(case_name):
    _cuda()
    parent = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    folder = Path(parent)/"expansion_v2/calibration/linear_pattern" if parent else None
    if folder is None or not (folder/"v3/native_report.json").exists():
        pytest.skip("external native LDD/LPS boundary fixtures unavailable")
    from glass.io.xisf_io import read_xisf_data

    report = json.loads((folder/"v3/native_report.json").read_text())
    assert report["error"] is None
    case = next(c for c in report["cases"] if c["name"] == case_name)
    image = np.load(folder/"source.npy")
    defects = lps.detect(image, mode=case["mode"], rejection_limit=case["rejection_limit"])
    for direction in case["detections"]:
        lines = defects.columns if direction["columns"] else defects.rows
        assert [list(v) for v in lines] == direction["lines"]
    result = lps.apply(image, defects)
    expected = read_xisf_data(case["outputs"][-1])
    np.testing.assert_array_equal(result.pixels.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("version", ["v4", "v5"])
@pytest.mark.parametrize("columns", [True, False])
def test_native_rgb_pooled_statistics_and_layouts(version, columns):
    _cuda()
    parent = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    folder = Path(parent)/"expansion_v2/calibration/linear_pattern" if parent else None
    if folder is None or not (folder/version/"native_report.json").exists():
        pytest.skip("external native RGB LDD/LPS fixture unavailable")
    from glass.engine.wbpp_gpu import _backend
    from glass.io.xisf_io import read_xisf_image_spec

    report = json.loads((folder/version/"native_report.json").read_text())
    assert report["error"] is None
    case = next(c for c in report["cases"] if c["columns"] == columns)
    image = np.load(folder/("rgb.npy" if version == "v4" else "rgb_partial.npy"))
    mode, prefix = (0, "col") if columns else (1, "row")
    defects = lps.detect(image, mode=mode, channel_axis=0)
    assert defects.channels == 3
    assert [list(v) for v in (defects.columns if columns else defects.rows)] == case["lines"]
    if version == "v5":
        assert any(v[1] != 0 or v[2] != (image.shape[1 if columns else 2]-1)
                   for v in case["lines"])
    result = lps.apply(np.moveaxis(image, 0, -1), defects, channel_axis=-1)
    output = folder/version/f"{prefix}_corrected.xisf"
    spec = read_xisf_image_spec(output)
    assert spec.compression is None and spec.channels == 3
    expected = np.fromfile(output, dtype=spec.dtype, offset=spec.attachment_offset,
                           count=image.size).reshape(image.shape)
    np.testing.assert_array_equal(np.moveaxis(result.pixels, -1, 0).view(np.uint32),
                                  expected.view(np.uint32))
    native = _backend().linear_pattern_detect(image, columns, 5, True)
    np.testing.assert_array_equal(np.asarray(native["statistics"])[:, :2].view(np.uint64),
                                  np.asarray([[s["median"], s["mad"]]
                                              for s in case["detection_statistics"]]).view(np.uint64))


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("row_lines", [(), ((7, 0, 262), (11, 0, 9), (11, 20, 222))])
def test_resident_sequence_matches_separate_gpu_images_and_direction_audits_cuda(channels, row_lines):
    _cuda()
    from glass.engine.wbpp_gpu import _backend
    native = _backend()
    if not getattr(native, "cuda_linear_pattern_resident_sequence", False):
        pytest.skip("rebuild CUDA module for resident LPS sequence")
    rng = np.random.default_rng(95138)
    shape = (258, 263) if channels == 1 else (3, 258, 263)
    image = rng.uniform(.1, .3, shape).astype(np.float32)
    columns = ((5, 0, 257), (10, 11, 200))
    first = native.linear_pattern_apply(image, True, 5, columns, True)
    second = native.linear_pattern_apply(first["pixels"], False, 5, row_lines, True)
    combined = native.linear_pattern_apply_sequence(image, 5, columns, row_lines, True)
    np.testing.assert_array_equal(combined["pixels"].view(np.uint32), second["pixels"].view(np.uint32))
    for expected, actual in zip((first, second), combined["stages"]):
        assert "pixels" not in actual  # Only the final full image is a required host result.
        for key in ("large_scale", "small_scale", "pattern"):
            np.testing.assert_array_equal(actual[key].view(np.uint32), expected[key].view(np.uint32))
        for key in ("lines", "statistics", "channels", "background_median", "background_mad",
                    "model_median", "model_mad", "layers"):
            assert actual[key] == expected[key]
    assert combined["execution"]["image_upload_bytes"] == image.nbytes
    assert combined["execution"]["image_download_bytes"] == 7 * image.nbytes
    assert combined["execution"]["intermediate_image_round_trip"] is False
    # Also exercise the actual no-diagnostic public path and the RGB axis adapter.
    defects = lps.LinearDefects((258, 263), 2, 5, columns, row_lines, channels=channels)
    public = lps.apply(image, defects, channel_axis=0 if channels == 3 else None)
    np.testing.assert_array_equal(public.pixels.view(np.uint32), second["pixels"].view(np.uint32))
    assert public.audit["execution"]["image_download_bytes"] == image.nbytes


def test_resident_sequence_preserves_zero_background_failure_with_empty_tables_cuda():
    _cuda()
    from glass.engine.wbpp_gpu import _backend
    native = _backend()
    if not getattr(native, "cuda_linear_pattern_resident_sequence", False):
        pytest.skip("rebuild CUDA module for resident LPS sequence")
    image = np.zeros((258, 263), np.float32)
    with pytest.raises(ValueError, match="background level is zero"):
        native.linear_pattern_apply_sequence(image, 5, (), (), False)
