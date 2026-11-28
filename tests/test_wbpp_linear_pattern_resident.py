"""CPU-only facade checks for resident columns-to-rows LPS dispatch."""
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine import wbpp_linear_pattern as lps


@pytest.mark.parametrize("axis", [None, 0, -1])
def test_mode2_uses_one_native_sequence_and_preserves_stage_audits(monkeypatch, axis):
    planar = np.full((258, 259) if axis is None else (3, 258, 259), .25, np.float32)
    image = planar if axis != -1 else np.moveaxis(planar, 0, -1)
    channels = 1 if axis is None else 3
    defects = lps.LinearDefects((258, 259), 2, 7, ((3, 0, 257),), ((4, 0, 258),), channels=channels)
    original_stages = [
        {"background_median": .25, "background_mad": .01, "lines": [[3, 0, 257]],
         "statistics": [[.005, .002, 3.]], "channels": channels, "layers": []},
        {"background_median": .375, "background_mad": .02, "lines": [[4, 0, 258]],
         "statistics": [[.003, .001, 4.]], "channels": channels, "layers": []},
    ]
    execution = {"image_uploads": 1, "final_image_downloads": 1,
                 "image_upload_bytes": planar.nbytes, "image_download_bytes": planar.nbytes,
                 "intermediate_image_round_trip": False, "stream": "default", "synchronous_return": True}
    calls = []

    def sequence(pixels, limit, columns, rows, diagnostics):
        calls.append((limit, columns, rows, diagnostics))
        np.testing.assert_array_equal(pixels, planar)
        assert pixels.flags.c_contiguous
        return {"pixels": pixels + np.float32(.375), "stages": original_stages, "execution": execution}

    def separate(*args):
        pytest.fail("resident mode2 must not materialize the column result on the host")

    monkeypatch.setattr(lps, "_backend", lambda: SimpleNamespace(
        cuda_linear_pattern_rgb=True, cuda_linear_pattern_resident_sequence=True,
        linear_pattern_apply_sequence=sequence, linear_pattern_apply=separate))
    result = lps.apply(image, defects, channel_axis=axis)
    assert calls == [(7, defects.columns, defects.rows, False)]
    np.testing.assert_array_equal(result.pixels, image + np.float32(.375))
    assert result.audit["execution"] == execution
    assert result.audit["stages"] == [
        {"orientation": orientation, **{k: v for k, v in stage.items() if k != "layers"}}
        for orientation, stage in zip(("columns", "rows"), original_stages)
    ]
    assert all("layers" in stage for stage in original_stages)  # Do not mutate backend diagnostics.


@pytest.mark.parametrize("mode", [0, 1])
def test_single_direction_keeps_its_original_entry_and_audit(monkeypatch, mode):
    calls = []
    image = np.full((258, 259), .25, np.float32)

    def apply(pixels, columns, limit, lines, diagnostics):
        calls.append((columns, limit, tuple(lines), diagnostics))
        return {"pixels": pixels.copy(), "layers": [], "background_median": .25}

    def sequence(*args):
        pytest.fail("single-direction operations retain the existing native entry")

    monkeypatch.setattr(lps, "_backend", lambda: SimpleNamespace(
        cuda_linear_pattern_resident_sequence=True,
        linear_pattern_apply_sequence=sequence, linear_pattern_apply=apply))
    result = lps.apply(image, lps.LinearDefects(image.shape, mode, 5))
    assert calls == [(mode == 0, 5, (), False)]
    assert result.audit["stages"] == [
        {"orientation": "columns" if mode == 0 else "rows", "background_median": .25}]
    assert "execution" not in result.audit


def test_resident_failure_propagates_without_retry_or_partial_result(monkeypatch):
    error = ValueError("LPS background level is zero")
    calls = []

    def sequence(*args):
        calls.append("sequence")
        raise error

    def separate(*args):
        pytest.fail("a failed resident operation must not retry through the legacy path")

    monkeypatch.setattr(lps, "_backend", lambda: SimpleNamespace(
        cuda_linear_pattern_resident_sequence=True,
        linear_pattern_apply_sequence=sequence, linear_pattern_apply=separate))
    image = np.full((258, 259), .25, np.float32)
    with pytest.raises(ValueError) as caught:
        lps.apply(image, lps.LinearDefects(image.shape, 2, 5))
    assert caught.value is error and calls == ["sequence"]


def test_invalid_rows_are_rejected_before_any_resident_column_work(monkeypatch):
    def backend():
        pytest.fail("all direction tables must be validated before accessing CUDA")

    monkeypatch.setattr(lps, "_backend", backend)
    image = np.full((258, 259), .25, np.float32)
    defects = lps.LinearDefects(image.shape, 2, 5, ((2, 0, 257),), ((300, 0, 258),))
    with pytest.raises(lps.UnsupportedLinearPattern, match="coordinate"):
        lps.apply(image, defects)
