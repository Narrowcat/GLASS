from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from glass.engine import resident_reference_scout as scout_module
from glass.io.json_io import write_json


def _write_scout_plan(root: Path) -> Path:
    frames: list[dict[str, object]] = []
    yy, xx = np.indices((64, 64), dtype=np.float32)
    for index, offset in enumerate((0.0, 6.0), start=1):
        data = np.full((64, 64), 100.0, dtype=np.float32)
        for x, y, flux in ((14.0, 17.0, 900.0), (43.0, 21.0, 1100.0), (31.0, 47.0, 1000.0)):
            data += flux * np.exp(-(((xx - x - offset) ** 2 + (yy - y) ** 2) / (2.0 * 1.2**2)))
        path = root / f"light_{index:02d}.fits"
        fits.PrimaryHDU(data).writeto(path)
        frames.append(
            {
                "id": f"L{index:02d}",
                "path": str(path),
                "frame_type": "light",
                "filter": "H",
                "width": 64,
                "height": 64,
                "header_summary": {"PIERSIDE": "West", "OBJCTROT": 92.0},
            }
        )
    plan = root / "processing_plan.json"
    write_json(plan, {"frames": frames, "light_plans": []})
    return plan


def test_auto_reference_scout_reuses_one_fits_read_per_sample(
    tmp_path: Path,
    monkeypatch,
) -> None:
    plan = _write_scout_plan(tmp_path)
    read_count = 0
    original_read_tile = scout_module.FitsImageReader.read_tile

    def counted_read_tile(self, *args, **kwargs):
        nonlocal read_count
        read_count += 1
        return original_read_tile(self, *args, **kwargs)

    def cpu_equivalent_cuda_metrics(
        sample,
        *,
        median,
        noise,
        threshold_sigma,
        max_stars,
    ):
        return scout_module._cpu_star_metrics(
            sample,
            median=median,
            noise=noise,
            threshold_sigma=threshold_sigma,
            max_stars=max_stars,
        )

    monkeypatch.setattr(scout_module.FitsImageReader, "read_tile", counted_read_tile)
    monkeypatch.setattr(scout_module, "_cuda_catalog_available", lambda: (True, "unit_test"))
    monkeypatch.setattr(scout_module, "_cuda_catalog_metrics", cpu_equivalent_cuda_metrics)

    payload = scout_module.build_resident_reference_scout(
        plan,
        tmp_path,
        sample_stride=1,
        sample_side=64,
        max_frames=0,
        max_stars=50,
        catalog_backend="auto",
    )

    cache = payload["sample_cache"]
    assert payload["catalog_backend_resolution"]["cpu_guard"]["passed"] is True
    assert read_count == 2
    assert cache["fits_read_attempt_count"] == 2
    assert cache["fits_read_count"] == 2
    assert cache["cache_miss_count"] == 2
    assert cache["cache_hit_count"] == 2
    assert cache["avoided_fits_read_count"] == 2
    assert cache["stored_sample_count"] == 2
    assert cache["stored_bytes"] == 2 * 64 * 64 * np.dtype(np.float32).itemsize
    assert cache["catalog_pass_count"] == 2
    assert [row["backend"] for row in cache["catalog_passes"]] == ["cuda", "cpu"]
    assert cache["retains_full_crop"] is False


def test_reference_scout_starts_handoff_after_samples_before_catalog(
    tmp_path: Path,
    monkeypatch,
) -> None:
    plan = _write_scout_plan(tmp_path)
    events: list[str] = []

    def handoff_callback():
        events.append("handoff")
        return {"status": "started"}

    def cpu_equivalent_cuda_metrics(
        sample,
        *,
        median,
        noise,
        threshold_sigma,
        max_stars,
    ):
        assert events and events[0] == "handoff"
        events.append("catalog")
        return scout_module._cpu_star_metrics(
            sample,
            median=median,
            noise=noise,
            threshold_sigma=threshold_sigma,
            max_stars=max_stars,
        )

    monkeypatch.setattr(scout_module, "_cuda_catalog_available", lambda: (True, "unit_test"))
    monkeypatch.setattr(scout_module, "_cuda_catalog_metrics", cpu_equivalent_cuda_metrics)

    payload = scout_module.build_resident_reference_scout(
        plan,
        tmp_path,
        sample_stride=1,
        sample_side=64,
        max_frames=0,
        max_stars=50,
        catalog_backend="auto",
        on_samples_loaded=handoff_callback,
    )

    callback = payload["sample_cache"]["handoff_callback"]
    assert events[0] == "handoff"
    assert events.count("handoff") == 1
    assert events.count("catalog") == 2
    assert callback["attempted"] is True
    assert callback["status"] == "completed"
    assert callback["result"] == {"status": "started"}


def test_native_captured_raw_samples_preserve_scout_reference_and_rows(
    tmp_path: Path,
    monkeypatch,
) -> None:
    plan = _write_scout_plan(tmp_path)
    baseline = scout_module.build_resident_reference_scout(
        plan,
        tmp_path,
        sample_stride=2,
        sample_side=64,
        max_frames=0,
        max_stars=50,
        catalog_backend="cpu",
    )
    captured = np.stack(
        [
            np.asarray(fits.getdata(tmp_path / f"light_{index:02d}.fits"), dtype=np.float32)[::2, ::2]
            for index in (1, 2)
        ]
    )

    monkeypatch.setattr(
        scout_module.FitsImageReader,
        "read_tile",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("captured scout reread FITS")),
    )
    candidate = scout_module.build_resident_reference_scout(
        plan,
        tmp_path,
        sample_stride=2,
        sample_side=64,
        max_frames=0,
        max_stars=50,
        catalog_backend="cpu",
        captured_raw_samples=captured,
        captured_frame_indices=[0, 1],
        capture_metadata={
            "native_completion_reference_scout_decode_s": 0.001,
            "native_completion_reference_scout_capture_model": "unit_test",
        },
    )

    assert candidate["reference_frame_id"] == baseline["reference_frame_id"]
    assert candidate["frame_quality"] == baseline["frame_quality"]
    cache = candidate["sample_cache"]
    assert candidate["metric_source"] == "resident_reference_scout_native_completion_raw_sample_v1"
    assert cache["model"] == "native_completion_raw_u16_first_read_sample_capture"
    assert cache["fits_read_attempt_count"] == 0
    assert cache["fits_read_count"] == 0
    assert cache["native_full_frame_read_reuse_count"] == 2
    assert cache["avoided_fits_read_count"] == 2
    assert cache["stored_bytes"] == captured.nbytes


def test_native_captured_raw_samples_require_deterministic_frame_indices(tmp_path: Path) -> None:
    plan = _write_scout_plan(tmp_path)
    captured = np.zeros((2, 32, 32), dtype=np.float32)

    with np.testing.assert_raises_regex(ValueError, "deterministic scout selection"):
        scout_module.build_resident_reference_scout(
            plan,
            tmp_path,
            sample_stride=2,
            sample_side=64,
            max_frames=0,
            catalog_backend="cpu",
            captured_raw_samples=captured,
            captured_frame_indices=[1, 0],
        )
