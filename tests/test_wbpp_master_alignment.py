import hashlib
import json
import math
import os
import threading
import time

import numpy as np
import pytest
from astropy.io import fits

from glass.api import run_wbpp_independent_job
from glass import wbpp_master_alignment as alignment
from glass.wbpp_master_alignment import run_job

SHAPE = (600, 900)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def star_field(points, shape=SHAPE, seed=1):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    image = np.full(shape, 0.01, np.float32) + rng.normal(0, 0.0005, shape).astype(np.float32)
    for (px, py, flux) in points:
        if -10 < px < shape[1] + 10 and -10 < py < shape[0] + 10:
            image += (flux * np.exp(-((x - px) ** 2 + (y - py) ** 2) / (2 * 1.6 ** 2))).astype(np.float32)
    return image


def write(path, image):
    fits.PrimaryHDU(image).writeto(path)
    return {"path": str(path), "sha256": sha(path)}


def request(tmp_path, base, masters):
    return {"api_version": "1", "output_dir": str(tmp_path / "out"), "wbpp_parameters": {},
            "processing": {"mode": "align_masters", "identity": {"target": "t", "field": "f"}, "base": base, "masters": masters}}


def test_changed_master_fails_before_any_alignment(tmp_path):
    item = write(tmp_path / "L.fits", np.zeros((8, 8), np.float32))
    item["sha256"] = "0" * 64
    result = run_job(request(tmp_path, {"source_id": "L", "master": item}, []))
    assert result["status"] == "failed" and "changed" in result["error"]["message"]
    assert json.loads((tmp_path / "out/job.json").read_text())["status"] == "failed"


def test_api_dispatches_align_masters(tmp_path):
    item = write(tmp_path / "L.fits", np.zeros((8, 8), np.float32))
    item["sha256"] = "0" * 64
    assert run_wbpp_independent_job(request(tmp_path, {"source_id": "L", "master": item}, []))["status"] == "failed"


@pytest.mark.skipif(not os.environ.get("CUDA_VISIBLE_DEVICES", "x"), reason="needs CUDA")
def test_rotated_master_is_aligned_onto_the_base(tmp_path):
    rng = np.random.default_rng(7)
    stars = [(rng.uniform(0, SHAPE[1]), rng.uniform(0, SHAPE[0]), rng.uniform(0.05, 1.2)) for _ in range(260)]
    angle, dx, dy = math.radians(16.0), 23.0, -17.0
    c, s = math.cos(angle), math.sin(angle)
    cx, cy = SHAPE[1] / 2, SHAPE[0] / 2
    # Source sees each star at R(x - c) + c + d: base -> source homography.
    moved = [(c * (x - cx) - s * (y - cy) + cx + dx, s * (x - cx) + c * (y - cy) + cy + dy, f) for x, y, f in stars]
    base = write(tmp_path / "L.fits", star_field(stars))
    other = write(tmp_path / "R.fits", star_field(moved, seed=2))
    result = run_job(request(tmp_path, {"source_id": "L", "master": base}, [{"source_id": "R", "master": other}]))
    assert result["status"] == "succeeded", result
    manifest = json.loads((tmp_path / "out/alignment_manifest.json").read_text())
    m = np.array(manifest["masters"][0]["matrix"])
    probe = m @ np.array([cx + 100, cy + 50, 1.0])
    expect = (c * 100 - s * 50 + cx + dx, s * 100 + c * 50 + cy + dy)
    assert abs(probe[0] / probe[2] - expect[0]) < 0.2 and abs(probe[1] / probe[2] - expect[1]) < 0.2
    aligned = fits.getdata(manifest["masters"][0]["outputs"]["master"]["path"])
    reference = fits.getdata(tmp_path / "L.fits")
    inner = (slice(100, 500), slice(150, 750))
    assert np.corrcoef(aligned[inner].ravel(), reference[inner].ravel())[0, 1] > 0.95


@pytest.mark.skipif(not os.environ.get("CUDA_VISIBLE_DEVICES", "x"), reason="needs CUDA")
def test_unmatched_master_fails_alone(tmp_path):
    rng = np.random.default_rng(11)
    field = lambda seed: [(r.uniform(0, SHAPE[1]), r.uniform(0, SHAPE[0]), r.uniform(0.05, 1.2))
                          for r in [np.random.default_rng(seed)] for _ in range(200)]
    stars = field(1)
    base = write(tmp_path / "L.fits", star_field(stars))
    same = write(tmp_path / "G.fits", star_field([(x + 5, y - 3, f) for x, y, f in stars], seed=3))
    other = write(tmp_path / "Ha.fits", star_field(field(99), seed=4))
    result = run_job(request(tmp_path, {"source_id": "L", "master": base, "product_id": "r-L"},
                             [{"source_id": "Ha", "master": other, "product_id": "r-Ha"}, {"source_id": "G", "master": same}]))
    assert result["status"] == "succeeded" and result["result"]["failed"] == ["Ha"] and result["result"]["aligned"] == 1
    manifest = json.loads((tmp_path / "out/alignment_manifest.json").read_text())
    states = {row["source_id"]: (row["state"], row["product_id"]) for row in manifest["masters"]}
    assert states == {"Ha": ("failed", "r-Ha"), "G": ("aligned", None)} and manifest["base"]["product_id"] == "r-L"


def _busy(path):
    return PermissionError(13, "Access is denied", str(path), 5)


def _one_stage(request, output, progress):
    progress("detect:L", {"stars": 1})
    return {"aligned": 0}


def _request(tmp_path):
    return {"output_dir": str(tmp_path / "job"), "processing": {"mode": alignment.MODE}}


def test_busy_progress_write_leaves_the_job_running_and_the_final_record_complete(tmp_path, monkeypatch):
    real = alignment._atomic_json
    calls = []

    def writer(path, value):
        calls.append(path.name)
        if len(calls) == 2:
            raise _busy(path)
        real(path, value)
    monkeypatch.setattr(alignment, "_atomic_json", writer)
    monkeypatch.setattr(alignment, "align", _one_stage)
    assert alignment.run_job(_request(tmp_path))["status"] == "succeeded"
    stored = json.loads((tmp_path / "job/job.json").read_text(encoding="utf-8"))
    assert stored["status"] == "succeeded" and [s["stage"] for s in stored["stages"]] == ["detect:L"]


def test_other_progress_write_errors_still_fail_the_job(tmp_path, monkeypatch):
    real = alignment._atomic_json
    calls = []

    def writer(path, value):
        calls.append(path.name)
        if len(calls) == 2:
            raise OSError(28, "No space left on device")
        real(path, value)
    monkeypatch.setattr(alignment, "_atomic_json", writer)
    monkeypatch.setattr(alignment, "align", _one_stage)
    result = alignment.run_job(_request(tmp_path))
    assert result["status"] == "failed" and result["error"]["code"] == "OSError"


def test_final_record_waits_for_a_busy_file(tmp_path, monkeypatch):
    real = alignment._atomic_json
    failures = iter([True, True, False])
    done = []

    def writer(path, value):
        if value.get("completed_at") and next(failures):
            raise _busy(path)
        done.append(value["status"])
        real(path, value)
    monkeypatch.setattr(alignment, "_atomic_json", writer)
    monkeypatch.setattr(alignment, "align", _one_stage)
    monkeypatch.setattr(alignment.time, "sleep", lambda seconds: None)
    assert alignment.run_job(_request(tmp_path))["status"] == "succeeded"
    assert done[-1] == "succeeded"
    assert json.loads((tmp_path / "job/job.json").read_text(encoding="utf-8"))["status"] == "succeeded"


def test_final_record_gives_up_only_after_the_wait(tmp_path, monkeypatch):
    real = alignment._atomic_json

    def writer(path, value):
        if value.get("completed_at"):
            raise _busy(path)
        real(path, value)
    monkeypatch.setattr(alignment, "_atomic_json", writer)
    monkeypatch.setattr(alignment, "align", _one_stage)
    monkeypatch.setattr(alignment, "PUBLISH_BUSY_SECONDS", 0)
    with pytest.raises(PermissionError):
        alignment.run_job(_request(tmp_path))


@pytest.mark.skipif(os.name != "nt", reason="replace is only denied by open readers on Windows")
def test_job_survives_a_process_that_keeps_reading_job_json(tmp_path, monkeypatch):
    path = tmp_path / "job/job.json"
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            try:
                with open(path, "rb") as stream:
                    stream.read()
            except OSError:
                time.sleep(0.0005)

    def many(request, output, progress):
        for index in range(20):
            progress(f"detect:{index}", {"stars": index})
        return {"aligned": 0}
    monkeypatch.setattr(alignment, "align", many)
    threads = [threading.Thread(target=reader, daemon=True) for _ in range(2)]
    for thread in threads:
        thread.start()
    try:
        assert alignment.run_job(_request(tmp_path))["status"] == "succeeded"
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "succeeded"
