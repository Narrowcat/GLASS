"""Align finished channel masters of one field onto a base master (StarAlignment on masters).

Channels are registered and integrated separately, each on its own reference, so
LocalNormalization never sees another channel's composition. This job then aligns
every channel master (and its drizzle master) to one base master with the same
StarAlignment port used for frames: star detection, pentagon descriptor matching
and the WBPP pixel interpolation. The base itself is not resampled.

Request:
  {"api_version": "1", "output_dir": ..., "wbpp_parameters": {...},
   "processing": {"mode": "align_masters", "identity": {"target": ..., "field": ...},
                  "base": {"source_id": "L", "master": {"path", "sha256"}, "drizzle": {"path", "sha256"}?},
                  "masters": [{"source_id": "R", "master": {...}, "drizzle": {...}?}, ...]}}
Optional product_id on base and masters is echoed into the manifest. A master that cannot be matched
fails alone (state "failed" with the error); the others are still aligned and the job succeeds.
Writes output_dir/aligned/<source_id>_masterLight.fits (and _drizzle), alignment_manifest.json and job.json.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
import traceback
import uuid
from pathlib import Path

import numpy as np

from glass.api import _atomic_text_chunks, _windows_file_busy

MODE = "align_masters"
PUBLISH_BUSY_SECONDS = 300
SCHEMA = "glass-master-alignment-v1"
DETECTOR = {"structureLayers": "structure_layers", "hotPixelFilterRadius": "hot_pixel_filter_radius",
            "noiseReductionFilterRadius": "noise_reduction_filter_radius", "minStructureSize": "min_structure_size",
            "sensitivity": "sensitivity", "peakResponse": "peak_response", "brightThreshold": "bright_threshold",
            "maxStarDistortion": "max_distortion", "allowClusteredSources": "allow_clustered_sources"}


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_json(path, value):
    _atomic_text_chunks(Path(path), (json.dumps(value, indent=1, ensure_ascii=False),))


def _publish(path, value):
    """Write a document the job cannot go without. On Windows any process reading the old
    file makes the replace fail with WinError 5, so keep trying while it stays busy."""
    deadline = time.monotonic() + PUBLISH_BUSY_SECONDS
    while True:
        try:
            return _atomic_json(path, value)
        except OSError as error:
            if not _windows_file_busy(error) or time.monotonic() >= deadline:
                raise
            time.sleep(1)


def _read(item):
    from astropy.io import fits
    path = Path(item["path"])
    if _sha(path) != item["sha256"]:
        raise ValueError(f"Master changed since the request was written: {path}")
    with fits.open(path, memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        header = hdul[0].header.copy()
    if data.ndim != 2:
        raise ValueError(f"Only monochrome masters can be aligned: {path} has shape {data.shape}")
    return np.ascontiguousarray(data), header


def _write(path, data, header, base_id, matrix):
    from astropy.io import fits
    header = header.copy()
    for key in ("NAXIS1", "NAXIS2"):
        header.pop(key, None)
    header["GLASSALN"] = (str(base_id), "Aligned onto this channel master")
    header["HISTORY"] = "GLASS master alignment, homography base->source " + json.dumps(np.asarray(matrix).round(9).tolist())
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32), header=header).writeto(path)


def _parameters(request):
    from glass.wbpp_independent_contract import _DEFAULTS
    return {**_DEFAULTS, **(request.get("wbpp_parameters") or {})}


def _detection_view(image):
    # The detector takes normalized samples; integrated masters can stray slightly outside [0,1].
    return np.ascontiguousarray(np.clip(np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0), dtype=np.float32)


def _scale(source_shape, master_shape):
    sy, sx = source_shape[0] / master_shape[0], source_shape[1] / master_shape[1]
    return np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]])


def align(request, output, progress):
    from glass.engine.wbpp_star_detector import StarDetectorOptions, detect_stars_gpu
    from glass.engine import wbpp_registration_gpu as registration, wbpp_warp_gpu as warp
    params = _parameters(request)
    processing = request["processing"]
    options = StarDetectorOptions(**{target: params[name] for name, target in DETECTOR.items()})
    settings = registration.RegistrationSettings(max_stars=params["maxStars"],
        rigid_transformations=params.get("rigidTransformations", False),
        use_triangles=params.get("useTriangleSimilarity", False), distortion_correction=False)
    interpolation, clamping = params.get("pixelInterpolation", 4), params["clampingThreshold"]
    base = processing["base"]
    base_master, _ = _read(base["master"])
    base_catalog = detect_stars_gpu(_detection_view(base_master), options=options)
    progress("detect:" + base["source_id"], {"stars": int(len(base_catalog["xy"]))})
    base_shapes = {"master": base_master.shape}
    if base.get("drizzle"):
        base_shapes["drizzle"] = _read(base["drizzle"])[0].shape
    (output / "aligned").mkdir()
    rows = []
    for item in processing["masters"]:
        source_id = item["source_id"]
        master, header = _read(item["master"])
        catalog = detect_stars_gpu(_detection_view(master), options=options)
        try:
            solution = registration.match_catalogs(base_catalog["xy"], catalog["xy"], settings=settings)
        except registration.RegistrationError as error:
            # One channel that cannot be matched (too few stars in a narrowband master) fails alone.
            rows.append({"source_id": source_id, "product_id": item.get("product_id"), "state": "failed",
                         "stars": int(len(catalog["xy"])), "error": {"code": type(error).__name__, "message": str(error)}, "outputs": {}})
            progress("align:" + source_id, {"state": "failed", "error": str(error)})
            continue
        matrix = np.asarray(solution["matrix"], dtype=np.float64)
        summary = (solution.get("audit") or {}).get("summary")
        row = {"source_id": source_id, "product_id": item.get("product_id"), "state": "aligned",
               "stars": int(len(catalog["xy"])), "matrix": matrix.tolist(), "match": summary, "outputs": {}}
        for kind in ("master", "drizzle"):
            if not item.get(kind):
                continue
            image, image_header = (master, header) if kind == "master" else _read(item[kind])
            target_shape = base_shapes.get(kind) or base_shapes["master"]
            # Drizzle masters may use another scale than the master; carry the master-space homography over.
            m = _scale(image.shape, master.shape) @ matrix @ np.linalg.inv(_scale(target_shape, base_master.shape))
            result = warp.warp(image, m, reference_shape=target_shape, clamping_threshold=clamping,
                               pixel_interpolation=interpolation)
            path = output / "aligned" / f"{source_id}_{'masterLight' if kind == 'master' else 'masterLight_drizzle'}.fits"
            _write(path, result.pixels, image_header, base["source_id"], m)
            valid = np.asarray(result.valid)
            row["outputs"][kind] = {"path": str(path), "sha256": _sha(path), "shape": list(target_shape),
                                    "input": item[kind], "homography_base_to_source": m.tolist(),
                                    "valid_fraction": round(float(valid.mean()), 6), "warp": result.audit}
        progress("align:" + source_id, {k: row[k] for k in ("stars", "match")})
        rows.append(row)
    manifest = {"schema": SCHEMA, "identity": processing.get("identity"), "base": {"source_id": base["source_id"],
                "product_id": base.get("product_id"), "master": base["master"], "drizzle": base.get("drizzle"),
                "shapes": {k: list(v) for k, v in base_shapes.items()}, "stars": int(len(base_catalog["xy"]))},
                "masters": rows, "parameters": {"pixelInterpolation": interpolation, "clampingThreshold": clamping,
                "maxStars": params["maxStars"], "detector": {name: params[name] for name in DETECTOR}}}
    path = output / "alignment_manifest.json"
    _atomic_json(path, manifest)
    return {"alignment_manifest": {"path": str(path), "sha256": _sha(path), "schema": SCHEMA}, "aligned": sum(1 for r in rows if r["state"] == "aligned"), "failed": [r["source_id"] for r in rows if r["state"] == "failed"]}


def run_job(request):
    output = Path(request["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if any(p for p in output.iterdir()):
        raise ValueError("Output directory must be empty")
    job = {"api_version": "1", "profile": SCHEMA, "job_id": str(uuid.uuid4()), "created_at": _now(),
           "status": "running", "output_dir": str(output), "stages": [], "result": None, "error": None}
    _publish(output / "job.json", job)

    def progress(stage, detail):
        job["stages"].append({"stage": stage, "status": "succeeded", "time": _now(), "detail": detail})
        try:
            _atomic_json(output / "job.json", job)
        except OSError as error:
            # A progress snapshot is not worth a failed job; the next write carries this stage too.
            if not _windows_file_busy(error):
                raise
    try:
        if (request.get("processing") or {}).get("mode") != MODE:
            raise ValueError("Not an align_masters request")
        job["result"] = align(request, output, progress)
        job["status"] = "succeeded"
    except Exception as error:
        job.update(status="failed", error={"code": type(error).__name__, "message": str(error)[-2000:],
                                           "traceback": traceback.format_exc()[-4000:]})
    job["completed_at"] = _now()
    _publish(output / "job.json", job)
    return {"status": job["status"], "result": job["result"], "error": job["error"]}
