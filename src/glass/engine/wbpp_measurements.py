"""Import native WBPP measurements without replacing PSF estimates with proxies.

These helpers consume native results and independently implement the published
PSF weight equations and WBPP reference ranking rules. They do not implement the
SubframeSelector star detector/PSF fitter or certify whole-pipeline equivalence.
"""
from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any
import xml.etree.ElementTree as ET


_DESCRIPTOR_FIELDS = (
    "FWHM", "eccentricity", "numberOfStars", "PSFSignalWeight", "PSFSNR",
    "SNR", "median", "mad", "Mstar",
)
_UNITS = {
    "FWHM": "pixel", "eccentricity": "dimensionless", "numberOfStars": "count",
    "PSFSignalWeight": "dimensionless", "PSFSNR": "dimensionless",
    "SNR": "dimensionless", "median": "normalized_sample", "mad": "normalized_sample",
    "Mstar": "normalized_sample", "noise": "normalized_sample",
}
_PSF_PROPERTIES = (
    "PCL:Signal:PSFTotalFlux", "PCL:Signal:PSFTotalMeanFlux", "PCL:Noise:MStar",
    "PCL:Noise:NStar", "PCL:Noise:Sigmas",
)


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _bindings(paths: Mapping[str, str | Path]) -> list[tuple[str, Path]]:
    if not isinstance(paths, Mapping) or not paths:
        raise ValueError("Explicit nonempty source-ID to native-path mapping is required")
    rows = []
    seen = set()
    for source_id, path in paths.items():
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("Source IDs must be nonempty strings")
        if not isinstance(path, (str, Path)) or not str(path):
            raise ValueError(f"Invalid native path for {source_id}")
        path = Path(path)
        canonical = str(path.resolve()).casefold()
        if canonical in seen:
            raise ValueError("Two source IDs cannot identify the same native file")
        seen.add(canonical)
        rows.append((source_id, path))
    return rows


def import_wbpp_measurements(
    cache_path: str | Path,
    measured_paths: Mapping[str, str | Path],
    *,
    cache_key: str | None = None,
) -> dict:
    """Read full-precision descriptors from a WBPP ``cache_v3`` JSON snapshot.

    ``measured_paths`` must explicitly bind caller source IDs to the calibrated
    files actually measured. No basename guesses or rounded console values are
    used. More than one matching cache configuration requires ``cache_key``.
    The caller must preserve the cache and corresponding calibrated input files;
    a descriptor import alone does not prove that current pixels match the cache.
    """
    bindings = _bindings(measured_paths)
    path = Path(cache_path)
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    if data.get("__schemaVersion") != "cache_v3" or not isinstance(data.get("cache"), dict):
        raise ValueError("Expected a WBPP cache_v3 JSON cache")
    cache = data["cache"]
    wanted = {str(p).replace("\\", "/") for _, p in bindings}
    candidates = []
    for key, table in cache.items():
        if cache_key is not None and key != cache_key:
            continue
        if isinstance(table, dict) and wanted.issubset(table):
            candidates.append((key, table))
    if len(candidates) != 1:
        raise ValueError("Expected one complete measurement cache; specify its exact cache_key")
    key, table = candidates[0]
    rows = []
    for source_id, measured_path in bindings:
        native_path = str(measured_path).replace("\\", "/")
        descriptor = table[native_path]
        if not isinstance(descriptor, dict) or descriptor.get("filePath") != native_path:
            raise ValueError(f"Measurement path mismatch for {source_id}")
        if not isinstance(descriptor.get("failed"), bool):
            raise ValueError(f"Missing native failure status for {source_id}")
        if descriptor["failed"]:
            raise ValueError(f"Native measurement failed for {source_id}")
        metrics = {field: _number(descriptor.get(field), field) for field in _DESCRIPTOR_FIELDS}
        metrics["noise"] = _number(descriptor.get("noise"), "noise")
        stars = metrics["numberOfStars"]
        if stars <= 0 or not stars.is_integer():
            raise ValueError(f"Invalid native star count for {source_id}")
        metrics["numberOfStars"] = int(stars)
        rejected = descriptor.get("rejected", False)
        if not isinstance(rejected, bool):
            raise ValueError(f"Invalid native rejection status for {source_id}")
        rows.append({"source_id": source_id, "measured_path": native_path,
                     "metrics": metrics, "native_rejected": rejected,
                     "cached_file_mtime": cache.get(f"LMD_{key}{native_path}")})
    return {"schema_version": 1, "kind": "wbpp_subframe_measurements",
            "origin": "native_SubframeSelector_cache", "measurement_stage": "calibrated",
            "units": dict(_UNITS), "rows": rows,
            "source": {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
                       "cache_key": key, "cache_schema": "cache_v3"},
            "pixel_identity_verified": False, "native_measurement_algorithm_implemented": False}


def _eligible(document: dict, eligible_ids: Sequence[str]) -> list[dict]:
    if document.get("kind") != "wbpp_subframe_measurements":
        raise ValueError("Expected native WBPP measurements")
    rows = document.get("rows", [])
    by_id = {row["source_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate source IDs in measurements")
    if isinstance(eligible_ids, str) or not eligible_ids or len(set(eligible_ids)) != len(eligible_ids):
        raise ValueError("Explicit ordered unique eligible source IDs are required")
    if any(source_id not in by_id for source_id in eligible_ids):
        raise ValueError("Eligible source ID has no native measurement")
    selected = [by_id[source_id] for source_id in eligible_ids]
    if any(row.get("native_rejected") for row in selected):
        raise ValueError("Eligible IDs include a natively rejected frame")
    return selected


def select_registration_reference(
    document: dict, eligible_ids: Sequence[str], binning_by_id: Mapping[str, int]
) -> str:
    """WBPP automatic rule: highest star count at lowest binning; stable ties.

    A manually configured WBPP reference must instead be passed through by the
    caller; this function intentionally implements only the automatic rule.
    """
    rows = _eligible(document, eligible_ids)
    bins = {}
    for row in rows:
        source_id = row["source_id"]
        value = binning_by_id.get(source_id)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Missing positive integer binning for {source_id}")
        bins[source_id] = value
    minimum = min(bins.values())
    rows = [row for row in rows if bins[row["source_id"]] == minimum]
    return max(rows, key=lambda row: _number(row["metrics"]["numberOfStars"], "numberOfStars"))[
        "source_id"
    ]


def select_ln_reference(
    document: dict,
    eligible_ids: Sequence[str],
    *,
    metric: str = "PSFSignalWeight",
    integrate: bool = True,
    max_integrated_frames: int = 20,
) -> dict:
    """Rank only active registered frames, then choose WBPP's reference subset.

    Registration failures must be removed by the caller using actual registration
    outcomes. A high PSF weight alone does not prove registration succeeded.
    """
    directions = {"PSFSignalWeight": True, "PSFSNR": True, "Mstar": False,
                  "median": False, "numberOfStars": True}
    if metric not in directions:
        raise ValueError("Unsupported native LN reference metric")
    if not isinstance(integrate, bool):
        raise ValueError("integrate must be boolean")
    if (isinstance(max_integrated_frames, bool) or not isinstance(max_integrated_frames, int)
            or max_integrated_frames < 3):
        raise ValueError("max_integrated_frames must be an integer >= 3")
    rows = _eligible(document, eligible_ids)
    ranked = sorted(rows, key=lambda row: _number(row["metrics"][metric], metric),
                    reverse=directions[metric])
    count = max(3, min(max_integrated_frames, len(rows) // 3)) if integrate and len(rows) >= 3 else 1
    ids = [row["source_id"] for row in ranked]
    return {"metric": metric, "ranked_source_ids": ids, "reference_source_ids": ids[:count],
            "best_source_id": ids[0], "reference_count": count}


def psf_signal_weight(
    total_flux: float, total_mean_flux: float, mstar: float, nstar: float, sigma_noise: float = 0
) -> float:
    """Published PCL PSFSignalEstimator PSFSW equation, normalized sample units."""
    total_flux = _number(total_flux, "total_flux")
    total_mean_flux = _number(total_mean_flux, "total_mean_flux")
    mstar = _number(mstar, "mstar")
    nstar = _number(nstar, "nstar")
    sigma = _number(sigma_noise, "sigma_noise")
    if sigma <= 0:
        sigma = nstar
    if min(total_flux, total_mean_flux) < 0 or mstar <= 0 or sigma <= 0:
        raise ValueError("PSF signal weight requires nonnegative flux and positive background/noise")
    return _number((5.326e-6 * total_flux * total_mean_flux) / (9.0e6 * sigma * mstar),
                   "PSFSignalWeight")


def _xisf_psf_metadata(path: Path) -> tuple[dict[str, list[float]], str]:
    with path.open("rb") as stream:
        signature = stream.read(16)
        if len(signature) != 16 or signature[:8] != b"XISF0100":
            raise ValueError(f"Expected binary XISF 1.0: {path}")
        length, reserved = struct.unpack("<II", signature[8:])
        if reserved or length < 1 or length > 16 * 1024 * 1024:
            raise ValueError("Unsupported XISF header length or reserved bytes")
        raw = stream.read(length)
    if len(raw) != length or b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise ValueError("Invalid XISF XML header")
    root = ET.fromstring(raw)
    images = [element for element in root if element.tag.rsplit("}", 1)[-1] == "Image"]
    if len(images) != 1:
        raise ValueError("Expected exactly one XISF image")
    try:
        channels = int(images[0].attrib["geometry"].split(":")[2])
    except (KeyError, IndexError, ValueError):
        raise ValueError("Invalid XISF image geometry") from None
    props = {}
    for element in images[0]:
        if element.tag.rsplit("}", 1)[-1] != "Property":
            continue
        key = element.attrib.get("id")
        if key not in _PSF_PROPERTIES:
            continue
        if key in props:
            raise ValueError(f"Duplicate native property: {key}")
        if (element.attrib.get("type") != "F64Vector"
                or element.attrib.get("location") != "inline:base64"
                or element.attrib.get("compression")
                or element.attrib.get("byteOrder", "little") != "little"):
            raise ValueError(f"Unsupported native property encoding: {key}")
        if element.attrib.get("length") != str(channels) or channels < 1:
            raise ValueError(f"Native property channel count mismatch: {key}")
        try:
            block = base64.b64decode("".join((element.text or "").split()), validate=True)
            values = list(struct.unpack(f"<{channels}d", block))
        except (ValueError, struct.error):
            raise ValueError(f"Invalid native property payload: {key}") from None
        props[key] = [_number(value, key) for value in values]
    if set(props) != set(_PSF_PROPERTIES):
        raise ValueError("Required native PSF/noise properties are missing; FITS keyword rounding refused")
    return props, hashlib.sha256(raw).hexdigest()


def integration_weights_from_xisf(image_paths: Mapping[str, str | Path]) -> dict:
    """Compute native PSFSW weights from exact XISF properties, per channel.

    Bind only the actual ImageIntegration image table, in its execution order.
    Directory globs can include failed or stale registered files. Float64 inline
    native properties are required; rounded FITS keywords/logs are never used.
    Existing metadata is consumed as ImageIntegration did when it reused these
    estimates, rather than measuring resampled images again.
    """
    rows = []
    channel_count = None
    for source_id, path in _bindings(image_paths):
        props, digest = _xisf_psf_metadata(path)
        count = len(props["PCL:Noise:Sigmas"])
        if channel_count is not None and count != channel_count:
            raise ValueError("ImageIntegration channel counts differ")
        channel_count = count
        values = [psf_signal_weight(
            props["PCL:Signal:PSFTotalFlux"][channel],
            props["PCL:Signal:PSFTotalMeanFlux"][channel],
            props["PCL:Noise:MStar"][channel], props["PCL:Noise:NStar"][channel],
            props["PCL:Noise:Sigmas"][channel]) for channel in range(count)]
        rows.append({"source_id": source_id, "image_path": str(path.resolve()),
                     "xisf_header_sha256": digest, "native_properties": props,
                     "psf_signal_weight": values})
    maxima = [max(row["psf_signal_weight"][channel] for row in rows)
              for channel in range(channel_count or 0)]
    if not maxima or min(maxima) <= 0:
        raise ValueError("No positive PSF signal weight in an integration channel")
    for row in rows:
        row["normalized_weight"] = [value / maximum
                                    for value, maximum in zip(row["psf_signal_weight"], maxima)]
    return {"schema_version": 1, "kind": "wbpp_integration_weights", "rows": rows,
            "weight_mode": "PSFSignalWeight", "normalization": "maximum_per_channel",
            "channels": channel_count, "max_psf_signal_weight": maxima,
            "origin": "native_XISF_Float64_properties", "pixel_identity_verified": False,
            "formula_source": "PCL PSFSignalEstimator.h:261 (2026-09-27)"}
