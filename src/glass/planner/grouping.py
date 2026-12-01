from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Mapping

from glass.models import FrameGroup, FrameRecord


def _stable_group_id(parts: tuple[object, ...]) -> str:
    digest = hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:10]
    return f"G{digest}"


LEGACY_GROUPING_PROFILE = "mono-fits-v1"
WBPP_GROUPING_PROFILE = "wbpp-3.1.2"


def group_frames(
    frames: list[FrameRecord],
    *,
    grouping_profile: str = LEGACY_GROUPING_PROFILE,
    dark_exposure_tolerance_s: float | None = None,
    light_exposure_tolerance_s: float | None = None,
    grouping_keywords: tuple[str, ...] = (),
    keyword_values: Mapping[str, Mapping[str, str]] | None = None,
    partitions: Mapping[str, tuple] | None = None,
    match_geometry: bool = True,
) -> list[FrameGroup]:
    """Group input frames, retaining the historical policy unless explicitly selected.

    The WBPP profile can compare the resolved keyword values for a processing
    phase. Registration can also bring different POST input geometries onto
    a common canvas.
    """
    if grouping_profile == WBPP_GROUPING_PROFILE:
        if grouping_keywords and keyword_values is None:
            raise ValueError("wbpp-3.1.2 grouping does not support custom grouping keywords")
        dark_tolerance = _exposure_tolerance(dark_exposure_tolerance_s, default=10.0)
        light_tolerance = _exposure_tolerance(light_exposure_tolerance_s, default=2.0)
        return _group_wbpp_frames(frames, dark_tolerance, light_tolerance, keyword_values or {},
                                  partitions or {}, match_geometry)
    if grouping_profile != LEGACY_GROUPING_PROFILE:
        raise ValueError(f"unsupported grouping_profile: {grouping_profile!r}")
    if (
        dark_exposure_tolerance_s is not None
        or light_exposure_tolerance_s is not None
        or grouping_keywords
        or keyword_values is not None
        or partitions is not None
        or not match_geometry
    ):
        raise ValueError("grouping options require grouping_profile='wbpp-3.1.2'")
    return _group_legacy_frames(frames)


def _group_legacy_frames(frames: list[FrameRecord]) -> list[FrameGroup]:
    buckets: dict[tuple[object, ...], list[FrameRecord]] = defaultdict(list)
    for frame in frames:
        if frame.frame_type == "unknown":
            continue
        key = (
            frame.frame_type,
            frame.filter if frame.frame_type in {"flat", "light"} else None,
            frame.exposure_s if frame.frame_type in {"dark", "light"} else None,
            frame.gain,
            frame.offset,
            frame.temperature_c,
            frame.binning_x,
            frame.binning_y,
            frame.width,
            frame.height,
        )
        buckets[key].append(frame)
    groups: list[FrameGroup] = []
    for key, bucket in sorted(buckets.items(), key=lambda item: str(item[0])):
        group_type, filt, exposure, gain, offset, temp, bin_x, bin_y, width, height = key
        groups.append(
            FrameGroup(
                group_id=_stable_group_id(key),
                group_type=str(group_type),
                filter=filt if filt is None else str(filt),
                exposure_s=exposure if isinstance(exposure, (float, int)) or exposure is None else None,
                gain=gain if isinstance(gain, (float, int)) or gain is None else None,
                offset=offset if isinstance(offset, (float, int)) or offset is None else None,
                temperature_c=temp if isinstance(temp, (float, int)) or temp is None else None,
                binning=(bin_x, bin_y),  # type: ignore[arg-type]
                shape=(width, height),  # type: ignore[arg-type]
                frames=[frame.id for frame in bucket],
            )
        )
    return groups


def _exposure_tolerance(value: float | None, *, default: float) -> float:
    tolerance = default if value is None else value
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (float, int))
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("exposure grouping tolerances must be finite nonnegative seconds")
    return float(tolerance)


def _validate_wbpp_frames(frames: list[FrameRecord]) -> None:
    # Camera aliases and gain/offset are retained on each input frame.
    # They are not global WBPP grouping keywords; do not reject the supplied
    # calibration vector before the normal PRE grouping rules run.
    if len({frame.id for frame in frames}) != len(frames):
        raise ValueError("wbpp-3.1.2 grouping requires unique frame IDs")
    for frame in frames:
        if frame.frame_type not in {"bias", "dark", "flat", "light"}:
            raise ValueError(f"wbpp-3.1.2 grouping: unsupported frame type for {frame.id}")
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in (frame.width, frame.height, frame.binning_x, frame.binning_y)
        ):
            raise ValueError(f"wbpp-3.1.2 grouping requires shape and binning for {frame.id}")
        if frame.binning_x != frame.binning_y:
            raise ValueError(f"wbpp-3.1.2 grouping does not support asymmetric binning: {frame.id}")
        if frame.frame_type != "bias" and (
            frame.exposure_s is None
            or not math.isfinite(frame.exposure_s)
            or frame.exposure_s <= 0
        ):
            raise ValueError(f"wbpp-3.1.2 grouping requires positive exposure for {frame.id}")
        if (any(frame.header_summary.get(key) for key in ("BAYERPAT", "CFAPATTERN"))
                and "cfa_pattern" not in frame.header_summary):
            raise ValueError(f"wbpp-3.1.2 grouping supports monochrome frames only: {frame.id}")
        if frame.header_summary.get("NAXIS3", 1) != 1:
            raise ValueError(f"wbpp-3.1.2 grouping supports single-channel frames only: {frame.id}")


def _group_wbpp_frames(
    frames: list[FrameRecord], dark_tolerance: float, light_tolerance: float,
    keyword_values: Mapping[str, Mapping[str, str]], partitions: Mapping[str, tuple], match_geometry: bool,
) -> list[FrameGroup]:
    _validate_wbpp_frames(frames)
    buckets: list[list[FrameRecord]] = []
    for frame in frames:
        candidates: list[list[FrameRecord]] = []
        for bucket in buckets:
            first = bucket[0]
            if (
                first.frame_type != frame.frame_type
                or match_geometry and (first.width, first.height) != (frame.width, frame.height)
                or (first.binning_x, first.binning_y) != (frame.binning_x, frame.binning_y)
                or keyword_values.get(first.id, {}) != keyword_values.get(frame.id, {})
                or partitions.get(first.id) != partitions.get(frame.id)
            ):
                continue
            if frame.frame_type in {"flat", "light"} and first.filter != frame.filter:
                continue
            if frame.frame_type in {"dark", "light"}:
                tolerance = max(0.01, dark_tolerance) if frame.frame_type == "dark" else light_tolerance
                if abs(first.exposure_s - frame.exposure_s) > tolerance:  # type: ignore[operator]
                    continue
            candidates.append(bucket)
        if candidates:
            # WBPP keeps the first frame's nominal exposure. Overlapping candidate
            # groups choose the nearest nominal exposure, with insertion-order ties.
            target = min(
                candidates,
                key=lambda bucket: abs((bucket[0].exposure_s or 0) - (frame.exposure_s or 0)),
            )
            target.append(frame)
        else:
            buckets.append([frame])

    groups: list[FrameGroup] = []
    for bucket in buckets:
        first = bucket[0]
        temperatures = {frame.temperature_c for frame in bucket}
        filt = first.filter if first.frame_type in {"flat", "light"} else None
        exposure = 0.0 if first.frame_type == "bias" else first.exposure_s
        key = (
            WBPP_GROUPING_PROFILE, first.frame_type, filt, exposure, first.camera,
            first.gain, first.offset, first.binning_x, first.binning_y, first.width, first.height,
        )
        keywords = keyword_values.get(first.id, {})
        if keywords:
            key += (tuple(sorted(keywords.items())),)
        if first.id in partitions:
            key += (partitions[first.id],)
        warnings = ["grouping_profile=wbpp-3.1.2; raw monochrome PRE groups; no custom keywords"]
        if keyword_values or not match_geometry:
            warnings = ["grouping_profile=wbpp-3.1.2"]
        if len(temperatures) > 1:
            warnings.append("temperature readings merged: temperature is not a grouping key")
        groups.append(
            FrameGroup(
                group_id=_stable_group_id(key),
                group_type=first.frame_type,
                filter=filt,
                exposure_s=exposure,
                gain=first.gain,
                offset=first.offset,
                temperature_c=first.temperature_c if len(temperatures) == 1 else None,
                binning=(first.binning_x, first.binning_y),
                shape=(first.width, first.height),
                frames=[frame.id for frame in bucket],
                warnings=warnings,
            )
        )
    return groups
