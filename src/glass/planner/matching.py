from __future__ import annotations

from glass.models import FrameGroup, FrameRecord
from glass.planner.grouping import LEGACY_GROUPING_PROFILE, WBPP_GROUPING_PROFILE


def _same_shape(frame: FrameRecord, group: FrameGroup) -> bool:
    return (frame.width, frame.height) == group.shape


def _same_sensor(frame: FrameRecord, group: FrameGroup) -> bool:
    return (
        frame.gain == group.gain
        and frame.offset == group.offset
        and (frame.binning_x, frame.binning_y) == group.binning
        and _same_shape(frame, group)
    )


def find_bias_group(light: FrameRecord, groups: list[FrameGroup]) -> FrameGroup | None:
    candidates = [g for g in groups if g.group_type == "bias" and _same_sensor(light, g)]
    return candidates[0] if candidates else None


def find_dark_group(
    light: FrameRecord,
    groups: list[FrameGroup],
    *,
    grouping_profile: str = LEGACY_GROUPING_PROFILE,
) -> FrameGroup | None:
    candidates = [g for g in groups if g.group_type == "dark" and _same_sensor(light, g)]
    if grouping_profile == WBPP_GROUPING_PROFILE:
        # The no-keyword WBPP path uses nearest exposure; ties retain group order.
        known = [group for group in candidates if group.exposure_s is not None]
        if light.exposure_s is None or light.exposure_s <= 0:
            return max(known, key=lambda group: group.exposure_s, default=None)
        return min(
            known,
            key=lambda group: abs(group.exposure_s - light.exposure_s),  # type: ignore[operator]
            default=None,
        )
    if grouping_profile != LEGACY_GROUPING_PROFILE:
        raise ValueError(f"unsupported grouping_profile: {grouping_profile!r}")
    exact = [g for g in candidates if g.exposure_s == light.exposure_s]
    return (exact or candidates or [None])[0]


def find_flat_group(light: FrameRecord, groups: list[FrameGroup]) -> FrameGroup | None:
    candidates = [
        g
        for g in groups
        if g.group_type == "flat"
        and g.filter == light.filter
        and g.gain == light.gain
        and g.offset == light.offset
        and g.binning == (light.binning_x, light.binning_y)
        and g.shape == (light.width, light.height)
    ]
    return candidates[0] if candidates else None
