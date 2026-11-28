from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest

from glass.models import FrameRecord, to_jsonable
from glass.planner.grouping import group_frames
from glass.planner.matching import find_dark_group
from glass.planner.plan_builder import build_processing_plan


PROFILE = "wbpp-3.1.2"


def frame(frame_id, frame_type, exposure=600.0, **overrides):
    values = dict(
        id=frame_id,
        path=f"{frame_id}.fits",
        file_format="fits",
        frame_type=frame_type,
        filter="H",
        exposure_s=exposure,
        camera="QHY600M",
        gain=56.0,
        offset=12.0,
        temperature_c=-20.0,
        width=9600,
        height=6422,
        binning_x=1,
        binning_y=1,
    )
    values.update(overrides)
    return FrameRecord(**values)


def plan_for(frames, **kwargs):
    return build_processing_plan({"frames": to_jsonable(frames)}, "manifest.json", **kwargs)


def used_ids(plan, field):
    selected_groups = {getattr(light, field) for light in plan.light_plans}
    return {
        frame_id
        for group in plan.groups
        if group.group_id in selected_groups
        for frame_id in group.frames
    }


def benchmark_metadata_frames():
    # Observed calibration temperature populations from the 2026-10-08 real run.
    populations = {
        "bias": [(-19.9, 3), (-19.8, 3), (-19.7, 3), (-19.6, 5), (-19.5, 6)],
        "dark": [(-19.9, 11), (-20.0, 9)],
        "flat": [(-20.0, 4), (-20.1, 15), (-20.2, 1)],
        "light": [(-19.9, 130), (-20.0, 70)],
    }
    exposures = {"bias": 0.000001, "dark": 600.0, "flat": 2.0625, "light": 600.0}
    frames = []
    for kind, population in populations.items():
        for temperature, count in population:
            for _ in range(count):
                frames.append(
                    frame(
                        f"F{len(frames) + 1:06d}",
                        kind,
                        exposures[kind],
                        temperature_c=temperature,
                        filter="S" if kind == "bias" else "H",
                    )
                )
    return frames


def test_temperature_fragmentation_regression_and_explicit_full_source_coverage():
    frames = benchmark_metadata_frames()
    original = to_jsonable(frames)
    legacy = plan_for(frames)
    explicit_legacy = plan_for(frames, grouping_profile="mono-fits-v1")
    assert legacy.groups == explicit_legacy.groups
    assert legacy.light_plans == explicit_legacy.light_plans
    fields = {
        "bias": "matching_bias_group",
        "dark": "matching_dark_group",
        "flat": "matching_flat_group",
    }
    assert {kind: len(used_ids(legacy, field)) for kind, field in fields.items()} == {
        "bias": 6,
        "dark": 11,
        "flat": 4,
    }
    # Pin historical IDs as well as counts: existing numerical/cache behavior is preserved.
    assert legacy.light_plans[0].matching_bias_group == "G4ed2155578"
    assert legacy.light_plans[0].matching_dark_group == "G59e41ba802"
    assert legacy.light_plans[0].matching_flat_group == "G4f1de65e6a"

    corrected = plan_for(frames, grouping_profile=PROFILE)
    assert corrected.executable
    assert Counter(group.group_type for group in corrected.groups) == {
        "bias": 1,
        "dark": 1,
        "flat": 1,
        "light": 1,
    }
    for kind, field in fields.items():
        assert used_ids(corrected, field) == {item.id for item in frames if item.frame_type == kind}
        assert len(used_ids(corrected, field)) == 20
    grouped_ids = [frame_id for group in corrected.groups for frame_id in group.frames]
    assert Counter(grouped_ids) == Counter(item.id for item in frames)
    assert len(corrected.light_plans) == 200
    assert all(group.temperature_c is None for group in corrected.groups)
    assert all(
        any("temperature readings merged" in warning for warning in group.warnings)
        for group in corrected.groups
    )
    assert any(
        "does not enable WBPP calibration algorithms" in warning
        for warning in corrected.global_warnings
    )
    assert to_jsonable(frames) == original


def test_wbpp_raw_grouping_rules_and_closest_overlapping_exposure_group():
    frames = [
        frame("B1", "bias", 0.0, filter="R"),
        frame("B2", "bias", 0.1, filter="B"),
        frame("D600", "dark", 600.0, filter="R"),
        frame("D618", "dark", 618.0, filter="B"),
        frame("D610", "dark", 610.0),
        frame("F1", "flat", 2.0),
        frame("F2", "flat", 9.0),
        frame("FR", "flat", 2.0, filter="R"),
        frame("L1", "light", 600.0),
        frame("L2", "light", 602.0),
        frame("L3", "light", 602.1),
        frame("LR", "light", 600.0, filter="R"),
    ]
    groups = group_frames(frames, grouping_profile=PROFILE)
    assert [group.frames for group in groups] == [
        ["B1", "B2"],
        ["D600"],
        ["D618", "D610"],
        ["F1", "F2"],
        ["FR"],
        ["L1", "L2"],
        ["L3"],
        ["LR"],
    ]
    assert groups[0].exposure_s == 0.0
    assert groups[2].exposure_s == 618.0  # nominal exposure is never averaged or moved
    assert groups[3].exposure_s == 2.0


def test_dark_and_light_tolerances_are_explicit_and_dark_has_minimum_precision():
    frames = [frame("D1", "dark", 1.0), frame("D2", "dark", 1.009), frame("D3", "dark", 1.011)]
    groups = group_frames(frames, grouping_profile=PROFILE, dark_exposure_tolerance_s=0)
    assert [group.frames for group in groups] == [["D1", "D2"], ["D3"]]
    lights = [frame("L1", "light", 600), frame("L2", "light", 601)]
    groups = group_frames(lights, grouping_profile=PROFILE, light_exposure_tolerance_s=0)
    assert len(groups) == 2


def test_geometry_and_binning_remain_hard_pre_grouping_and_matching_constraints():
    frames = [
        frame("D1", "dark"),
        frame("D2", "dark", width=4000),
        frame("D3", "dark", binning_x=2, binning_y=2),
        frame("F1", "flat"),
        frame("L1", "light", width=4000),
    ]
    plan = plan_for(frames, grouping_profile=PROFILE)
    assert len(plan.groups) == 5
    assert used_ids(plan, "matching_dark_group") == {"D2"}
    assert plan.light_plans[0].matching_flat_group is None
    assert not plan.executable


def test_wbpp_dark_matching_uses_nearest_exposure_and_pre_group_nominal_exposure():
    frames = [
        frame("B", "bias", 0),
        frame("D590", "dark", 590),
        frame("D612", "dark", 612),
        frame("F", "flat", 2),
        frame("L600", "light", 600),
        frame("L602", "light", 602),
    ]
    plan = plan_for(frames, grouping_profile=PROFILE)
    # Both lights are calibrated as the 600 s PRE group, even though D612 is nearer L602 alone.
    assert used_ids(plan, "matching_dark_group") == {"D590"}
    separated = plan_for(frames, grouping_profile=PROFILE, light_exposure_tolerance_s=0)
    groups = {group.group_id: group for group in separated.groups}
    assert [groups[light.matching_dark_group].frames for light in separated.light_plans] == [
        ["D590"],
        ["D612"],
    ]


def test_wbpp_nearest_dark_replaces_legacy_first_candidate_fallback():
    darks = [frame("D100", "dark", 100), frame("D590", "dark", 590)]
    light = frame("L600", "light", 600)
    legacy_groups = group_frames(darks)
    assert find_dark_group(light, legacy_groups).frames == ["D100"]
    groups = group_frames(darks, grouping_profile=PROFILE)
    assert find_dark_group(light, groups, grouping_profile=PROFILE).frames == ["D590"]
    assert find_dark_group(
        replace(light, exposure_s=None), groups, grouping_profile=PROFILE
    ).frames == ["D590"]


def test_nearest_dark_tie_preserves_manifest_group_order():
    groups = group_frames(
        [frame("D610", "dark", 610), frame("D590", "dark", 590)],
        grouping_profile=PROFILE,
    )
    assert find_dark_group(frame("L", "light", 600), groups, grouping_profile=PROFILE).frames == [
        "D610"
    ]


@pytest.mark.parametrize(
    "field,value", [("camera", "Other"), ("gain", 57.0), ("offset", 13.0), ("camera", None)]
)
def test_mixed_sensor_settings_do_not_reject_the_calibration_vector(field, value):
    # WBPP has no global camera/gain/offset grouping keyword; mixed values are
    # retained per frame and the normal PRE grouping rules decide the groups.
    frames = [frame("B", "bias", 0), frame("D", "dark", **{field: value})]
    plan = plan_for(frames, grouping_profile=PROFILE)
    assert sorted(frame_id for group in plan.groups for frame_id in group.frames) == ["B", "D"]


@pytest.mark.parametrize(
    "options",
    [
        {"grouping_keywords": ("CCD-TEMP",)},
        {"dark_exposure_tolerance_s": -1},
        {"dark_exposure_tolerance_s": float("nan")},
        {"light_exposure_tolerance_s": float("inf")},
        {"light_exposure_tolerance_s": True},
    ],
)
def test_unsupported_or_invalid_options_fail(options):
    with pytest.raises(ValueError):
        plan_for([frame("L", "light")], grouping_profile=PROFILE, **options)


@pytest.mark.parametrize(
    "changes",
    [
        {"frame_type": "unknown"},
        {"width": None},
        {"binning_x": 2},
        {"exposure_s": None},
        {"exposure_s": float("nan")},
        {"header_summary": {"BAYERPAT": "RGGB"}},
        {"header_summary": {"NAXIS3": 3}},
    ],
)
def test_out_of_scope_frame_metadata_is_rejected(changes):
    with pytest.raises(ValueError):
        plan_for([replace(frame("L", "light"), **changes)], grouping_profile=PROFILE)


def test_unknown_profile_unused_parameters_and_duplicate_ids_are_rejected():
    with pytest.raises(ValueError, match="unsupported grouping_profile"):
        plan_for([], grouping_profile="wbpp-all")
    with pytest.raises(ValueError, match="require grouping_profile"):
        plan_for([], dark_exposure_tolerance_s=10)
    with pytest.raises(ValueError, match="unique frame IDs"):
        plan_for([frame("L", "light"), frame("L", "light")], grouping_profile=PROFILE)
