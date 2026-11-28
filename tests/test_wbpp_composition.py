import math

import numpy as np
import pytest

from glass.engine.wbpp_composition import composition_groups, footprint
from glass.wbpp_staged import normalize_processing

SHAPE = (6422, 9600)


def shift(dx, dy):
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def rotation(degrees, shape=SHAPE):
    h, w = shape
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    to_center, back = shift(-w / 2, -h / 2), shift(w / 2, h / 2)
    return back @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ to_center


def test_identity_covers_the_whole_canvas():
    assert footprint(np.eye(3), SHAPE, SHAPE).all()


def test_dithers_and_meridian_flip_stay_one_group():
    flip = rotation(180.0)
    matrices = {"a": np.eye(3), "b": shift(25, -30), "c": flip @ shift(10, 5), "d": shift(-40, 12)}
    report = composition_groups(list(matrices), matrices, {k: SHAPE for k in matrices}, SHAPE, min_iou=0.95)
    assert [g["frames"] for g in report["groups"]] == [4]


def test_rotated_session_is_a_second_group():
    matrices = {"a": np.eye(3), "b": shift(20, 0), "c": rotation(16.0), "d": rotation(16.0) @ shift(15, 10)}
    report = composition_groups(list(matrices), matrices, {k: SHAPE for k in matrices}, SHAPE, min_iou=0.95)
    assert [g["source_ids"] for g in report["groups"]] == [["a", "b"], ["c", "d"]]
    assert report["groups"][1]["canvas_coverage"] < 0.9


def test_large_pointing_shift_is_a_second_group():
    matrices = {"a": np.eye(3), "b": shift(960, 0)}
    report = composition_groups(list(matrices), matrices, {k: SHAPE for k in matrices}, SHAPE, min_iou=0.95)
    assert len(report["groups"]) == 2 and report["groups"][1]["iou_vs_largest"] < 0.95


def test_guard_option_is_validated_and_post_only():
    base = {"mode": "post_calibrated", "identity": {"target": "t", "field": "f", "channel": "L"},
            "producer_manifests": [{"path": "C:/x/stage_manifest.json", "sha256": "0" * 64}]}
    assert normalize_processing({**base, "ln_composition_guard": {"min_iou": 0.95}})["ln_composition_guard"] == {"min_iou": 0.95}
    for bad in ({"min_iou": 0}, {"min_iou": 1.5}, {"min_iou": 0.9, "x": 1}, {}, "yes"):
        with pytest.raises(Exception):
            normalize_processing({**base, "ln_composition_guard": bad})
    with pytest.raises(Exception):
        normalize_processing({"mode": "calibrate_only", "identity": {"target": "t", "field": "f", "channel": "L"},
                              "ln_composition_guard": {"min_iou": 0.95}})
