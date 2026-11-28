"""CPU mock of the native detector boundary for the 2026-10-17 candidate-capacity hot fix."""
import copy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from glass.engine import wbpp_star_detector as detector


def output(status=0):
    stars = np.arange(24, dtype=np.float64).reshape(1, 24)
    return dict(stars=stars, catalog=stars.copy(), status=np.array([status]), valid=np.array([status == 0]),
                min_star_size=3, structure_median=5, threshold=.1, noise=.01, effective_upper_limit=1.)


def run(call, options=None):
    native = SimpleNamespace(detect_stars=call)
    with patch.object(detector, "_backend", return_value=native), patch.object(detector, "_is_device_tensor", return_value=False):
        return detector.detect_stars_gpu(np.ones((3, 3), np.float32), options=options)


def test_default_candidate_capacity_is_the_validated_maximum():
    calls = []
    def native(source, options, mask, maps):
        calls.append(copy.deepcopy(options))
        return output()
    result = run(native, dict(sensitivity=.37))
    assert [c["max_candidates"] for c in calls] == [1000000]
    assert detector.StarDetectorOptions().max_candidates == 1000000
    assert result["audit"]["candidate_count_workspace"] == {"automatic": True, "attempt_capacities": [1000000],
        "retry_count": 0, "capacity": 1000000, "native_limit": 1000000}


def test_capacity_exceeded_at_maximum_still_fails_without_truncation():
    calls = []
    def native(source, options, mask, maps):
        calls.append(options["max_candidates"])
        raise RuntimeError("star detector max_candidates exceeded")
    with pytest.raises(RuntimeError, match="max_candidates exceeded"):
        run(native)
    assert calls == [1000000]


def test_explicit_capacity_stays_explicit():
    calls = []
    def native(source, options, *args):
        calls.append(options["max_candidates"])
        raise RuntimeError("star detector max_candidates exceeded")
    with pytest.raises(RuntimeError, match="max_candidates exceeded"):
        run(native, dict(max_candidates=50))
    assert calls == [50]


def test_other_runtime_errors_are_not_swallowed():
    calls = []
    def native(*args):
        calls.append(1)
        raise RuntimeError("CUDA allocation failure")
    with pytest.raises(RuntimeError, match="CUDA allocation failure"):
        run(native)
    assert calls == [1]


def test_candidate_pixel_workspace_growth_is_preserved():
    calls = []
    def native(source, options, *args):
        calls.append(options["max_candidate_pixels"])
        return output(9 if options["max_candidate_pixels"] == 65536 else 0)
    result = run(native)
    assert calls == [65536, 131072]
    assert result["audit"]["candidate_workspace"]["retry_count"] == 1
