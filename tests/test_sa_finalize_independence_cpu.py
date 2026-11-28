"""CPU proof of finalizer independence, not a replacement GPU implementation."""
import numpy as np
import pytest


def sequential(valid, status, area, xy, fitted, minimum):
    valid, status = valid.copy(), status.copy()
    for i in range(len(valid)):
        if not valid[i]:
            continue
        if area[i] < minimum:
            valid[i], status[i] = 0, 13
            continue
        for j in range(len(valid)):
            if i != j and fitted[j] and abs(xy[i, 0]-xy[j, 0]) <= 1 and abs(xy[i, 1]-xy[j, 1]) <= 1:
                valid[i], status[i] = 0, 14
                break
    return valid, status, np.flatnonzero(valid)


def independent(valid, status, area, xy, fitted, minimum):
    next_valid, next_status = valid.copy(), status.copy()
    for i in reversed(range(len(valid))):  # Different execution order must commute.
        if not valid[i]:
            continue
        if area[i] < minimum:
            next_valid[i], next_status[i] = 0, 13
            continue
        conflict = any(i != j and fitted[j] and abs(xy[i, 0]-xy[j, 0]) <= 1 and abs(xy[i, 1]-xy[j, 1]) <= 1
                       for j in reversed(range(len(valid))))
        if conflict:
            next_valid[i], next_status[i] = 0, 14
    return next_valid, next_status, np.flatnonzero(next_valid)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("minimum", [0, 1, 5, 10])
def test_neighbor_decisions_commute_using_immutable_pre_mss_psf_success(seed, minimum):
    rng = np.random.default_rng(seed)
    xy = rng.integers(-2, 8, (70, 2)).astype(np.float64)
    valid = rng.integers(0, 2, 70, dtype=np.uint8)
    status = np.where(valid, 0, 28).astype(np.int32)
    area = rng.integers(0, 12, 70).astype(np.float64)
    fitted = valid != 0
    left = sequential(valid, status, area, xy, fitted, minimum)
    right = independent(valid, status, area, xy, fitted, minimum)
    for a, b in zip(left, right, strict=True):
        np.testing.assert_array_equal(a, b)


def test_below_size_neighbor_still_rejects_successful_other_row_and_preserves_priority():
    xy = np.array([[0., 0.], [1., 1.], [3., 3.], [4., 3.]])
    valid = np.ones(4, np.uint8)
    status = np.zeros(4, np.int32)
    area = np.array([0., 5., 5., 5.])
    expected = sequential(valid, status, area, xy, valid != 0, 1)
    assert expected[1].tolist() == [13, 14, 14, 14]
    for a, b in zip(expected, independent(valid, status, area, xy, valid != 0, 1), strict=True):
        np.testing.assert_array_equal(a, b)


def test_closed_one_pixel_boundary_and_source_order_are_retained():
    xy = np.array([[0., 0.], [np.nextafter(1., 2.), 0.], [4., 4.], [5., 5.]])
    valid = np.ones(4, np.uint8)
    result = independent(valid, np.zeros(4, np.int32), np.ones(4), xy, valid != 0, 0)
    assert result[2].tolist() == [0, 1]
