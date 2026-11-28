"""TPS nodes retain exact FP64 behavior without a full-image host handoff."""
import gc
import importlib

import numpy as np
import pytest


@pytest.fixture
def gpu():
    try:
        native = importlib.import_module('_glass_wbpp_native')
    except (ImportError, OSError):
        pytest.skip('optional WBPP CUDA module unavailable')
    if not hasattr(native, 'registration_distortion_grid_device'):
        pytest.skip('CUDA module requires distortion-device rebuild')
    if not native.cuda_available():
        pytest.skip('NVIDIA CUDA device unavailable')
    return native


def model():
    def spline(shift):
        # Three non-collinear nodes and the original normalized TPS layout.
        return dict(count=3, normalization=np.array([3., -2., 9.]),
                    values=np.array([-.7, .8, .1, -.6, -.3, .9,
                                     1e-6, -2e-6, 3e-6, shift, .01, -.02]))
    h = np.array([[1., .001, .23], [-.002, 1., -.12], [1e-5, -2e-5, 1.]])
    return dict(format='glass_tps_ddm_v1', matrix=h, inverse_matrix=np.linalg.inv(h),
                x=spline(.03), y=spline(-.02),
                inverse_x=spline(-.03), inverse_y=spline(.02))


@pytest.mark.parametrize('shape', [(23, 36), (9, 11), (1, 1)])
@pytest.mark.parametrize('reverse', [False, True])
def test_device_grid_is_bit_exact_and_transfers_only_coefficients(gpu, shape, reverse):
    from glass.engine.wbpp_registration_gpu import (
        distortion_grid, distortion_grid_device, distortion_grid_device_requirements)
    context = gpu.create_job_transfer_context(pinned_slot_bytes=131)
    anchor = context.upload(np.ones((1,), np.uint8))
    try:
        expected = distortion_grid(model(), reference_shape=shape, reverse=reverse)
        requirement = distortion_grid_device_requirements(model(), reference_shape=shape, reverse=reverse)
        before = context.info()
        tensor = distortion_grid_device(model(), anchor, reference_shape=shape, reverse=reverse)
        assert tuple(tensor.shape) == tuple(requirement['shape'])
        assert tensor.nbytes == requirement['output_nbytes']
        after = context.info()
        assert after['d2h_bytes'] == before['d2h_bytes']
        assert after['h2d_bytes'] - before['h2d_bytes'] == requirement['h2d_bytes']
        assert requirement['scratch_nbytes'] == requirement['h2d_bytes']
        actual = context.download(tensor)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        del tensor
        gc.collect()
    finally:
        del anchor
        gc.collect()
        context.close()
    assert context.info()['live_device_bytes'] == 0
    assert context.info()['live_events'] == 0


@pytest.mark.parametrize('shape', [(0, 10), (True, 5), (3, 1.5), (2,), (1048577, 3)])
def test_device_grid_rejects_invalid_domain_before_computation(gpu, shape):
    from glass.engine.wbpp_registration_gpu import distortion_grid_device_requirements
    with pytest.raises(ValueError, match='reference_shape'):
        distortion_grid_device_requirements(model(), reference_shape=shape)
