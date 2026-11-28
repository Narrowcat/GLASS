"""Automatic detector scratch growth must not veto unchanged PSF controls."""
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from glass.engine import wbpp_psf as psf
from glass.engine.wbpp_star_detector import _validated_options


def run(monkeypatch, option_updates):
    class Tensor:
        shape, dtype, device_id = (32, 32), np.dtype('float32'), 0
    monkeypatch.setitem(sys.modules, '_glass_wbpp_native', SimpleNamespace(DeviceTensor=Tensor))
    images = [Tensor() for _ in option_updates]
    detected = [dict(audit=dict(options=_validated_options(updates)),
                     catalog=np.empty((0, 24), np.float64), status=np.empty(0, np.int32))
                for updates in option_updates]
    calls = []
    def native_refine(*args, **kwargs):
        calls.append((args, kwargs))
        return dict(results=[dict(stars=np.empty((0, 24)), sorted_indices=np.empty(0, np.int32),
                                 valid=np.empty(0, bool), min_star_size=1, successful_fits=0)
                             for _ in images])
    monkeypatch.setattr(psf, '_backend', lambda: SimpleNamespace(cuda_sa_psf_cohort=True,
        refine_sa_psf_cohort_device=native_refine))
    return psf.refine_star_alignment_psf_cohort_gpu(images, detected), calls


def test_different_automatic_detector_capacities_keep_all_scientific_controls(monkeypatch):
    packet, calls = run(monkeypatch, [dict(max_candidate_pixels=256), dict(max_candidate_pixels=512)])
    assert len(calls) == 1
    assert [r['audit']['options']['max_candidate_pixels'] for r in packet['results']] == [256, 512]
    assert calls[0][0][5:10] == (True, False, 0, 1, 17)


@pytest.mark.parametrize('update', [dict(hot_pixel_filter_radius=2), dict(min_structure_size=2),
                                    dict(invert=True), dict(noise_reduction_filter_radius=1)])
def test_scientific_control_mismatch_still_rejects_before_native(monkeypatch, update):
    with pytest.raises(ValueError, match='common detector controls'):
        run(monkeypatch, [{}, update])
