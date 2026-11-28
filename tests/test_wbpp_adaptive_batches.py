"""R21 resource choices cannot change scientific membership or overload leases."""
from types import SimpleNamespace

import numpy as np
import pytest

from glass.engine.wbpp_adaptive_batches import BatchPlan, REFERENCE_PIXELS, plan_batches


def plan(frames=200, gib=77, cpus=32):
    return BatchPlan(REFERENCE_PIXELS, frames, gib*2**30, int(5.3*2**30), cpus)


def test_small_resident_job_and_large_stream_use_different_lifetimes():
    small, large = plan(20), plan(200)
    assert small.resident_measurements and small.ln_window == 16
    assert not large.resident_measurements and large.ln_window == 1
    assert large.registration_window == 16
    assert large.measurement_window == 8
    assert large.width('sa_detect', 200) == 8
    assert large.width('sa_psf', 200) == large.width('sa_match', 200) == 16


def test_low_memory_and_large_images_reduce_execution_width_only():
    low = plan(200, gib=4, cpus=2)
    assert low.registration_window == 2 and low.width('sa_detect', 200) == 2
    assert not low.resident_measurements
    assert low.measurement_window == 1
    big = BatchPlan(REFERENCE_PIXELS*4, 200, 77*2**30, 20*2**30, 32)
    assert big.width('sa_detect', 200) == 2
    assert big.width('sa_psf', 200) == 4
    assert big.width('sa_match', 3) == 3
    assert plan().width('sa_match', 1) == 1


def test_live_non_evictable_workspace_counts_once():
    store = SimpleNamespace(gpu_budget_bytes=80*2**30,
        budget_info=lambda: dict(gpu_budget_bytes=80*2**30, gpu_workspace_bytes=12*2**30,
            gpu_producer_bytes=2*2**30, gpu_pending_retirement_bytes=5*2**30,
            gpu_pending_workspace_bytes=3*2**30))
    result = plan_batches(store, (6422,9600), 200, detector_bytes=5*2**30, cpu_threads=8)
    assert result.headroom_bytes == 64*2**30
    assert result.audit()['science_changed'] is False


@pytest.mark.parametrize('shape,count,cost', [((0,10),1,10), ((10,),1,10), ((10,10),0,10), ((10,10),1,0)])
def test_invalid_planning_inputs_fail_before_touching_store(shape,count,cost):
    with pytest.raises(ValueError):
        plan_batches(None, shape, count, detector_bytes=cost)


def request(tmp_path):
    return {'api_version':'1', 'input_root':str(tmp_path/'input'), 'output_dir':str(tmp_path/'output'),
            'wbpp_parameters':{'autocrop':False, 'platesolve':False, 'fitsCoordinateConvention':1, 'pixelInterpolation':4}}


@pytest.mark.parametrize('value', [True,False])
def test_adaptive_contract_is_opt_in_and_preserves_per_frame(tmp_path,value):
    from glass.wbpp_independent_contract import validate_request
    req = request(tmp_path)
    req['options'] = dict(scheduler='global', mover=True, per_frame=True, adaptive_batches=value)
    result = validate_request(req)
    assert result['options']['per_frame'] is True
    assert result['options']['adaptive_batches'] is value


def test_adaptive_option_rejects_non_boolean_and_legacy(tmp_path):
    from glass.wbpp_independent_contract import validate_request, IndependentContractError
    req = request(tmp_path)
    for options in ({'adaptive_batches':True}, {'scheduler':'global','adaptive_batches':1}):
        req['options'] = options
        with pytest.raises(IndependentContractError): validate_request(req)


def test_registration_window_keeps_every_frame_when_workspace_shrinks(monkeypatch):
    from glass.wbpp_independent_store import _Pipeline
    from glass.engine import wbpp_registration_gpu as registration
    from glass.engine.wbpp_frame_store import CapacityError
    monkeypatch.setattr(registration, '_native', lambda: SimpleNamespace(cuda_registration_cooperative_sort=True))
    monkeypatch.setattr(registration, 'registration_workspace_estimate', lambda *a, **k: {'workspace_bytes':50})
    p = _Pipeline.__new__(_Pipeline)
    p.batch_plan = plan()
    p.params = {'maxStars':0}
    p.store = SimpleNamespace(gpu_budget_bytes=10000,
        budget_info=lambda: {'gpu_budget_bytes':10000},
        capacity_snapshot=lambda: {'gpu_available_bytes':10000},
        status=lambda h: {'device_resident':True})
    ids = [str(i) for i in range(7)]
    sources = {sid:SimpleNamespace(spec=SimpleNamespace(nbytes=1), key=SimpleNamespace(source_id=sid)) for sid in ids}
    cat = {'xy':np.zeros((3,2))}
    catalogued, solved, events = [], [], []
    def catalogs(sids, handles, options):
        catalogued.extend(sids)
        assert [h.key.source_id for h in handles] == sids
        return dict.fromkeys(sids,cat)
    p.catalogs_cohort = catalogs
    def solve(reference, catalogs, handles, **kwargs):
        if len(handles) > 2: raise CapacityError('fixture workspace pressure')
        sids = [h.key.source_id for h in handles]; solved.extend(sids)
        return [registration.RegistrationError('one bad fit',{}) if sid == '2' else {'id':sid} for sid in sids], {}
    p.solution_cohort = solve
    p.progress = lambda *args: events.append(args)
    actual = p.adaptive_registration_window(ids,sources,'4',cat,{})
    assert catalogued == ['0','1','2','3','5','6']
    assert solved == ids and list(actual) == ids
    assert isinstance(actual['2'],registration.RegistrationError)
    assert all(event[2]['actual_width'] <= 2 for event in events)
