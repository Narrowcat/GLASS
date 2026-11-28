from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from glass.api import GlassAPIError
from glass.wbpp_independent_contract import IndependentContractError
from glass.engine.wbpp_measurement_gpu import MeasurementError
from glass import wbpp_frame_isolation as isolation, wbpp_staged as staged
from glass import wbpp_independent_store as store
from glass.engine import wbpp_registration_gpu as reg
from tests.frame_isolation_store_fixture import science, prepared
from glass.engine.wbpp_job_runtime import XISF_F32
from tests.frame_isolation_integration_fixture import graph, run as run_integration

@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    from types import SimpleNamespace
    from glass.engine import wbpp_gpu, wbpp_psf, wbpp_registration_gpu, wbpp_compute_cohort
    def forbidden(*a, **kw):
        raise AssertionError('CPU mock tests must not initialize or execute CUDA')
    monkeypatch.setattr(wbpp_gpu, '_backend', forbidden)
    monkeypatch.setattr(wbpp_psf, '_backend', lambda: SimpleNamespace())
    monkeypatch.setattr(wbpp_registration_gpu, '_native', lambda: SimpleNamespace())
    monkeypatch.setattr(wbpp_compute_cohort, 'supported', lambda: False)


def test_census_binds_every_original_frame_and_all_excluded_is_valid():
    exclusions = [isolation.measurement_exclusion(s, MeasurementError('no PSF'), 'ic_measurement') for s in ['b', 'a']]
    census = isolation.calibration_census(['a', 'b'], exclusions)
    assert census['counts'] == {'inputs': 2, 'usable': 0, 'excluded': 2}
    assert census['excluded_source_ids'] == ['a', 'b']
    with pytest.raises(ValueError, match='duplicate'):
        isolation.calibration_census(['a', 'b'], exclusions + exclusions[:1])


@pytest.mark.parametrize('error', [MemoryError('RAM'), RuntimeError('CUDA runtime'), ValueError('bad settings')])
def test_unknown_measurement_errors_are_never_exclusions(error):
    with pytest.raises(TypeError):
        isolation.measurement_exclusion('a', error, 'ic_measurement')
    with pytest.raises(type(error), match=str(error)):
        isolation.partition_integration_measurements(['a'], [None], lambda *a: (_ for _ in ()).throw(error))


def producer(tmp_path, ids, excluded=()):
    output = tmp_path / ('producer_' + '_'.join(ids));(output / 'calibrated').mkdir(parents=True)
    frames, paths, audits, exclusions = [], {}, {}, []
    for sid in ids:
        path = output / 'calibrated' / (sid + '.npy'); np.save(path, np.ones((8, 9), np.float32))
        frames.append(dict(id=sid, exposure_s=60, binning_x=1, binning_y=1, filter='R',frame_type='light'))
        paths[sid] = str(path);audits[sid] = {}
        if sid in excluded:
            exclusions.append(isolation.measurement_exclusion(sid, MeasurementError('no PSF'), 'ic_measurement'))
    p = dict(request=dict(processing=dict(mode='calibrate_only', identity=dict(target='M51', field='f', channel='R')),
                wbpp_parameters={}), manifest=dict(frames=frames), light_groups=[dict(frame_ids=ids, parameters={})],
                post_groups=[dict(parameters={})])
    result = dict(frames=paths, calibration_audits=audits, masters={}, frame_exclusions=exclusions)
    staged.publish_manifest(p, result, output)
    manifest = output / 'stage_manifest.json'
    return manifest, json.loads(manifest.read_text())


def test_manifest_roundtrip_preserves_census_then_filters_exclusion(tmp_path):
    path, doc = producer(tmp_path, ['a', 'b'], ['b'])
    processing = dict(identity=doc['identity'], producer_manifests=[dict(path=str(path), sha256=staged.digest(path))], frames=['b', 'a'])
    rows, dependencies = staged.load_producers(processing, tmp_path / 'consumer')
    assert [row['source_id'] for row in doc['frames']] == ['a', 'b']
    assert [row['source_id'] for row in rows] == ['a']
    assert dependencies[0]['frames'] == 2 and dependencies[0]['usable_frames'] == 1
    assert doc['frames'][1]['ic'] is None
    processing['frames'] = ['a']
    with pytest.raises(IndependentContractError, match='every producer'):
        staged.load_producers(processing, tmp_path / 'consumer')


def test_all_excluded_producer_can_join_good_producer(tmp_path):
    bad, bd = producer(tmp_path, ['bad'], ['bad']);good, gd = producer(tmp_path, ['a', 'b', 'c'])
    processing = dict(identity=bd['identity'], producer_manifests=[dict(path=str(p), sha256=staged.digest(p)) for p in [bad, good]],
                      frames=['a', 'bad', 'b', 'c'])
    rows, deps = staged.load_producers(processing, tmp_path / 'consumer')
    assert [row['source_id'] for row in rows] == ['a', 'b', 'c'] and deps[0]['usable_frames'] == 0
    processing['producer_manifests'] = processing['producer_manifests'][:1];processing['frames'] = ['bad']
    with pytest.raises(IndependentContractError) as error:
        staged.load_producers(processing, tmp_path / 'consumer')
    assert error.value.code == 'insufficient_frames'


@pytest.mark.parametrize('mutation', ['unaccounted', 'wrong_source', 'system_error', 'ledger_mismatch', 'fake_ic', 'old_schema'])
def test_manifest_exclusion_cannot_bypass_input_proof(tmp_path, mutation):
    path, doc = producer(tmp_path, ['a', 'b'], ['b'])
    if mutation == 'unaccounted': doc['frames'].pop()
    if mutation == 'wrong_source': doc['frames'][1]['exclusion']['source_id'] = 'other'
    if mutation == 'system_error': doc['frame_exclusions'][0]['exception_type'] = 'MemoryError'
    if mutation == 'ledger_mismatch': doc['usable_source_ids'] = ['a', 'b']
    if mutation == 'fake_ic': doc['frames'][1]['ic'] = {'path': 'fake', 'sha256': '0'*64}
    if mutation == 'old_schema': del doc['frame_isolation_schema_version']
    with pytest.raises(ValueError): isolation.validate_calibration_census(doc)


def execute_calibration(tmp_path, science, monkeypatch, outcomes):
    value = prepared(tmp_path, lights=len(outcomes), lps=False, cc=False, distortion=False)
    value['request']['processing'] = {'mode': 'calibrate_only'}
    output = Path(value['request']['output_dir']);output.mkdir()
    monkeypatch.setattr(store._Pipeline, 'measurements_cohort', lambda self, *a, **kw: outcomes)
    monkeypatch.setattr(staged, 'publish_manifest', lambda *a: None)  # tiny real-artifact contract tests above
    events = []
    return store.execute_store(value, output, lambda *a: events.append(a)), events


@pytest.mark.parametrize('failed_indices', [[1], [0, 1, 2]])
def test_real_calibration_assembly_continues_typed_ic_failures(tmp_path, science, monkeypatch, failed_indices):
    outcomes = [MeasurementError('no signal PSF') if i in failed_indices else {'frame_id': 'L'+str(i), 'ic': {}, 'audit': {}} for i in range(3)]
    result, events = execute_calibration(tmp_path, science, monkeypatch, outcomes)
    assert result['input_source_ids'] == ['L0', 'L1', 'L2']
    assert list(result['frames']) == ['L0', 'L1', 'L2']
    assert result['measurement_failed_source_ids'] == ['L'+str(i) for i in failed_indices]
    assert all(row['stage'] == 'ic_measurement' for row in result['frame_exclusions'])
    assert science.runtime.completed and science.runtime.closed and not science.runtime.cancelled
    assert len([e for e in events if e[0].startswith('ic_measure:') and e[1] == 'failed']) == len(failed_indices)
    for i in failed_indices:
        directory=tmp_path/'output'/'calibrated'
        assert (directory/('L'+str(i)+'_ic_error.json')).is_file()
        assert not (directory/('L'+str(i)+'_measurement.json')).exists()


def test_checkpoint_failure_is_not_hidden_by_scientific_exclusion(tmp_path, science, monkeypatch):
    science.runtime.fail_drain = True
    with pytest.raises(RuntimeError, match='checkpoint failed'):
        execute_calibration(tmp_path, science, monkeypatch, [MeasurementError('no PSF')])
    assert science.runtime.cancelled and not science.runtime.completed


def test_calibration_unknown_cohort_failure_propagates(tmp_path, science, monkeypatch):
    value=prepared(tmp_path,lights=3,lps=False,cc=False,distortion=False)
    value['request']['processing']={'mode':'calibrate_only'}
    output=Path(value['request']['output_dir']);output.mkdir()
    monkeypatch.setattr(store._Pipeline,'measurements_cohort',lambda *a,**kw:(_ for _ in ()).throw(MemoryError('cohort allocation')))
    monkeypatch.setattr(staged,'publish_manifest',lambda *a:pytest.fail('fatal cohort published a manifest'))
    with pytest.raises(MemoryError,match='cohort allocation'):store.execute_store(value,output,lambda *a:None)


def test_raw_ic_cohort_continues_one_bad_source(tmp_path,science,monkeypatch):
    from glass.engine import wbpp_psf
    monkeypatch.setattr(wbpp_psf,'_backend',lambda:SimpleNamespace(cuda_fixed_psf_cohort=True))
    def cohort(self,ids,handles,**kw):
        if kw.get('ic'):
            return [MeasurementError('bad IC') if sid=='L1' else {'ic':{},'audit':{},'frame_id':sid} for sid in ids]
        return [{'ss':{'numberOfStars':20,'PSFSignalWeight':1,'PSFSNR':1,'SNR':1,'FWHM':1,'eccentricity':.2,'median':.3,'mad':.1,'Mstar':1},'ic':{},'audit':{}} for sid in ids]
    monkeypatch.setattr(store._Pipeline,'measurements_cohort',cohort)
    value=prepared(tmp_path,lights=4,lps=False,cc=True,distortion=False)
    output=Path(value['request']['output_dir']);output.mkdir()
    result=store.execute_store(value,output,lambda *a:None)
    assert result['included_source_ids']==['L0','L2','L3']
    assert result['frame_exclusions'][0]['source_id']=='L1'


def test_raw_serial_ic_excludes_one_and_preserves_other_frames(tmp_path, science, monkeypatch):
    original = science.measurement.measure_ic_frame_device_gpu
    def ic(image, sid, **kw):
        if sid == 'L1':raise MeasurementError('bad IC')
        return original(image, sid, **kw)
    monkeypatch.setattr(science.measurement, 'measure_ic_frame_device_gpu', ic)
    value=prepared(tmp_path, lights=4, lps=False, cc=True, distortion=False)
    output=Path(value['request']['output_dir']);output.mkdir()
    result=store.execute_store(value, output, lambda *a: None)
    assert result['included_source_ids'] == ['L0','L2','L3']
    assert result['measurement_failed_source_ids'] == ['L1']


@pytest.mark.parametrize('fatal', [MemoryError('RAM'), RuntimeError('CUDA fault'), ValueError('invalid settings')])
def test_raw_ic_system_fault_propagates(tmp_path, science, monkeypatch, fatal):
    monkeypatch.setattr(science.measurement, 'measure_ic_frame_device_gpu', lambda *a, **kw: (_ for _ in ()).throw(fatal))
    value=prepared(tmp_path, lights=4, lps=False, cc=True, distortion=False)
    output=Path(value['request']['output_dir']);output.mkdir()
    with pytest.raises(type(fatal), match=str(fatal)):store.execute_store(value,output,lambda *a:None)


def test_registration_cohort_isolates_too_few_stars_in_original_slot(monkeypatch):
    reference=np.ones((5,2));sources=[np.ones((5,2)),np.ones((4,2)),np.ones((6,2))]
    called=[]
    def match(ref, good, **kw):
        called.append([len(s) for s in good]);return [{'ok':0},{'ok':2}], {'frames':2}
    monkeypatch.setattr(reg,'_match_catalogs_cohort_active',match)
    rows,audit=reg.match_catalogs_cohort(reference,sources,source_star_bounds=[None]*3)
    assert called==[[5,6]] and rows[0]=={'ok':0} and isinstance(rows[1],reg.RegistrationError) and rows[2]=={'ok':2}
    assert audit['catalog_excluded_indices']==[1] and audit['frames']==3


def test_registration_invalid_common_reference_is_not_source_exclusion(monkeypatch):
    monkeypatch.setattr(reg,'_match_catalogs_cohort_active',lambda *a,**kw:pytest.fail('invalid reference reached native'))
    with pytest.raises(reg.RegistrationError) as error:
        reg.match_catalogs_cohort(np.ones((4,2)),[np.ones((5,2))],source_star_bounds=[None])
    assert error.value.audit['catalog_role']=='reference'


def test_registration_all_bad_sources_return_typed_outcomes_without_gpu(monkeypatch):
    monkeypatch.setattr(reg,'_match_catalogs_cohort_active',lambda *a,**kw:pytest.fail('no valid source should call native'))
    rows,audit=reg.match_catalogs_cohort(np.ones((5,2)),[np.ones((0,2)),np.ones((4,2))],source_star_bounds=[None,None])
    assert all(isinstance(row,reg.RegistrationError) for row in rows)
    assert audit['catalog_excluded_indices']==[0,1]


def test_registration_malformed_bounds_are_fatal_even_for_few_stars(monkeypatch):
    monkeypatch.setattr(reg,'_match_catalogs_cohort_active',lambda *a,**kw:pytest.fail('invalid bounds reached native'))
    with pytest.raises(ValueError,match='positive width'):
        reg.match_catalogs_cohort(np.ones((5,2)),[np.ones((4,2))],source_star_bounds=[np.ones((4,4))],
            settings=reg.RegistrationSettings(distortion_correction=True))


def test_registration_triangle_minimum_remains_three(monkeypatch):
    monkeypatch.setattr(reg,'_match_catalogs_cohort_active',lambda ref,sources,**kw:([{'good':True} for s in sources],{}))
    rows,_=reg.match_catalogs_cohort(np.ones((3,2)),[np.ones((2,2)),np.ones((3,2))],source_star_bounds=[None,None],
        settings=reg.RegistrationSettings(use_triangles=True))
    assert isinstance(rows[0],reg.RegistrationError) and rows[1]=={'good':True}


@pytest.mark.parametrize('error_name',['cuda','capacity','workspace','psf_workspace'])
def test_resource_errors_never_become_image_exclusions(error_name):
    from glass.engine.wbpp_gpu import CUDAUnavailableError
    from glass.engine.wbpp_frame_store import CapacityError
    from glass.engine.wbpp_psf import SAPsfWorkspaceError
    errors={'cuda':CUDAUnavailableError('unavailable'),'capacity':CapacityError('budget'),
            'workspace':reg.RegistrationWorkspaceError('budget','registration_workspace_budget_exceeded',{}),
            'psf_workspace':SAPsfWorkspaceError('budget','fixed_psf_cohort_workspace_budget_exceeded',{})}
    error=errors[error_name]
    with pytest.raises(type(error)):
        isolation.partition_integration_measurements(['a'],[None],lambda *a:(_ for _ in ()).throw(error))


def test_post_preparation_retains_full_census_separate_from_native_usable(tmp_path):
    from glass.wbpp_independent_contract import validate_request
    path,doc=producer(tmp_path,['a','b','c','d'],['b'])
    request=validate_request({'api_version':'1','input_root':str(path.parent),'output_dir':str(tmp_path/'post'),
        'wbpp_parameters':{'autocrop':False,'platesolve':False,'fitsCoordinateConvention':1,'pixelInterpolation':4,'localNormalization':False,'bestFrameReferenceMethod':1},
        'processing':{'mode':'post_calibrated','identity':doc['identity'],'producer_manifests':[{'path':str(path),'sha256':staged.digest(path)}],
            'frames':['d','b','a','c']}})
    doc['parameters']=request['wbpp_parameters']
    # A native producer contains resolved group templates, not just overrides.
    from glass.wbpp_group_parameters import _parameter_specs
    specs=_parameter_specs('independent')
    doc['pre_group_parameters']={k:v['default'] for k,v in specs.items() if 1 in v['group_modes']}
    doc['post_group_parameters']={k:v['default'] for k,v in specs.items() if 2 in v['group_modes']}
    path.write_text(json.dumps(doc),encoding='utf8')
    request['processing']['producer_manifests'][0]['sha256']=staged.digest(path)
    prepared_post=staged.prepare_post_inputs(request)
    assert prepared_post['producer_input_source_ids']==['d','b','a','c']
    assert prepared_post['producer_usable_source_ids']==['d','a','c']
    assert [f['id'] for f in prepared_post['manifest']['frames']]==['d','a','c']
    assert prepared_post['producer_frame_exclusions'][0]['source_id']=='b'


def add_fourth_frame(graph):
    from glass.engine.wbpp_frame_store import FrameKey
    from glass.engine.wbpp_job_runtime import PROCESS_F32
    sid='d';graph.ids.append(sid);graph.paths[sid]=str(graph.output/'not_read.npy')
    graph.context['registered_handles'][sid]=graph.store.publish_host(FrameKey(sid,'registered.process',PROCESS_F32),np.full((256,256),.1,np.float32))
    graph.weights[sid]=dict(graph.weights['a']);graph.document['rows'].append(dict(source_id=sid,metrics={}))


def test_final_ii_excludes_one_invalid_weight_without_changing_minweight(graph):
    add_fourth_frame(graph);graph.weights['b']['PSFSignalWeight']=0.
    result=run_integration(graph,{'localNormalization':False,'subframesWeightsMethod':0,'minWeight':.05})
    assert result['included_source_ids']==['a','c','d']
    assert result['integration_measurement_failed_source_ids']==['b']
    call=next(c for c in graph.calls if c[0]=='integrate')
    assert call[1]==['a','c','d'] and call[3]['wbpp_parameters']['minWeight']==.05
    event=next(e for e in graph.events if e[0]=='ii_measure:b')
    assert event[1]=='failed' and event[2]['exclusion']['stage']=='integration_measurement'
    graph.runtime.complete_required()
    assert not (graph.output/'integration'/'b_PSFSignalWeight.json').exists()


def test_final_ii_three_to_two_fails_after_error_ledger(graph):
    graph.weights['b']['PSFSignalWeight']=0.
    with pytest.raises(GlassAPIError) as error:
        run_integration(graph,{'localNormalization':False,'subframesWeightsMethod':0,'minWeight':.05})
    assert error.value.code=='insufficient_frames'
    ledger=json.loads((graph.output/'integration_frame_exclusions.json').read_text())
    assert ledger['frame_exclusions'][0]['source_id']=='b'
    assert not any(c[0]=='integrate' for c in graph.calls)


def test_original_native_minweight_gate_still_requires_three(monkeypatch):
    from contextlib import nullcontext
    from glass.engine import wbpp_final_integration as final, wbpp_gpu
    from glass.engine.wbpp_frame_store import FrameHandle, FrameKey, FrameSpec
    calls=[]
    def weights(raw, minimum, *a, **kw):
        calls.append((raw.tolist(), minimum))
        return {'selected':[True,True,False]}
    monkeypatch.setattr(wbpp_gpu,'_backend',lambda:SimpleNamespace(
        final_integration_workspace_requirements=lambda *a:None,final_integration_weights=weights))
    fake=SimpleNamespace(job_id='test',transfer_context=object(),workspace=lambda *a,**kw:nullcontext())
    inputs=[FrameHandle('test',FrameKey(sid,'registered.process','process-f32'),FrameSpec((8,9),np.float32),sid) for sid in ['a','b','c']]
    with pytest.raises(final.IntegrationDataError,match='minWeight leaves fewer than three'):
        final.integrate_store_gpu(fake,inputs,[None]*3,[1.,.5,.01],output_key=FrameKey('out','ii','process-f32'),
            source_ids=['a','b','c'],wbpp_parameters={'minWeight':.05},weight_mode='PSFSignalWeight')
    assert calls==[([1.,.5,.01],.05)]


@pytest.mark.parametrize('fatal',[MemoryError('RAM'),RuntimeError('CUDA fault'),ValueError('invalid settings')])
def test_final_ii_system_error_propagates(graph,monkeypatch,fatal):
    from glass.engine import wbpp_measurement_gpu as measurement
    monkeypatch.setattr(measurement,'measure_integration_frame_gpu',lambda *a,**kw:(_ for _ in ()).throw(fatal))
    with pytest.raises(type(fatal),match=str(fatal)):
        run_integration(graph,{'localNormalization':False,'subframesWeightsMethod':0})


def test_cpu_no_ln_measurement_releases_each_read_view_before_the_next_frame(graph, monkeypatch):
    original = graph.runtime.discard

    def discard(handle):
        if handle.key.reader_profile == XISF_F32:
            graph.calls.append(("read_released", handle.key.source_id))
        return original(handle)

    monkeypatch.setattr(graph.runtime, "discard", discard)
    run_integration(graph, {"localNormalization": False})
    order = [call[:2] for call in graph.calls if call[0] in ("measure", "read_released")]
    assert order == [("measure", "a"), ("read_released", "a"), ("measure", "b"), ("read_released", "b"),
                     ("measure", "c"), ("read_released", "c")]
