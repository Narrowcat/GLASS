"""Rolling IC/SS must preserve frame membership, ordering and group barriers."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_wbpp_independent_store import prepared, science as _science_fixture
from glass import wbpp_independent_store as assembly

science=_science_fixture


def configure(monkeypatch,science,*,failed=None,deferred=False):
    from glass.engine import wbpp_psf, wbpp_adaptive_batches
    from glass.engine.wbpp_measurement_gpu import MeasurementError
    monkeypatch.setattr(wbpp_psf,'_backend',lambda:SimpleNamespace(cuda_fixed_psf_cohort=True))
    monkeypatch.setattr(wbpp_adaptive_batches,'plan_batches',lambda *a,**kw:SimpleNamespace(
        resident_measurements=False,measurement_window=2,registration_window=2,audit=lambda:{'test':True}))
    windows=[]
    def cohorts(self,ids,handles,*,ic=False,metadata=None,pedestals=None,defer_rcr=False,**kwargs):
        windows.append({'stage':'ic' if ic else 'ss','ids':list(ids),
                        'calibrations_done':sum(c[0]=='cal' for c in science.calls)})
        values=[]
        for i,(sid,handle) in enumerate(zip(ids,handles,strict=True)):
            assert not self.store.status(handle)['discarded']
            if ic and sid==failed:
                values.append(MeasurementError('fixture one bad IC frame'));continue
            if not ic:
                assert metadata[i]['ic']['PSFSignalWeight']==1
            if defer_rcr:
                assert deferred
                values.append(SimpleNamespace(state='waiting_rcr_batch',cancel=lambda:None))
            else:
                values.append(self.measure(handle,sid,ic=ic,inherited=not ic,
                    metadata=None if ic else metadata[i],pedestal=pedestals[i]))
        return values
    monkeypatch.setattr(assembly._Pipeline,'measurements_cohort',cohorts)
    return windows


def request(tmp_path,**kwargs):
    data=prepared(tmp_path,lights=5,**kwargs)
    data['request']['options'].update(per_frame=True,adaptive_batches=True,rolling_measurements=True)
    return data


def execute(data):
    output=Path(data['request']['output_dir']);output.mkdir()
    events=[];result=assembly.execute_store(data,output,lambda *args:events.append(args))
    return result,events


def test_rolling_windows_flush_before_full_population_and_keep_tail(tmp_path,science,monkeypatch):
    windows=configure(monkeypatch,science)
    result,events=execute(request(tmp_path))
    assert [w['ids'] for w in windows if w['stage']=='ic']==[['L0','L1'],['L2','L3'],['L4']]
    assert [w['calibrations_done'] for w in windows if w['stage']=='ic']==[2,4,5]
    assert [w['ids'] for w in windows if w['stage']=='ss']==[['L0','L1'],['L2','L3'],['L4']]
    assert result['included_source_ids']==['L0','L1','L2','L3','L4']
    assert len([e for e in events if e[0]=='ic_rolling_window'])==3
    assert len([e for e in events if e[0]=='ss_rolling_window'])==3


def test_no_lps_can_advance_cc_ss_after_each_ic_window(tmp_path,science,monkeypatch):
    windows=configure(monkeypatch,science)
    execute(request(tmp_path,lps=False,cc=True))
    assert [(w['stage'],w['calibrations_done']) for w in windows]==[
        ('ic',2),('ss',2),('ic',4),('ss',4),('ic',5),('ss',5)]


def test_one_bad_ic_frame_does_not_drop_other_window_members(tmp_path,science,monkeypatch):
    windows=configure(monkeypatch,science,failed='L1')
    result,events=execute(request(tmp_path))
    assert result['included_source_ids']==['L0','L2','L3','L4']
    assert result['measurement_failed_source_ids']==['L1']
    assert [w['ids'] for w in windows if w['stage']=='ss']==[['L0','L2'],['L3','L4']]


def test_failure_does_not_reorder_selection_rows_or_reference_ties(tmp_path,science,monkeypatch):
    configure(monkeypatch,science,failed='L1')
    result,events=execute(request(tmp_path,lps=False,cc=True))
    selection=next(event[2] for event in events if event[0]=='frame_selection')
    assert [row['source_id'] for row in selection['measurements']['rows']]==['L0','L1','L2','L3','L4']
    assert result['included_source_ids']==['L0','L2','L3','L4']


def test_calibration_only_releases_each_measured_window(tmp_path,science,monkeypatch):
    from glass import wbpp_staged
    windows=configure(monkeypatch,science)
    monkeypatch.setattr(wbpp_staged,'publish_manifest',lambda *a:None)
    data=request(tmp_path,lps=False,cc=False,registration=False,integration=False)
    data['request']['processing']={'mode':'calibrate_only'}
    result,_=execute(data)
    assert result['usable_source_ids']==['L0','L1','L2','L3','L4']
    assert [w['ids'] for w in windows]==[['L0','L1'],['L2','L3'],['L4']]
    for key in science.runtime.store.values:
        if key.source_id.startswith('L') and key.version in ('calibrated.process','ic.boundary.read'):
            assert key in science.runtime.store.discarded


def test_scalar_finalization_and_selection_still_receive_the_whole_group(tmp_path,science,monkeypatch):
    configure(monkeypatch,science,deferred=True)
    monkeypatch.setattr(assembly,'_SS_RCR_CONTEXT_ENABLED',True)
    monkeypatch.setattr(assembly._Pipeline,'ss_rcr_context',lambda *a:SimpleNamespace(native=SimpleNamespace(summarize_batch=True)))
    finalized=[]
    def finalize(self,pending,handles):
        finalized.append([sid for sid,draft in pending])
        rows=[]
        for sid,draft in pending:
            draft.state='done'
            rows.append({'ss':{'numberOfStars':20,'PSFSignalWeight':1,'PSFSNR':1,'SNR':1,
                'FWHM':1,'eccentricity':.2,'median':.3,'mad':.1,'Mstar':1},'ic':{},'audit':{}})
        return rows
    monkeypatch.setattr(assembly._Pipeline,'finalize_ss_batch',finalize)
    result,_=execute(request(tmp_path))
    assert finalized==[['L0','L1','L2','L3','L4']]
    assert result['included_source_ids']==finalized[0]


def test_master_prefetch_names_the_actual_group_when_its_working_set_fits(tmp_path,science):
    data=prepared(tmp_path)
    group=next(g for g in data['groups'] if g['id']=='D')
    for index in range(3,12):
        sid='D'+str(index);group['frame_ids'].append(sid)
        data['manifest']['frames'].append({'id':sid,'path':str(tmp_path/(sid+'.fits'))})
    data['request']['options']['adaptive_transfers']=True
    science.runtime.store.mover_enabled=True
    named=[]
    science.runtime.store.set_wanted=lambda handles:named.append([h.key.source_id for h in handles])
    result,events=execute(data)
    assert group['frame_ids'] in named
    records=[event[2] for event in events if event[0]=='master_current_group_inputs']
    dark=next(record for record in records if record['group_id']=='D')
    assert dark['source_ids']==group['frame_ids'] and len(dark['source_ids'])==12


def test_one_frame_capacity_keeps_existing_per_frame_measurement(tmp_path,science,monkeypatch):
    from glass.engine import wbpp_adaptive_batches
    windows=configure(monkeypatch,science)
    monkeypatch.setattr(wbpp_adaptive_batches,'plan_batches',lambda *a,**kw:SimpleNamespace(
        resident_measurements=False,measurement_window=1,registration_window=1,audit=lambda:{}))
    result,_=execute(request(tmp_path))
    assert windows==[] and result['included_source_ids']==['L0','L1','L2','L3','L4']


def test_small_resident_group_preserves_existing_complete_cohort(tmp_path,science,monkeypatch):
    from glass.engine import wbpp_adaptive_batches
    windows=configure(monkeypatch,science)
    monkeypatch.setattr(wbpp_adaptive_batches,'plan_batches',lambda *a,**kw:SimpleNamespace(
        resident_measurements=True,measurement_window=2,registration_window=2,audit=lambda:{}))
    result,_=execute(request(tmp_path))
    assert [w['ids'] for w in windows]==[['L0','L1','L2','L3','L4']]*2
    assert result['included_source_ids']==['L0','L1','L2','L3','L4']
