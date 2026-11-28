import json
import sys
from types import SimpleNamespace

import pytest

from glass.engine.wbpp_job_runtime import JobRuntime
from glass.engine.wbpp_frame_store import FrameStoreError
from glass.engine.wbpp_measurement_gpu import MeasurementError
from glass import wbpp_frame_isolation as isolation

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


def runtime_with_failures(*, checkpoint=None, shutdown=None):
    runtime=object.__new__(JobRuntime)
    runtime._closed=False;runtime._trace=None;runtime._owner=lambda:None
    def complete(**kw):
        if checkpoint:raise checkpoint
    def close(**kw):
        if shutdown:raise shutdown
    runtime.complete_required=complete
    runtime.store=SimpleNamespace(close=close,stats=lambda:{'closed':True})
    return runtime


def test_runtime_exit_retains_scientific_primary_and_structured_system_failure():
    primary=MeasurementError('no valid PSF')
    runtime=runtime_with_failures(shutdown=FrameStoreError('background operation failed'))
    runtime.__exit__(type(primary),primary,None)
    record=primary.runtime_shutdown_error
    assert record['code']=='runtime_shutdown_failed'
    assert record['stage']=='job_runtime_close' and record['exception_type']=='FrameStoreError'
    assert record['nested_shutdown_error']['stage']=='frame_store_close'
    assert str(primary)=='no valid PSF'
    json.dumps(record)  # JSON data only: no exception/traceback objects retained.


def test_runtime_close_retains_checkpoint_and_second_shutdown_failure():
    primary=OSError('checkpoint write failed')
    runtime=runtime_with_failures(checkpoint=primary,shutdown=FrameStoreError('teardown failure'))
    with pytest.raises(OSError,match='checkpoint write failed') as caught:runtime.close()
    assert caught.value.runtime_shutdown_error['exception_type']=='FrameStoreError'
    assert caught.value.runtime_shutdown_error['message']=='teardown failure'


def test_runtime_shutdown_without_scientific_primary_is_structured_and_raised():
    runtime=runtime_with_failures(shutdown=MemoryError('shutdown allocator'))
    with pytest.raises(MemoryError) as caught:runtime.__exit__(None,None,None)
    assert caught.value.runtime_shutdown_error['code']=='runtime_shutdown_failed'


def test_multiple_cleanup_errors_are_structured_without_erasing_the_first():
    primary=MeasurementError('no PSF')
    isolation.attach_runtime_shutdown_error(primary,FrameStoreError('first'),'stage_context_close')
    isolation.attach_runtime_shutdown_error(primary,OSError('second'),'source_reader_close')
    assert primary.runtime_shutdown_error['message']=='first'
    assert primary.runtime_shutdown_error['additional_errors'][0]['message']=='second'


def test_measurement_with_secondary_system_failure_cannot_be_excluded():
    primary=MeasurementError('no PSF')
    isolation.attach_runtime_shutdown_error(primary,FrameStoreError('close failure'),'job_runtime_close')
    with pytest.raises(MeasurementError) as caught:
        isolation.partition_integration_measurements(['a'],[None],lambda *a:(_ for _ in ()).throw(primary))
    assert caught.value is primary and caught.value.runtime_shutdown_error['message']=='close failure'


@pytest.mark.parametrize('secondary',[False,True])
def test_worker_job_json_publishes_shutdown_error_separately(tmp_path,monkeypatch,secondary):
    from glass import wbpp_independent as worker
    from glass.engine import wbpp_gpu
    prepared=tmp_path/'input.json'
    prepared.write_text(json.dumps({'request':{'output_dir':str(tmp_path)},'manifest':{'frames':[]}}),encoding='utf8')
    (tmp_path/worker.JOB_FILE).write_text(json.dumps({'status':'running'}),encoding='utf8')
    class Writer:
        def __init__(self,path,job):self.path,self.job=path,job
        def progress(self,*a):pass
        def write(self):self.path.write_text(json.dumps(self.job),encoding='utf8')
    monkeypatch.setattr(worker,'_ProgressWriter',Writer)
    monkeypatch.setattr(worker,'_require_independent_backend',lambda *a:None)
    monkeypatch.setattr(worker,'_snapshot_inputs',lambda *a:None)
    monkeypatch.setattr(wbpp_gpu,'backend_status',lambda:{'module_path':str(prepared)})
    error=MeasurementError('original data failure')
    if secondary:
        runtime=runtime_with_failures(shutdown=FrameStoreError('background frame-store operation failed'))
        runtime.__exit__(type(error),error,None)
    monkeypatch.setattr(worker,'_execute',lambda *a:(_ for _ in ()).throw(error))
    monkeypatch.setattr(sys,'argv',['worker',str(prepared)])
    assert worker._main()==1
    job=json.loads((tmp_path/worker.JOB_FILE).read_text())
    assert job['status']=='failed' and job['error']['code']=='measurement_failed'
    assert ('runtime_shutdown_error' in job)==secondary
    if secondary:assert job['runtime_shutdown_error']['exception_type']=='FrameStoreError'
