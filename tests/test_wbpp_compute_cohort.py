"""Lease lifetime and ordered failures of the independent compute dispatcher."""
from types import SimpleNamespace
import sys
import threading
import time

import pytest

from glass.engine import wbpp_compute_cohort as cohort


class Store:
    gpu_budget_bytes=1024
    def __init__(self):self.owner=threading.get_ident()
    def budget_info(self):
        assert threading.get_ident()==self.owner
        return dict(gpu_budget_bytes=1024,gpu_workspace_bytes=0,gpu_producer_bytes=0,
                    gpu_pending_retirement_bytes=0,gpu_pending_workspace_bytes=0)


class Runtime:
    def __init__(self):self.store=Store();self.lease_active=False;self.calls=[]
    def produce(self,stage,inputs,outputs,producer,*,scratch_bytes,reclaim_output_on_pressure=False):
        assert reclaim_output_on_pressure
        assert threading.get_ident()==self.store.owner and not outputs
        self.calls.append((stage,scratch_bytes))
        self.lease_active=True
        try:
            value=producer({k:SimpleNamespace(active=lambda:self.lease_active) for k in inputs},None)
            assert not value.tensors
            return {},value.detail
        finally:self.lease_active=False


def handles(n):
    return [SimpleNamespace(key=SimpleNamespace(source_id=str(i)),spec=SimpleNamespace(nbytes=1)) for i in range(n)]


def test_capability_inspection_never_loads_native(monkeypatch):
    monkeypatch.delitem(sys.modules,'_glass_wbpp_native',raising=False)
    assert not cohort.supported()
    monkeypatch.setitem(sys.modules,'_glass_wbpp_native',SimpleNamespace(cuda_compute_stream_mode='per_thread'))
    assert cohort.supported()


def test_cpu_worker_never_operates_owner_and_results_stay_in_input_order():
    runtime=Runtime();gate=threading.Barrier(4)
    def worker(i,tensor):
        assert threading.get_ident()!=runtime.store.owner and tensor.active()
        gate.wait(timeout=5);time.sleep(.002*(3-i))
        assert tensor.active()
        return i
    result=cohort.run(runtime,handles(4),[20]*4,worker,stage='test')
    assert result==[0,1,2,3] and not runtime.lease_active
    assert runtime.calls==[('test:0',80)]


def test_fatal_error_waits_for_other_worker_before_input_lease_exit():
    runtime=Runtime();gate=threading.Barrier(2);finished=threading.Event()
    def worker(i,tensor):
        gate.wait(timeout=5)
        if i==0:raise RuntimeError('native compute failed')
        time.sleep(.02);assert tensor.active();finished.set();return 1
    with pytest.raises(RuntimeError,match='native compute failed'):
        cohort.run(runtime,handles(2),[20]*2,worker,stage='test',max_workers=2)
    assert finished.is_set() and not runtime.lease_active


def test_scientific_failure_does_not_drop_other_frames_or_keep_worker_traceback():
    class ScientificError(RuntimeError):pass
    runtime=Runtime()
    def worker(i,tensor):
        assert tensor.active()
        if i==1:raise ScientificError('invalid scientific frame')
        return i
    result=cohort.run(runtime,handles(3),[20]*3,worker,stage='test',scientific_errors=(ScientificError,))
    assert result[0]==0 and result[2]==2
    assert isinstance(result[1],ScientificError) and result[1].__traceback__ is None


def test_arena_pressure_leaves_the_producer_so_the_runtime_can_replay():
    runtime=Runtime();finished=threading.Event()
    def worker(i,tensor):
        if i==0:raise MemoryError('fixed_gpu_arena_exhausted: requested=8 available=16 largest=4')
        finished.set();return 1
    with pytest.raises(MemoryError,match='fixed_gpu_arena_exhausted'):
        cohort.run(runtime,handles(2),[20]*2,worker,stage='test',max_workers=2)
    assert finished.is_set() and not runtime.lease_active


def test_eight_worker_detection_keeps_order_and_scientific_failures():
    class ScientificError(RuntimeError): pass
    runtime = Runtime()
    def worker(i, tensor):
        assert tensor.active()
        if i == 2: raise ScientificError('one bad frame')
        return i
    result = cohort.run(runtime, handles(19), [20]*19, worker, stage='test', max_workers=8,
                        scientific_errors=(ScientificError,))
    assert [v for v in result if not isinstance(v, BaseException)] == [i for i in range(19) if i != 2]
    assert isinstance(result[2], ScientificError) and result[2].__traceback__ is None
    assert len(runtime.calls) == 3 and not runtime.lease_active
