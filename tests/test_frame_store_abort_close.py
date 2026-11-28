from concurrent.futures import CancelledError, ThreadPoolExecutor
import threading
import json

import numpy as np
import pytest

from glass.api import GlassAPIError
from glass.engine.wbpp_job_runtime import JobRuntime
from glass.engine.wbpp_frame_store import FrameStoreError
from glass.wbpp_frame_isolation import attach_runtime_shutdown_error
from tests.test_wbpp_frame_store import make_store, key, eventually


def pending_required(tmp_path, monkeypatch, running_error=None):
    store=make_store(tmp_path/'cache',writer_workers=1)
    gate,entered=threading.Event(),threading.Event()
    original=store._write_npy
    def blocked(*args,**kwargs):
        entered.set()
        assert gate.wait(3)
        if running_error is not None:raise running_error
        return original(*args,**kwargs)
    monkeypatch.setattr(store,'_write_npy',blocked)
    handles=[store.publish_host(key(str(i)),np.arange(8,dtype=np.float32)) for i in range(2)]
    first=store.request_save(handles[0],tmp_path/'first.npy',required=True)
    assert entered.wait(3)
    second=store.request_save(handles[1],tmp_path/'second.npy',required=True)
    return store,first,second,gate


def primary_abort(tmp_path,store,second,gate):
    runtime=JobRuntime(store,output_dir=tmp_path/'runtime')
    primary=GlassAPIError('insufficient_frames','Not enough valid selected frames')
    def release():
        try:eventually(lambda:second.future.cancelled())
        finally:gate.set()
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(release)
        runtime.__exit__(type(primary),primary,None)
        future.result(3)
    return primary


def test_insufficient_frames_abort_cancel_is_not_system_failure(tmp_path,monkeypatch):
    store,first,second,gate=pending_required(tmp_path,monkeypatch)
    primary=primary_abort(tmp_path,store,second,gate)
    assert first.result().path.exists() and second.future.cancelled()
    assert store.stats()['closed'] and store.stats()['ram_live_bytes']==0
    assert not hasattr(primary,'runtime_shutdown_error'),repr(getattr(primary,'runtime_shutdown_error',None))
    assert store.stats()['expected_abort_cancelled_required']==1


@pytest.mark.parametrize('running_error',[OSError(28,'disk full'),RuntimeError('CUDA transfer failed'),CancelledError('writer raised CancelledError')])
def test_real_running_failures_remain_system_errors_during_abort(tmp_path,monkeypatch,running_error):
    store,first,second,gate=pending_required(tmp_path,monkeypatch,running_error)
    primary=primary_abort(tmp_path,store,second,gate)
    assert second.future.cancelled() and not first.future.cancelled()
    record=primary.runtime_shutdown_error
    assert record['code']=='runtime_shutdown_failed'
    serial=json.dumps(record)
    assert type(running_error).__name__ in serial and str(running_error) in serial
    assert store.stats()['closed']


def test_preexisting_external_required_cancel_is_not_excused(tmp_path,monkeypatch):
    store,first,second,gate=pending_required(tmp_path,monkeypatch)
    assert second.future.cancel()
    primary=primary_abort(tmp_path,store,second,gate)
    assert primary.runtime_shutdown_error['code']=='runtime_shutdown_failed'
    assert 'CancelledError' in json.dumps(primary.runtime_shutdown_error)


def test_public_store_cancel_remains_strict_by_default(tmp_path,monkeypatch):
    store,first,second,gate=pending_required(tmp_path,monkeypatch)
    with ThreadPoolExecutor(1) as pool:
        close=pool.submit(store.close,True,3)
        eventually(lambda:second.future.cancelled());gate.set()
        with pytest.raises(FrameStoreError) as caught:close.result(3)
    assert isinstance(caught.value.__cause__,CancelledError)


def test_abort_timeout_keeps_running_ownership_and_retry_remembers_own_cancel(tmp_path,monkeypatch):
    store,first,second,gate=pending_required(tmp_path,monkeypatch)
    try:
        with pytest.raises(TimeoutError):store.close(cancel=True,timeout=.01,allow_cancelled_required=True)
        assert second.future.cancelled() and not store.stats()['closed']
        assert store.stats()['ram_live_bytes']>0
    finally:gate.set()
    store.close(cancel=True,timeout=3,allow_cancelled_required=True)
    assert store.stats()['closed'] and store.stats()['expected_abort_cancelled_required']==1


def test_shutdown_cause_chain_is_bounded_and_preserves_errno():
    primary=GlassAPIError('insufficient_frames','few frames')
    try:
        try:raise OSError(28,'disk full')
        except OSError as io:raise FrameStoreError('background failed') from io
    except FrameStoreError as error:attach_runtime_shutdown_error(primary,error,'frame_store_close')
    cause=primary.runtime_shutdown_error['cause_chain'][0]
    assert cause['exception_type']=='OSError' and cause['errno']==28
