"""Bounded background upload ownership, capacity, errors and cancellation."""
import threading
import time

import numpy as np
import pytest

from tests.test_wbpp_frame_store_mover import make_store, register, sources, value_of, FRAME
from tests.test_wbpp_frame_store import FakeBackend, eventually, key
from glass.engine.wbpp_frame_store import FrameSpec, FrameStoreError


def test_roomy_device_skips_whole_host_array_on_background_workers(tmp_path):
    with make_store(tmp_path,adaptive_transfers=True,gpu_budget_bytes=8*FRAME,ram_budget_bytes=0) as store:
        handles=register(store,sources(tmp_path,4));main=threading.get_ident();seen=[]
        original=store._load_device
        def load(entry,**kw):
            seen.append(threading.get_ident());return original(entry,**kw)
        store._load_device=load
        store._load_host=lambda *a,**kw:pytest.fail('direct input must not allocate whole RAM plane')
        store.set_wanted(handles)
        eventually(lambda:all(store.status(h)['compute_ready'] and store.status(h)['device_resident'] for h in handles))
        for i,h in enumerate(handles):
            with store.acquire_device(h) as tensor:assert value_of(tensor)==i
        stats=store.stats()
        assert store.mover_enabled and main not in seen
        assert stats['direct_source_uploads']>=1 and stats['ram_peak_bytes']==0
        assert stats['tier_timing']['hydrate_device_from_backing']['count']==4
        assert stats['bytes_h2d']==stats['bytes_disk_read']==4*FRAME


def test_workspace_reserve_keeps_future_inputs_in_ram(tmp_path):
    with make_store(tmp_path,adaptive_transfers=True,gpu_budget_bytes=4*FRAME,ram_budget_bytes=4*FRAME) as store:
        handles=register(store,sources(tmp_path,3))
        store.set_prefetch_reserve(3*FRAME,reset=True);store.set_wanted(handles)
        eventually(lambda:all(store.status(h)['device_resident'] or store.status(h)['host_resident'] for h in handles))
        assert sum(store.status(h)['device_resident'] for h in handles)==1
        assert store.stats()['gpu_peak_bytes']<=FRAME
        store.set_prefetch_reserve(0,reset=True)
        eventually(lambda:all(store.status(h)['device_resident'] for h in handles))


def test_quiet_uploads_keep_ram_staging_available(tmp_path):
    with make_store(tmp_path,adaptive_transfers=True) as store:
        handle=register(store,sources(tmp_path,1))[0]
        with store.quiet_uploads():
            store.set_wanted([handle]);eventually(lambda:store.status(handle)['host_resident'])
            assert not store.status(handle)['device_resident']
            assert store.stats()['direct_source_uploads']==0
        eventually(lambda:store.status(handle)['device_resident'])


def test_direct_uploads_are_bounded_by_device_and_worker_capacity(tmp_path):
    backend=FakeBackend();gate=threading.Event();entered=threading.Event();original=backend.upload_bytes
    def upload(*args):
        entered.set();gate.wait(5);return original(*args)
    backend.upload_bytes=upload
    with make_store(tmp_path,adaptive_transfers=True,gpu_budget_bytes=2*FRAME,ram_budget_bytes=8*FRAME,
                    prefetch_workers=4,backend=backend) as store:
        handles=register(store,sources(tmp_path,6));store.set_wanted(handles)
        try:
            assert entered.wait(2)
            assert store.stats()['gpu_peak_bytes']<=2*FRAME
            with store._cv:assert store._mover_reads<=4
        finally:gate.set()
        for i,h in enumerate(handles):
            store.set_wanted(handles[i+1:i+3])
            with store.acquire_device(h) as tensor:assert value_of(tensor)==i
        assert store.stats()['gpu_peak_bytes']<=2*FRAME
        assert store.stats()['ram_peak_bytes']<=8*FRAME


def test_cancel_queued_direct_upload_refunds_reserved_gpu_bytes(tmp_path):
    gate=threading.Event()
    with make_store(tmp_path,adaptive_transfers=True,prefetch_workers=1) as store:
        blocker=store._prefetch.submit(gate.wait,5)
        handle=register(store,sources(tmp_path,1))[0];store.set_wanted([handle])
        try:
            eventually(lambda:bool(store._prefetch_futures))
            with store._cv:
                store._wanted=()
                future=store._prefetch_futures[-1]
                assert future.cancel()
            eventually(lambda:store.budget_info()['gpu_live_bytes']==0)
            assert not store._lookup(handle).loading
            assert store._mover_reads==0
        finally:gate.set();blocker.result(5)


def test_discard_while_direct_uploading_releases_completed_tensor(tmp_path):
    gate=threading.Event();entered=threading.Event();backend=FakeBackend();original=backend.upload_bytes
    def upload(*args):entered.set();gate.wait(5);return original(*args)
    backend.upload_bytes=upload
    with make_store(tmp_path,adaptive_transfers=True,backend=backend) as store:
        handle=register(store,sources(tmp_path,1))[0];store.set_wanted([handle])
        try:
            assert entered.wait(2);store.discard(handle)
        finally:gate.set()
        eventually(lambda:not store._lookup(handle,allow_discarded=True).loading)
        eventually(lambda:store.budget_info()['gpu_live_bytes']==0)
        assert not store.status(handle)['device_resident']


def test_fragmented_direct_allocation_falls_back_to_staged_upload(tmp_path):
    backend=FakeBackend();original=backend.allocate;calls=[]
    def allocate(*args):
        calls.append(1)
        if len(calls)==1:raise MemoryError('fixed_gpu_arena_exhausted: requested=16 available=32 largest=8')
        return original(*args)
    backend.allocate=allocate
    with make_store(tmp_path,adaptive_transfers=True,backend=backend) as store:
        handle=register(store,sources(tmp_path,1))[0]
        with store.acquire_device(handle) as tensor:assert value_of(tensor)==0
        stats=store.stats()
        assert stats['direct_source_fallbacks']==1 and stats['direct_source_uploads']==0
        assert stats['tier_timing']['hydrate_device_from_ram']['count']==1
        assert stats['gpu_peak_bytes']<=store.gpu_budget_bytes


def test_direct_reader_failure_reaches_consumer_and_refunds_allocation(tmp_path):
    with make_store(tmp_path,adaptive_transfers=True) as store:
        handle=register(store,sources(tmp_path,1))[0]
        def fail(*a,**kw):raise OSError('injected source read error')
        store._chunks=fail
        with pytest.raises(OSError,match='source read error'):
            with store.acquire_device(handle):pass
        store.set_wanted(())
        eventually(lambda:store.budget_info()['gpu_live_bytes']==0)


def test_whole_frame_only_reader_keeps_original_host_admission(tmp_path):
    path=tmp_path/'input.bin';path.write_bytes(b'example');seen=[]
    def reader(path):seen.append(path);return np.full((2,2),7,np.float32)
    with make_store(tmp_path,adaptive_transfers=True) as store:
        h=store.register_source(key('whole'),path,FrameSpec((2,2),np.float32),reader=reader)
        with store.acquire_device(h) as tensor:assert value_of(tensor)==7
        assert seen and store.stats()['direct_source_uploads']==0
        assert store.stats()['tier_timing']['hydrate_device_from_ram']['count']==1


@pytest.mark.parametrize('flag',[True,False])
def test_contract_preserves_independent_transfer_feature_flag(tmp_path,flag):
    from glass.wbpp_independent_contract import validate_request
    req={'api_version':'1','input_root':str(tmp_path/'input'),'output_dir':str(tmp_path/'output'),
        'wbpp_parameters':{'autocrop':False,'platesolve':False,'fitsCoordinateConvention':1,'pixelInterpolation':4},
        'options':{'scheduler':'global','mover':True,'adaptive_transfers':flag}}
    assert validate_request(req)['options']['adaptive_transfers'] is flag
