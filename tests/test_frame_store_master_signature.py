import hashlib
import os
from pathlib import Path
import threading

import numpy as np
import pytest

from glass.engine.wbpp_frame_store import FrameSpec, FrameStoreError
from tests.test_wbpp_frame_store import make_store, key


def source(tmp_path, store, verified=True):
    array=np.arange(128,dtype=np.float32).reshape(8,16)
    path=tmp_path/'master.npy';np.save(path,array)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    handle=store.register_source(key('master'),path,FrameSpec.from_array(array),
        **({'expected_sha256':digest} if verified else {}))
    return path,array,handle


def test_hardlink_ctime_change_during_checkpoint_copy_is_verified(tmp_path,monkeypatch):
    store=make_store(tmp_path/'cache',ram_budget_bytes=0)
    path,array,handle=source(tmp_path,store)
    start,gate=threading.Event(),threading.Event();original=store._write_chunks
    def chunks(entry):
        for i,row in enumerate(original(entry)):
            yield row
            if i==0:
                start.set();assert gate.wait(3)
    monkeypatch.setattr(store,'_write_chunks',chunks)
    try:
        ticket=store.request_save(handle,tmp_path/'checkpoint.npy')
        assert start.wait(3)
        before=path.stat();os.link(path,tmp_path/'new_consumer.npy');after=path.stat()
        assert before.st_ino==after.st_ino and before.st_mtime_ns==after.st_mtime_ns
        gate.set();result=ticket.result(3)
        np.testing.assert_array_equal(np.load(result.path),array)
        events=store.stats()['events']
        assert any(e['event']=='backing_metadata_change_verified' for e in events)
    finally:
        gate.set();store.close()


def test_hardlink_only_change_before_read_is_accepted_only_with_checksum(tmp_path):
    with make_store(tmp_path/'cache',ram_budget_bytes=0) as store:
        path,array,handle=source(tmp_path,store)
        os.link(path,tmp_path/'consumer.npy')
        payload=b''.join(bytes(chunk) for _,chunk in store.iter_chunks(handle))
        assert payload==array.tobytes()


def test_unverified_backing_keeps_strict_ctime_guard(tmp_path):
    with make_store(tmp_path/'cache',ram_budget_bytes=0) as store:
        path,_,handle=source(tmp_path,store,verified=False)
        os.link(path,tmp_path/'consumer.npy')
        with pytest.raises(FrameStoreError,match='backing changed'):
            list(store.iter_chunks(handle))


def test_content_change_with_restored_mtime_is_rejected(tmp_path):
    with make_store(tmp_path/'cache',ram_budget_bytes=0) as store:
        path,_,handle=source(tmp_path,store);old=path.stat()
        with path.open('r+b') as f:f.seek(128+64);f.write(b'CHNG')
        os.utime(path,ns=(old.st_atime_ns,old.st_mtime_ns))
        with pytest.raises(FrameStoreError,match='content changed'):
            list(store.iter_chunks(handle))


@pytest.mark.parametrize('kind',['mtime','size','identity'])
def test_non_ctime_changes_remain_rejected_even_with_matching_original_sha(tmp_path,kind):
    with make_store(tmp_path/'cache',ram_budget_bytes=0) as store:
        path,_,handle=source(tmp_path,store);old=path.stat()
        if kind=='mtime':os.utime(path,ns=(old.st_atime_ns,old.st_mtime_ns+1000000000))
        elif kind=='size':
            with path.open('ab') as f:f.write(b'x')
        else:
            other=tmp_path/'other.npy';other.write_bytes(path.read_bytes());os.replace(other,path);os.utime(path,ns=(old.st_atime_ns,old.st_mtime_ns))
        with pytest.raises(FrameStoreError,match='backing changed'):
            list(store.iter_chunks(handle))


def test_io_fault_during_verification_is_not_reclassified(tmp_path):
    with make_store(tmp_path/'cache',ram_budget_bytes=0) as store:
        path,_,handle=source(tmp_path,store);backing=store._catalog[handle.key].backing
        os.link(path,tmp_path/'consumer.npy')
        with path.open('rb') as stream:
            class BadRead:
                def fileno(self):return stream.fileno()
                def tell(self):return stream.tell()
                def seek(self,*a):return stream.seek(*a)
                def readinto(self,*a):raise OSError(5,'injected C read fault')
            with pytest.raises(OSError,match='injected C read fault'):
                store._verify_backing_signature(backing,BadRead(),'test')


def test_invalid_checksum_contract_rejected(tmp_path):
    with make_store(tmp_path/'cache') as store:
        path=tmp_path/'master.npy';np.save(path,np.zeros(8,np.float32))
        with pytest.raises(ValueError,match='SHA-256'):
            store.register_source(key('master'),path,FrameSpec((8,),np.float32),expected_sha256='invalid')
