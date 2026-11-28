"""Existing checkpoint/original backings do not bypass reusable RAM."""
import numpy as np

from glass.engine.wbpp_frame_store import FrameKey, FrameSpec
from tests.test_wbpp_frame_store import make_store


def test_clean_backed_device_frame_demotes_to_ram_and_rehydrates_without_disk(tmp_path):
    arrays = [np.arange(16, dtype=np.float32).reshape(4, 4)+i for i in range(3)]
    with make_store(tmp_path / 'cache', gpu_budget_bytes=64, ram_budget_bytes=64) as store:
        handles=[]
        for i,array in enumerate(arrays):
            path=tmp_path/f'original-{i}.npy'
            np.save(path,array)
            handles.append(store.register_source(FrameKey(str(i),0,'npy-exact'),path,FrameSpec.from_array(array)))
        with store.acquire_device(handles[0]):
            pass
        with store.acquire_device(handles[1]):
            pass
        assert store.status(handles[0])['host_resident']
        assert store.stats()['ram_peak_bytes']==64
        before=store.stats()['bytes_disk_read']
        with store.acquire_device(handles[0]) as tensor:
            np.testing.assert_array_equal(tensor.bytes,arrays[0].view(np.uint8).reshape(-1))
        assert store.stats()['bytes_disk_read']==before
        assert store.stats()['bytes_temp_write']==0


def test_full_ram_recycles_clean_copies_without_rewriting_originals(tmp_path):
    with make_store(tmp_path / 'cache',gpu_budget_bytes=64,ram_budget_bytes=64) as store:
        handles=[]
        for i in range(5):
            path=tmp_path/f'original-{i}.npy'
            array=np.full((4,4),i,np.float32)
            np.save(path,array)
            handles.append(store.register_source(FrameKey(str(i),0,'npy-exact'),path,FrameSpec.from_array(array)))
        for handle in handles:
            with store.acquire_device(handle):
                pass
        assert store.stats()['ram_peak_bytes']==64
        assert store.stats()['bytes_temp_write']==0
        assert store.stats()['ram_live_bytes']<=64
        assert all((tmp_path/f'original-{i}.npy').exists() for i in range(5))
        assert any(e['event']=='evict_redundant_ram' for e in store.stats()['events'])
