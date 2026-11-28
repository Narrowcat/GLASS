"""No payload hashing by default, including references and persistence."""
from types import SimpleNamespace
import os
from pathlib import Path

import numpy as np
import pytest

from glass import wbpp_independent as worker, wbpp_staged as staged
from glass.engine import wbpp_frame_store as fs
from tests.test_wbpp_frame_store import make_store, key


def forbidden(*a,**kw):
    pytest.fail('Data SHA must not be computed')


def test_default_snapshot_and_reference_never_hash_pixels(tmp_path,monkeypatch):
    path=tmp_path/'reference.npy';pixels=np.ones((8,8),np.float32);np.save(path,pixels)
    raw={'id':'F1','path':str(path)};external={'path':str(path)}
    monkeypatch.setattr(worker,'_hash',forbidden)
    worker._snapshot_inputs({'manifest':{'frames':[raw]},'external_inputs':[external]})
    assert raw['checksum_optional'] is None and external['checksum_optional'] is None
    result,receipt=worker._read_reference(str(path),expected=external)
    np.testing.assert_array_equal(result,pixels)
    assert receipt['sha256'] is None


def test_explicit_master_does_not_scan_payload_by_default(tmp_path,monkeypatch):
    path=tmp_path/'bias.npy';np.save(path,np.ones((4,4),np.float32))
    monkeypatch.setattr(staged,'digest',forbidden)
    groups=staged.prepare_masters({'master_inputs':{'bias':{'path':str(path),'state':'integrated'}}},
        {'shape':[4,4],'group_type':'light'},[])
    assert groups[0]['external_master']['path']==str(path)
    assert 'sha256' not in groups[0]['external_master']


def test_disabled_store_hashing_writes_identical_pixels_and_accepts_hardlink_metadata(tmp_path,monkeypatch):
    pixels=np.arange(128,dtype=np.float32).reshape(8,16);path=tmp_path/'source.npy';np.save(path,pixels)
    with make_store(tmp_path/'cache',hash_payloads=False) as store:
        handle=store.register_source(key('F1'),path,fs.FrameSpec.from_array(pixels))
        monkeypatch.setattr(fs,'hashlib',SimpleNamespace(sha256=forbidden))
        os.link(path,tmp_path/'same_pixels.npy')
        result=store.request_save(handle,tmp_path/'output.npy').result(3)
        assert result.byte_hash is None
        np.testing.assert_array_equal(np.load(result.path),pixels)


def test_producer_publish_does_not_rescan_calibrated_arrays(tmp_path,monkeypatch):
    path=tmp_path/'calibrated/F1.npy';path.parent.mkdir();np.save(path,np.ones((8,8),np.float32))
    original=staged.digest
    def metadata_only(path):
        assert Path(path).suffix!='.npy','Producer publication reopened a pixel payload for SHA'
        return original(path)
    monkeypatch.setattr(staged,'digest',metadata_only)
    prepared={'request':{'processing':{'mode':'calibrate_only','identity':{'target':'T','field':'F','channel':'H'}},
                         'options':{},'wbpp_parameters':{}},
        'manifest':{'frames':[{'id':'F1','path':'source.fits','exposure_s':600}]},
        'light_groups':[{'frame_ids':['F1'],'parameters':{}}],'post_groups':[{'parameters':{}}]}
    result={'frames':{'F1':str(path)},'calibration_audits':{'F1':{}},'masters':{}}
    staged.publish_manifest(prepared,result,tmp_path)
    import json
    assert json.loads((tmp_path/'stage_manifest.json').read_text())['frames'][0]['image']['sha256'] is None
