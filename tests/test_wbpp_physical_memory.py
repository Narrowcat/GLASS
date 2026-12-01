import ctypes
from types import SimpleNamespace

import pytest

from glass.engine.wbpp_physical_memory import (
    NvmlCapacity, PhysicalMemoryUnavailable, _pci, initial_physical_capacity,
    startup_safety_bytes, wddm_reservation_cap,
)


class Function:
    def __init__(self, operation):
        self.operation = operation

    def __call__(self, *args):
        return self.operation(*args)


@pytest.mark.parametrize('total,expected', [(8 * 1024**3, 3 * 1024**3 // 2),
    (16 * 1024**3, 3 * 1024**3 // 2), (96 * 1024**3, 96 * 1024**3 * 8 // 100)])
def test_startup_margin_leaves_physical_headroom(total, expected):
    assert startup_safety_bytes({'physical': {'total_bytes': total}}) == expected


def test_desktop_4060_quota_fits_lps_without_physical_overcommit():
    from glass.engine.wbpp_frame_store import GPU_ARENA_GRANULARITY
    free, total, lps_peak = 5431443456, 8585740288, 3472913280
    safety = startup_safety_bytes({'physical': {'total_bytes': total}})
    aligned = (free - safety) // GPU_ARENA_GRANULARITY * GPU_ARENA_GRANULARITY
    assert lps_peak < aligned
    assert aligned + safety <= free
    assert free - 2 * 1024**3 < lps_peak


def library(*, free=4, used=92, total=96, query_error=0, identity_error=0):
    calls = []

    def pci(identity, handle):
        calls.append(('pci', identity))
        handle._obj.value = 123
        return identity_error

    def uuid(handle, output, size):
        assert handle.value == 123
        output.value = b'GPU-test-identity'
        return 0

    def memory(handle, output):
        assert handle.value == 123
        calls.append(('memory',))
        output._obj.total, output._obj.free, output._obj.used = total, free, used
        return query_error

    fake = SimpleNamespace(
        nvmlInit_v2=Function(lambda: calls.append(('init',)) or 0),
        nvmlShutdown=Function(lambda: calls.append(('shutdown',)) or 0),
        nvmlDeviceGetHandleByPciBusId_v2=Function(pci),
        nvmlDeviceGetUUID=Function(uuid),
        nvmlDeviceGetMemoryInfo=Function(memory),
    )
    return fake, calls


@pytest.mark.parametrize('value', ['0000:01:00.0', '00000000:01:00.0'])
def test_matches_cuda_pci_identity_and_closes_once(value):
    fake, calls = library()
    with NvmlCapacity(value, loader=lambda: fake) as query:
        info = query.snapshot()
        assert info['free_bytes'] == 4
        assert info['uuid'] == 'GPU-test-identity'
        assert info['pci_bus_id'] == '00000000:01:00.0'
    query.close()
    assert calls == [('init',), ('pci', b'00000000:01:00.0'), ('memory',), ('shutdown',)]


@pytest.mark.parametrize('physical,cuda,expected', [(4, 93, 4), (93, 4, 4), (0, 93, 0)])
def test_external_pressure_never_reverts_to_cuda_only_capacity(physical, cuda, expected):
    fake, calls = library(free=physical, used=96-physical)
    result, audit = initial_physical_capacity(
        {'pci_bus_id': '0000:01:00.0', 'free_bytes': cuda},
        provider=lambda identity: NvmlCapacity(identity, loader=lambda: fake),
    )
    assert result == expected
    assert audit['physical']['source'] == 'nvml'
    assert audit['cuda']['free_bytes'] == cuda
    assert calls[-1] == ('shutdown',)


@pytest.mark.parametrize('values', [dict(query_error=3), dict(free=97), dict(used=97), dict(total=0)])
def test_query_failure_and_invalid_counters_do_not_overestimate(values):
    fake, calls = library(**values)
    with pytest.raises(PhysicalMemoryUnavailable):
        with NvmlCapacity('0000:01:00.0', loader=lambda: fake) as query:
            query.snapshot()
    assert calls[-1] == ('shutdown',)


def test_device_matching_failure_releases_nvml_initialization():
    fake, calls = library(identity_error=6)
    with pytest.raises(PhysicalMemoryUnavailable, match='match CUDA PCI device'):
        NvmlCapacity('0000:01:00.0', loader=lambda: fake)
    assert calls[-1] == ('shutdown',)


@pytest.mark.parametrize('value', ['', '0', 'GPU-UUID', '0000:01:00.8', '0000:01:00.0\n'])
def test_rejects_ambiguous_device_identity(value):
    with pytest.raises(PhysicalMemoryUnavailable):
        _pci(value)


def test_missing_native_identity_cannot_silently_use_reported_free():
    with pytest.raises(PhysicalMemoryUnavailable, match='identity support'):
        initial_physical_capacity({'free_bytes': 93})


@pytest.mark.parametrize('raw_model,expected', [(0, 'wddm'), (1, 'tcc')])
def test_nvml_snapshot_records_driver_model_audit_field(raw_model, expected):
    fake, _ = library()
    def driver_model(handle, current, pending):
        assert handle.value == 123
        current._obj.value = raw_model
        pending._obj.value = raw_model
        return 0
    fake.nvmlDeviceGetDriverModel = Function(driver_model)
    with NvmlCapacity('0000:01:00.0', loader=lambda: fake) as query:
        assert query.snapshot()['driver_model'] == expected


def _wddm_audit(*, driver_model='wddm', uuid='GPU-6d58cfe5-b92f-2f37-c0a3-6d746995c0fe',
                pci_device_id=0x2BB110DE, pci_subsystem_id=0x204B10DE, total_bytes=102641958912):
    phys = {
        'source': 'nvml',
        'uuid': uuid,
        'total_bytes': total_bytes,
        'free_bytes': 96000000000,
        'used_bytes': total_bytes - 96000000000,
        'pci_device_id': pci_device_id,
        'pci_subsystem_id': pci_subsystem_id,
    }
    if driver_model is not None:
        phys['driver_model'] = driver_model
    return {'physical': phys}


def _dxgi_entry(*, index=0, luid='128fded600000000', vendor_id=0x10DE, device_id=0x2BB1,
                subsys_id=0x204B10DE, dedicated=101291393024, avail_res=50377261056):
    return {
        'index': index,
        'description': 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition',
        'luid': luid,
        'vendor_id': vendor_id,
        'device_id': device_id,
        'subsys_id': subsys_id,
        'dedicated_video_memory_bytes': dedicated,
        'flags': 0,
        'local': {
            'Budget': 100486086656,
            'CurrentUsage': 0,
            'AvailableForReservation': avail_res,
            'CurrentReservation': 0,
        },
    }


def test_wddm_reservation_cap_returns_none_for_tcc_or_missing_driver_model():
    assert wddm_reservation_cap(_wddm_audit(driver_model='tcc')) is None
    assert wddm_reservation_cap(_wddm_audit(driver_model=None)) is None
    assert wddm_reservation_cap({}) is None


def test_nvml_snapshot_records_pci_ids_when_available():
    fake, _ = library()

    def pci_info(handle, out):
        assert handle.value == 123
        out._obj.pciDeviceId = 0x2BB110DE
        out._obj.pciSubSystemId = 0x204B10DE
        return 0

    fake.nvmlDeviceGetPciInfo_v3 = Function(pci_info)
    with NvmlCapacity('0000:01:00.0', loader=lambda: fake) as query:
        snap = query.snapshot()
    assert snap['pci_device_id'] == 0x2BB110DE
    assert snap['pci_subsystem_id'] == 0x204B10DE


def test_wddm_reservation_cap_unique_luid_match_and_duplicate_dxgi_regression():
    from glass.engine.wbpp_frame_store import GPU_ARENA_GRANULARITY
    # Real-world regression: DXGI lists the same GPU twice with identical DeviceId/SubSysId/Dedicated
    # and different LUIDs (e.g. index 0 vs index 2 on 13700 RTX 5080, or index 0 vs 1 on PRO 6000).
    adapters = [
        _dxgi_entry(index=0, luid='de06020000000000', device_id=0x2C02, subsys_id=0x209610DE,
                    dedicated=16849567744, avail_res=9 * 1024**3),
        _dxgi_entry(index=1, luid='6b44010000000000', device_id=0x2803, subsys_id=0x161210DE,
                    dedicated=16800000000, avail_res=8 * 1024**3),
        _dxgi_entry(index=2, luid='1d32010000000000', device_id=0x2C02, subsys_id=0x209610DE,
                    dedicated=16849567744, avail_res=8107589632),
    ]
    audit = _wddm_audit(uuid='GPU-fee528c1-0000-0000-0000-000000000000',
                        pci_device_id=0x2C0210DE, pci_subsystem_id=0x209610DE, total_bytes=17191403520)
    res = wddm_reservation_cap(
        audit,
        cuda_luid_query=lambda u: [{'ordinal': 0, 'uuid': u, 'luid': '1d32010000000000', 'node_mask': 1}],
        dxgi_query=lambda: adapters,
    )
    expected = ((8107589632 - 1024**3) // GPU_ARENA_GRANULARITY) * GPU_ARENA_GRANULARITY
    assert res['cap_bytes'] == expected
    assert res['dxgi_adapter']['index'] == 2
    assert res['dxgi_adapter']['luid'] == '1d32010000000000'
    assert res['dxgi_adapter']['dedicated_minus_nvml_total'] == 16849567744 - 17191403520
    assert res['dxgi_candidate_luids'] == ['de06020000000000', '6b44010000000000', '1d32010000000000']
    assert set(res['dxgi_local']) == {'Budget', 'CurrentUsage', 'AvailableForReservation', 'CurrentReservation'}


def test_wddm_reservation_cap_rejects_failures_and_inconsistencies_with_reason():
    audit = _wddm_audit()
    # 1. CUDA query raises
    r1 = wddm_reservation_cap(audit, cuda_luid_query=lambda _: (_ for _ in ()).throw(RuntimeError('boom')),
                              dxgi_query=lambda: [_dxgi_entry()])
    assert r1['cap_bytes'] is None and 'cuda_luid_query_failed' in r1['reason']
    # 2. CUDA UUID zero / multiple matches
    r2 = wddm_reservation_cap(audit, cuda_luid_query=lambda _: [], dxgi_query=lambda: [_dxgi_entry()])
    assert r2['cap_bytes'] is None and r2['reason'] == 'cuda_uuid_not_found'
    r2m = wddm_reservation_cap(audit, cuda_luid_query=lambda u: [{'ordinal': 0, 'luid': '128fded600000000'},
                                                                 {'ordinal': 1, 'luid': 'e500020000000000'}],
                               dxgi_query=lambda: [_dxgi_entry()])
    assert r2m['cap_bytes'] is None and r2m['reason'] == 'multiple_cuda_uuid_matches'
    # 3. DXGI LUID not found / duplicate LUID
    ok_cuda = lambda u: [{'ordinal': 0, 'uuid': u, 'luid': '128fded600000000', 'node_mask': 1}]
    r3 = wddm_reservation_cap(audit, cuda_luid_query=ok_cuda,
                              dxgi_query=lambda: [_dxgi_entry(luid='ffffffff00000000')])
    assert r3['cap_bytes'] is None and r3['reason'] == 'dxgi_luid_not_found'
    r3m = wddm_reservation_cap(audit, cuda_luid_query=ok_cuda,
                               dxgi_query=lambda: [_dxgi_entry(index=0), _dxgi_entry(index=1)])
    assert r3m['cap_bytes'] is None and r3m['reason'] == 'multiple_dxgi_luid_matches'
    # 4. PCI identity mismatch (DeviceId / SubSysId / VendorId)
    r4 = wddm_reservation_cap(audit, cuda_luid_query=ok_cuda,
                              dxgi_query=lambda: [_dxgi_entry(device_id=0x9999)])
    assert r4['cap_bytes'] is None and r4['reason'] == 'dxgi_pci_identity_mismatch'
    # 5. AvailableForReservation <= 1 GiB margin
    r5 = wddm_reservation_cap(audit, cuda_luid_query=ok_cuda,
                              dxgi_query=lambda: [_dxgi_entry(avail_res=1024**3)])
    assert r5['cap_bytes'] is None and r5['reason'] == 'available_for_reservation_below_margin'


def test_wddm_reservation_cap_headless_probed_and_display_policies():
    from glass.engine.wbpp_frame_store import GPU_ARENA_GRANULARITY
    ok_cuda = lambda u: [{'ordinal': 0, 'uuid': u, 'luid': '128fded600000000', 'node_mask': 1}]

    # 1. Pure compute GPU (display_active=False, has_dwm=False, e.g. secondary 4060 Ti): DXGI Budget - occupied - margin.
    headless_audit = _wddm_audit(total_bytes=96 * 1024**3)
    headless_audit['physical']['display_active'] = False
    headless_audit['physical']['has_dwm'] = False
    occupied = headless_audit['physical']['used_bytes']
    r_headless = wddm_reservation_cap(
        headless_audit,
        cuda_luid_query=ok_cuda,
        dxgi_query=lambda: [_dxgi_entry(avail_res=47 * 1024**3)],
    )
    expected_headless = ((100486086656 - occupied - 1024**3) // GPU_ARENA_GRANULARITY) * GPU_ARENA_GRANULARITY
    assert r_headless['policy'] == 'dxgi_budget_headless'
    assert r_headless['cap_bytes'] == expected_headless

    # 2. IDD headless workstation (display_active=False, has_dwm=True, fast probe): unlocks DXGI Budget.
    idd_audit = _wddm_audit(total_bytes=96 * 1024**3)
    idd_audit['physical']['display_active'] = False
    idd_audit['physical']['has_dwm'] = True
    r_idd = wddm_reservation_cap(
        idd_audit,
        cuda_luid_query=ok_cuda,
        dxgi_query=lambda: [_dxgi_entry(avail_res=47 * 1024**3)],
        over_reservation_probe=lambda *_: {'fast': True, 'commit_s': 0.45},
    )
    assert r_idd['policy'] == 'dxgi_budget_probed_fast'
    assert r_idd['cap_bytes'] == expected_headless

    # 3. Primary desktop GPU in DPMS monitor standby (display_active=False, has_dwm=True, slow probe): falls back to reservation - margin.
    dpms_audit = _wddm_audit(total_bytes=16 * 1024**3)
    dpms_audit['physical']['display_active'] = False
    dpms_audit['physical']['has_dwm'] = True
    r_dpms = wddm_reservation_cap(
        dpms_audit,
        cuda_luid_query=ok_cuda,
        dxgi_query=lambda: [_dxgi_entry(avail_res=8 * 1024**3)],
        over_reservation_probe=lambda *_: {'fast': False, 'commit_s': 4.9},
    )
    assert r_dpms['policy'] == 'dxgi_available_for_reservation'
    assert r_dpms['cap_bytes'] == 7 * 1024**3

    # 4. Active display WDDM GPU (display_active=True, e.g. primary desktop RTX 5080): uses AvailableForReservation - margin.
    disp_audit = _wddm_audit(total_bytes=16 * 1024**3)
    disp_audit['physical']['display_active'] = True
    r_disp = wddm_reservation_cap(
        disp_audit,
        cuda_luid_query=ok_cuda,
        dxgi_query=lambda: [_dxgi_entry(avail_res=8 * 1024**3)],
    )
    assert r_disp['policy'] == 'dxgi_available_for_reservation'
    assert r_disp['cap_bytes'] == 7 * 1024**3
