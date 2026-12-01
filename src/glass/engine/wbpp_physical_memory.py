"""Whole-device physical VRAM telemetry, matched to CUDA's PCI identity.

Windows WDDM CUDA/DXGI process capacity can omit external process occupancy.
NVML is loaded from the NVIDIA driver; no Python package or NVML SDK is needed.
This module does not reserve memory or reinterpret logical workspace counters.
"""
from __future__ import annotations

import ctypes
import os
import re
import threading
import time
import uuid


class PhysicalMemoryUnavailable(RuntimeError):
    code = "physical_gpu_memory_unavailable"


class _NvmlMemory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


class _NvmlPciInfo(ctypes.Structure):
    _fields_ = [
        ("busIdLegacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("pciDeviceId", ctypes.c_uint),
        ("pciSubSystemId", ctypes.c_uint),
        ("busId", ctypes.c_char * 32),
    ]


class _NvmlProcessInfoV3(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


def _windows_dwm_pids():
    if os.name != "nt":
        return set()
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", winmode=0x00000800)
    snap = k32.CreateToolhelp32Snapshot(2, 0)
    if snap == ctypes.c_void_p(-1).value:
        return set()

    class _PE32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    pids = set()
    try:
        entry = _PE32W()
        entry.dwSize = ctypes.sizeof(_PE32W)
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            if entry.szExeFile.lower() == "dwm.exe":
                pids.add(int(entry.th32ProcessID))
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return pids


def _pci(value):
    match = re.fullmatch(r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", value)
    if not match:
        raise PhysicalMemoryUnavailable("CUDA did not provide a valid PCI device identity")
    domain, bus, device, function = (int(item, 16) for item in match.groups())
    return f"{domain:08X}:{bus:02X}:{device:02X}.{function}"


class NvmlCapacity:
    def __init__(self, pci_bus_id, *, loader=None):
        self.pci_bus_id = _pci(pci_bus_id)
        self._lock = threading.Lock()
        self._closed = True
        try:
            if loader is not None:
                self._library = loader()
            elif os.name == "nt":
                # System driver DLL only; do not load a same-named user file.
                self._library = ctypes.CDLL("nvml.dll", winmode=0x00000800)
            else:
                self._library = ctypes.CDLL("libnvidia-ml.so.1")
            self._init = self._library.nvmlInit_v2
            self._init.argtypes, self._init.restype = [], ctypes.c_int
            self._shutdown = self._library.nvmlShutdown
            self._shutdown.argtypes, self._shutdown.restype = [], ctypes.c_int
            self._by_pci = self._library.nvmlDeviceGetHandleByPciBusId_v2
            self._by_pci.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            self._by_pci.restype = ctypes.c_int
            self._memory = self._library.nvmlDeviceGetMemoryInfo
            self._memory.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)]
            self._memory.restype = ctypes.c_int
            self._uuid = self._library.nvmlDeviceGetUUID
            self._uuid.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
            self._uuid.restype = ctypes.c_int
            self._driver_model = getattr(self._library, "nvmlDeviceGetDriverModel", None)
            if self._driver_model is not None:
                self._driver_model.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ]
                self._driver_model.restype = ctypes.c_int
            self._display_active = getattr(self._library, "nvmlDeviceGetDisplayActive", None)
            if self._display_active is not None:
                self._display_active.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
                self._display_active.restype = ctypes.c_int
            self._pci_info = (
                getattr(self._library, "nvmlDeviceGetPciInfo_v3", None)
                or getattr(self._library, "nvmlDeviceGetPciInfo_v2", None)
                or getattr(self._library, "nvmlDeviceGetPciInfo", None)
            )
            if self._pci_info is not None:
                self._pci_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlPciInfo)]
                self._pci_info.restype = ctypes.c_int
            self._gfx_procs = getattr(self._library, "nvmlDeviceGetGraphicsRunningProcesses_v3", None)
            if self._gfx_procs is not None:
                self._gfx_procs.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(_NvmlProcessInfoV3),
                ]
                self._gfx_procs.restype = ctypes.c_int
            self._cmp_procs = getattr(self._library, "nvmlDeviceGetComputeRunningProcesses_v3", None)
            if self._cmp_procs is not None:
                self._cmp_procs.argtypes = [
                    ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(_NvmlProcessInfoV3),
                ]
                self._cmp_procs.restype = ctypes.c_int
            self._check(self._init(), "initialize")
            self._closed = False
            self._handle = ctypes.c_void_p()
            self._check(self._by_pci(self.pci_bus_id.encode('ascii'), ctypes.byref(self._handle)), "match CUDA PCI device")
            if not self._handle.value:
                raise PhysicalMemoryUnavailable("NVML returned an empty device handle")
            uuid = ctypes.create_string_buffer(96)
            self._check(self._uuid(self._handle, uuid, len(uuid)), "query UUID")
            self.uuid = uuid.value.decode('ascii')
            if not self.uuid.startswith("GPU-"):
                raise PhysicalMemoryUnavailable("NVML returned an invalid device UUID")
        except BaseException as error:
            self.close()
            if isinstance(error, PhysicalMemoryUnavailable):
                raise
            raise PhysicalMemoryUnavailable(f"Cannot query physical NVIDIA memory: {error}") from error

    @staticmethod
    def _check(status, operation):
        if status != 0:
            raise PhysicalMemoryUnavailable(f"NVML {operation} failed with code {status}")

    def snapshot(self):
        with self._lock:
            if self._closed:
                raise PhysicalMemoryUnavailable("Physical memory query is closed")
            memory = _NvmlMemory()
            self._check(self._memory(self._handle, ctypes.byref(memory)), "query physical memory")
            if not memory.total or memory.free > memory.total or memory.used > memory.total:
                raise PhysicalMemoryUnavailable("NVML returned invalid physical memory counters")
            result = dict(source="nvml", pci_bus_id=self.pci_bus_id, uuid=self.uuid,
                          total_bytes=int(memory.total), free_bytes=int(memory.free),
                          used_bytes=int(memory.used), sampled_monotonic=time.monotonic())
            if self._driver_model is not None:
                current, pending = ctypes.c_int(-1), ctypes.c_int(-1)
                if self._driver_model(self._handle, ctypes.byref(current), ctypes.byref(pending)) == 0:
                    if current.value in (0, 1):
                        result["driver_model"] = "wddm" if current.value == 0 else "tcc"
            if self._display_active is not None:
                active = ctypes.c_int(-1)
                if self._display_active(self._handle, ctypes.byref(active)) == 0 and active.value in (0, 1):
                    result["display_active"] = bool(active.value)
            if self._pci_info is not None:
                pci = _NvmlPciInfo()
                if self._pci_info(self._handle, ctypes.byref(pci)) == 0:
                    result["pci_device_id"] = int(pci.pciDeviceId)
                    result["pci_subsystem_id"] = int(pci.pciSubSystemId)
            if os.name == "nt" and (self._gfx_procs is not None or self._cmp_procs is not None):
                gpu_pids = set()
                for proc_fn in (self._gfx_procs, self._cmp_procs):
                    if proc_fn is None:
                        continue
                    count = ctypes.c_uint(0)
                    proc_fn(self._handle, ctypes.byref(count), None)
                    if count.value > 0:
                        cap_n = int(count.value) + 16
                        buf = (_NvmlProcessInfoV3 * cap_n)()
                        out_n = ctypes.c_uint(cap_n)
                        if proc_fn(self._handle, ctypes.byref(out_n), buf) == 0:
                            for idx in range(out_n.value):
                                gpu_pids.add(int(buf[idx].pid))
                dwm = _windows_dwm_pids()
                if dwm:
                    result["has_dwm"] = bool(gpu_pids & dwm)
            return result

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def startup_safety_bytes(physical_audit):
    """Leave desktop/driver headroom without a fixed 2 GiB penalty on 8 GiB cards."""
    total = physical_audit['physical']['total_bytes']
    if type(total) is not int or total <= 0:
        raise PhysicalMemoryUnavailable('Invalid physical total for startup safety')
    return max(3 * 1024**3 // 2, total * 8 // 100)


def initial_physical_capacity(cuda_memory, *, provider=NvmlCapacity):
    """Bound new job capacity by whole-card free and CUDA's own limit.

    No own-memory add-back is needed before the job has allocated any tensors.
    Existing context/driver allocations are already deducted from these frees.
    """
    try:
        identity = cuda_memory["pci_bus_id"]
        cuda_free = cuda_memory["free_bytes"]
    except KeyError as error:
        raise PhysicalMemoryUnavailable("Native module lacks physical memory identity support") from error
    if type(cuda_free) is not int or cuda_free < 0:
        raise PhysicalMemoryUnavailable("Invalid CUDA capacity")
    with provider(identity) as query:
        physical = query.snapshot()
    available = min(cuda_free, physical["free_bytes"])
    return available, dict(cuda=cuda_memory, physical=physical,
                          allocatable_before_safety_bytes=available)


def _query_cuda_device_luid(target_uuid):
    """Query CUDA driver API (cuInit only, no context) to resolve NVML UUID -> Windows LUID."""
    if os.name != "nt":
        raise RuntimeError("CUDA LUID query requires Windows")
    cu = ctypes.WinDLL("nvcuda.dll", winmode=0x00000800)
    cu_init = cu.cuInit
    cu_init.argtypes, cu_init.restype = [ctypes.c_uint], ctypes.c_int
    rc = cu_init(0)
    if rc != 0:
        raise RuntimeError(f"cuInit failed with code {rc}")
    get_count = cu.cuDeviceGetCount
    get_count.argtypes, get_count.restype = [ctypes.POINTER(ctypes.c_int)], ctypes.c_int
    count = ctypes.c_int(0)
    rc = get_count(ctypes.byref(count))
    if rc != 0 or count.value < 0:
        raise RuntimeError(f"cuDeviceGetCount failed with code {rc}")
    get_dev = cu.cuDeviceGet
    get_dev.argtypes, get_dev.restype = [ctypes.POINTER(ctypes.c_int), ctypes.c_int], ctypes.c_int
    get_uuid = getattr(cu, "cuDeviceGetUuid_v2", None) or cu.cuDeviceGetUuid
    get_uuid.argtypes, get_uuid.restype = [ctypes.c_ubyte * 16, ctypes.c_int], ctypes.c_int
    get_luid = cu.cuDeviceGetLuid
    get_luid.argtypes = [ctypes.c_char * 8, ctypes.POINTER(ctypes.c_uint), ctypes.c_int]
    get_luid.restype = ctypes.c_int
    matches = []
    for ordinal in range(count.value):
        dev = ctypes.c_int(0)
        rc = get_dev(ctypes.byref(dev), ordinal)
        if rc != 0:
            raise RuntimeError(f"cuDeviceGet({ordinal}) failed with code {rc}")
        raw_uuid = (ctypes.c_ubyte * 16)()
        rc = get_uuid(raw_uuid, dev)
        if rc != 0:
            raise RuntimeError(f"cuDeviceGetUuid({ordinal}) failed with code {rc}")
        dev_uuid = "GPU-" + str(uuid.UUID(bytes=bytes(raw_uuid)))
        if dev_uuid == target_uuid:
            raw_luid = (ctypes.c_char * 8)()
            node_mask = ctypes.c_uint(0)
            rc = get_luid(raw_luid, ctypes.byref(node_mask), dev)
            if rc != 0:
                raise RuntimeError(f"cuDeviceGetLuid({ordinal}) failed with code {rc}")
            matches.append({
                "ordinal": int(ordinal),
                "uuid": dev_uuid,
                "luid": bytes(raw_luid).hex().lower(),
                "node_mask": int(node_mask.value),
            })
    return matches


def _query_dxgi_local_memory():
    """Enumerate DXGI adapters with LUID, PCI IDs, and local QueryVideoMemoryInfo."""
    if os.name != "nt":
        raise RuntimeError("DXGI query requires Windows")
    from ctypes import wintypes

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class _AdapterDesc1(ctypes.Structure):
        _fields_ = [
            ("Description", wintypes.WCHAR * 128),
            ("VendorId", wintypes.UINT),
            ("DeviceId", wintypes.UINT),
            ("SubSysId", wintypes.UINT),
            ("Revision", wintypes.UINT),
            ("DedicatedVideoMemory", ctypes.c_size_t),
            ("DedicatedSystemMemory", ctypes.c_size_t),
            ("SharedSystemMemory", ctypes.c_size_t),
            ("LuidLow", wintypes.DWORD),
            ("LuidHigh", wintypes.LONG),
            ("Flags", wintypes.UINT),
        ]

    class _VideoMemoryInfo(ctypes.Structure):
        _fields_ = [
            ("Budget", ctypes.c_uint64),
            ("CurrentUsage", ctypes.c_uint64),
            ("AvailableForReservation", ctypes.c_uint64),
            ("CurrentReservation", ctypes.c_uint64),
        ]

    def _guid(text):
        parsed = uuid.UUID(text)
        return _GUID(*parsed.fields[:3], (ctypes.c_ubyte * 8)(*parsed.bytes[8:]))

    def _vtable(ptr):
        return ctypes.cast(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))

    def _release(ptr):
        if ptr and ptr.value:
            ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(_vtable(ptr)[2])(ptr)
            ptr.value = None

    dxgi = ctypes.WinDLL("dxgi.dll", winmode=0x00000800)
    create_factory1 = dxgi.CreateDXGIFactory1
    create_factory1.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
    create_factory1.restype = ctypes.c_long
    iid_factory1 = _guid("770aae78-f26f-4dba-a829-253c83d1b387")
    iid_adapter3 = _guid("645967A4-1392-4310-A798-8053CE3E93FD")
    factory = ctypes.c_void_p()
    hr = create_factory1(ctypes.byref(iid_factory1), ctypes.byref(factory))
    if hr != 0 or not factory.value:
        raise RuntimeError(f"CreateDXGIFactory1 failed with hr={hr & 0xFFFFFFFF:#x}")
    adapters = []
    try:
        enum_adapters1 = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
        )(_vtable(factory)[12])
        for index in range(64):
            adapter = ctypes.c_void_p()
            hr_enum = enum_adapters1(factory, index, ctypes.byref(adapter))
            if (hr_enum & 0xFFFFFFFF) == 0x887A0002:  # DXGI_ERROR_NOT_FOUND
                break
            if hr_enum != 0 or not adapter.value:
                raise RuntimeError(f"EnumAdapters1({index}) failed with hr={hr_enum & 0xFFFFFFFF:#x}")
            adapter3 = ctypes.c_void_p()
            try:
                get_desc1 = ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_AdapterDesc1)
                )(_vtable(adapter)[10])
                desc = _AdapterDesc1()
                hr_desc = get_desc1(adapter, ctypes.byref(desc))
                if hr_desc != 0:
                    raise RuntimeError(f"GetDesc1({index}) failed with hr={hr_desc & 0xFFFFFFFF:#x}")
                luid_hex = (bytes(ctypes.c_uint32(desc.LuidLow)) + bytes(ctypes.c_int32(desc.LuidHigh))).hex().lower()
                local_info = None
                query_interface = ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)
                )(_vtable(adapter)[0])
                if query_interface(adapter, ctypes.byref(iid_adapter3), ctypes.byref(adapter3)) == 0 and adapter3.value:
                    query_mem = ctypes.WINFUNCTYPE(
                        ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(_VideoMemoryInfo)
                    )(_vtable(adapter3)[14])
                    mem = _VideoMemoryInfo()
                    if query_mem(adapter3, 0, 0, ctypes.byref(mem)) == 0:
                        local_info = {
                            "Budget": int(mem.Budget),
                            "CurrentUsage": int(mem.CurrentUsage),
                            "AvailableForReservation": int(mem.AvailableForReservation),
                            "CurrentReservation": int(mem.CurrentReservation),
                        }
                adapters.append({
                    "index": int(index),
                    "description": desc.Description,
                    "luid": luid_hex,
                    "vendor_id": int(desc.VendorId),
                    "device_id": int(desc.DeviceId),
                    "subsys_id": int(desc.SubSysId),
                    "dedicated_video_memory_bytes": int(desc.DedicatedVideoMemory),
                    "flags": int(desc.Flags),
                    "local": local_info,
                })
            finally:
                _release(adapter3)
                _release(adapter)
    finally:
        _release(factory)
    return adapters


_OVER_RESERVATION_PROBE_CACHE = {}


def _probe_wddm_over_reservation_fast(nvml_uuid, cuda_ordinal, threshold_bytes, granularity_bytes):
    cached = _OVER_RESERVATION_PROBE_CACHE.get(nvml_uuid)
    if cached is not None:
        return dict(cached)
    probe_bytes = ((int(threshold_bytes) + 4 * int(granularity_bytes)) // int(granularity_bytes)) * int(granularity_bytes)
    t0 = time.monotonic()
    try:
        from glass.engine.wbpp_gpu import _backend
        ctx = _backend().create_job_transfer_context(device_id=int(cuda_ordinal), reserved_gpu_bytes=probe_bytes)
        t1 = time.monotonic()
        ctx.close()
        t2 = time.monotonic()
        commit_s = round(t1 - t0, 4)
        res = {
            "probe_bytes": probe_bytes,
            "commit_s": commit_s,
            "total_s": round(t2 - t0, 4),
            "fast": bool(commit_s <= 1.5),
        }
    except Exception as exc:
        res = {
            "probe_bytes": probe_bytes,
            "error": str(exc),
            "fast": False,
        }
    _OVER_RESERVATION_PROBE_CACHE[nvml_uuid] = dict(res)
    return res


def wddm_reservation_cap(
    physical_audit,
    *,
    dxgi_query=_query_dxgi_local_memory,
    cuda_luid_query=_query_cuda_device_luid,
    over_reservation_probe=_probe_wddm_over_reservation_fast,
):
    """Bound automatic WDDM arena reservation using DXGI local budget/reservation.

    Matches NVML UUID -> CUDA driver LUID -> DXGI AdapterLuid and verifies PCI IDs
    before applying the cap:
    - Pure compute WDDM GPUs (``display_active is False`` and ``has_dwm`` not True,
      e.g. secondary compute cards) use ``DXGI Budget - occupied - margin`` directly.
    - Headless/IDD WDDM workstations where ``display_active is False`` but ``dwm.exe``
      is present (which also happens when a primary desktop monitor enters DPMS standby)
      run a one-time +256..384 MiB over-reservation commit probe: fast (<1.5 s) unlocks
      ``DXGI Budget``, while slow (>1.5 s) falls back to ``AvailableForReservation``.
    - Active display WDDM GPUs (``display_active is True``) use
      ``AvailableForReservation - margin`` so ~1 GiB of non-pool CUDA/cuFFT
      allocations stay strictly below WDDM's ~50% per-process reservation cliff.
    """
    physical = (physical_audit or {}).get("physical") if isinstance(physical_audit, dict) else None
    if not isinstance(physical, dict) or physical.get("driver_model") != "wddm":
        return None
    from glass.engine.wbpp_frame_store import GPU_ARENA_GRANULARITY

    nvml_total_hint = physical.get("total_bytes")
    # Keep 1 GiB WDDM margin on >=12 GiB cards; scale to 512 MiB on 8 GiB cards.
    margin_bytes = 1024**3 if (type(nvml_total_hint) is not int or nvml_total_hint >= 12 * 1024**3) else 512 * 1024**2
    display_active = physical.get("display_active")
    has_dwm = physical.get("has_dwm")
    nvml_uuid = physical.get("uuid")
    audit = {
        "nvml_uuid": nvml_uuid,
        "margin_bytes": margin_bytes,
        "granularity_bytes": GPU_ARENA_GRANULARITY,
        "display_active": display_active if type(display_active) is bool else None,
        "has_dwm": has_dwm if type(has_dwm) is bool else None,
    }
    if not isinstance(nvml_uuid, str) or not nvml_uuid.startswith("GPU-"):
        return {**audit, "cap_bytes": None, "reason": "missing_or_invalid_nvml_uuid"}

    try:
        cuda_matches = list(cuda_luid_query(nvml_uuid))
    except Exception as exc:
        return {**audit, "cap_bytes": None, "reason": f"cuda_luid_query_failed: {exc}"}
    if len(cuda_matches) != 1:
        reason = "cuda_uuid_not_found" if not cuda_matches else "multiple_cuda_uuid_matches"
        return {**audit, "cuda_match_count": len(cuda_matches), "cap_bytes": None, "reason": reason}

    cuda_hit = cuda_matches[0]
    cuda_ordinal = int(cuda_hit["ordinal"])
    cuda_luid = str(cuda_hit.get("luid") or "").lower()
    audit["cuda_ordinal"] = cuda_ordinal
    audit["cuda_luid"] = cuda_luid
    if len(cuda_luid) != 16:
        return {**audit, "cap_bytes": None, "reason": "invalid_cuda_luid"}

    try:
        adapters = list(dxgi_query())
    except Exception as exc:
        return {**audit, "cap_bytes": None, "reason": f"dxgi_query_failed: {exc}"}
    audit["dxgi_candidate_luids"] = [str(a.get("luid") or "").lower() for a in adapters]

    luid_hits = [a for a in adapters if str(a.get("luid") or "").lower() == cuda_luid]
    if len(luid_hits) != 1:
        reason = "dxgi_luid_not_found" if not luid_hits else "multiple_dxgi_luid_matches"
        return {**audit, "cap_bytes": None, "reason": reason}

    chosen = luid_hits[0]
    nvml_total = physical.get("total_bytes")
    dedicated = int(chosen["dedicated_video_memory_bytes"])
    dedicated_minus_nvml = (dedicated - nvml_total) if type(nvml_total) is int else None
    pci_dev_id = physical.get("pci_device_id")
    pci_subsys_id = physical.get("pci_subsystem_id")
    expected_dev_id = (pci_dev_id >> 16) if type(pci_dev_id) is int else None
    audit["dxgi_adapter"] = {
        "index": int(chosen["index"]),
        "description": chosen.get("description"),
        "luid": str(chosen.get("luid") or "").lower(),
        "vendor_id": int(chosen["vendor_id"]),
        "device_id": int(chosen["device_id"]),
        "subsys_id": int(chosen["subsys_id"]),
        "dedicated_video_memory_bytes": dedicated,
        "dedicated_minus_nvml_total": dedicated_minus_nvml,
    }
    audit["nvml_pci_ids"] = {
        "device_id": expected_dev_id,
        "subsys_id": pci_subsys_id if type(pci_subsys_id) is int else None,
    }
    local = chosen.get("local")
    audit["dxgi_local"] = dict(local) if isinstance(local, dict) else None

    if (
        int(chosen["vendor_id"]) != 0x10DE
        or type(expected_dev_id) is not int
        or type(pci_subsys_id) is not int
        or int(chosen["device_id"]) != expected_dev_id
        or int(chosen["subsys_id"]) != pci_subsys_id
    ):
        return {**audit, "cap_bytes": None, "reason": "dxgi_pci_identity_mismatch"}

    if (
        not isinstance(local, dict)
        or any(type(local.get(k)) is not int for k in ("Budget", "CurrentUsage", "AvailableForReservation", "CurrentReservation"))
    ):
        return {**audit, "cap_bytes": None, "reason": "dxgi_local_memory_unavailable"}

    avail_res = int(local["AvailableForReservation"])
    raw_res_cap = avail_res - margin_bytes
    res_cap_bytes = (raw_res_cap // GPU_ARENA_GRANULARITY) * GPU_ARENA_GRANULARITY if raw_res_cap > 0 else 0

    if display_active is False:
        nvml_used = physical.get("used_bytes")
        occupied_bytes = (
            max(int(local["CurrentUsage"]), int(nvml_used))
            if type(nvml_used) is int and nvml_used >= 0
            else int(local["CurrentUsage"])
        )
        raw_budget = int(local["Budget"]) - occupied_bytes - margin_bytes
        budget_cap = (raw_budget // GPU_ARENA_GRANULARITY) * GPU_ARENA_GRANULARITY if raw_budget > 0 else 0
        if budget_cap > res_cap_bytes:
            if has_dwm is True:
                cliff_bytes = max(avail_res, dedicated // 2)
                nvml_free = physical.get("free_bytes")
                probe_needed = cliff_bytes + margin_bytes + 4 * GPU_ARENA_GRANULARITY
                if type(nvml_free) is int and nvml_free < probe_needed:
                    probe = {"skipped": "insufficient_free_vram_for_probe", "fast": False}
                else:
                    probe = over_reservation_probe(nvml_uuid, cuda_ordinal, cliff_bytes, GPU_ARENA_GRANULARITY)
                audit["over_reservation_probe"] = probe
                if probe.get("fast") is True:
                    audit["policy"] = "dxgi_budget_probed_fast"
                    return {**audit, "cap_bytes": budget_cap}
            else:
                audit["policy"] = "dxgi_budget_headless"
                return {**audit, "cap_bytes": budget_cap}

    if res_cap_bytes <= 0:
        return {**audit, "cap_bytes": None, "reason": "available_for_reservation_below_margin"}
    audit["policy"] = "dxgi_available_for_reservation"
    return {**audit, "cap_bytes": res_cap_bytes}
