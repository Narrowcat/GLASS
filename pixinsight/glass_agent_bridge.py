"""Exchange one filesystem-backed GLASS response with the PixInsight adapter."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
import sys


def _contain_windows_process_tree():
    """Keep all descendants in a job owned by the bridge process on Windows."""
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [("per_process_time", ctypes.c_int64), ("per_job_time", ctypes.c_int64),
                    ("flags", wintypes.DWORD), ("min_working_set", ctypes.c_size_t),
                    ("max_working_set", ctypes.c_size_t), ("active_processes", wintypes.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority_class", wintypes.DWORD),
                    ("scheduling_class", wintypes.DWORD)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("basic", BasicLimits), ("io", ctypes.c_uint64 * 6),
                    ("process_memory_limit", ctypes.c_size_t), ("job_memory_limit", ctypes.c_size_t),
                    ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.SetInformationJobObject.restype = wintypes.BOOL
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateJobObjectW(None, None)
    if handle:
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if (kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))
                and kernel.AssignProcessToJobObject(handle, kernel.GetCurrentProcess())):
            # The OS closes this non-inherited handle when the bridge exits.
            return
        kernel.CloseHandle(handle)  # A host job policy can prohibit nesting. The panel can still terminate its tree.


def _reference_cache(root, request):
    from glass.wbpp_independent import _input_signature

    parameters = request.get("wbpp_parameters", {})
    processing = request.get("processing", {})
    if processing.get("mode") != "multi_group" or not processing.get("frames"):
        return None
    if parameters.get("frameSelectionEnabled") and parameters.get("frameSelectionInteractive"):
        return None
    dependency_paths = [item["path"] for item in processing["frames"]]
    if parameters.get("referenceImage"):
        dependency_paths.append(parameters["referenceImage"])
    dependency_paths.extend(value["parameters"]["masterDarkPath"] for value in request.get("process_templates", {}).values()
                            if value["parameters"].get("useMasterDark") and value["parameters"].get("masterDarkPath"))
    try:
        signatures = [_input_signature(Path(item)) for item in dependency_paths]
    except OSError:
        return None
    key = {name: value for name, value in request.items() if name not in ("output_dir", "wbpp_parameters")}
    if isinstance(options := key.get("options"), dict):
        # Checkpoint retention and R21 streaming execution flags do not affect reference selection.
        ignored = {"checkpoint_policy", "mover", "per_frame", "adaptive_batches",
                   "adaptive_transfers", "rolling_measurements", "hash_inputs"}
        key["options"] = {name: value for name, value in options.items() if name not in ignored}
    key["parameters"] = {name: value for name, value in parameters.items()
                         if name not in ("reuseLastReferenceFrames", "reuseLastLNReferenceFrames")}
    key["files"] = signatures
    identity = sha256(json.dumps(key, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    path = root / f"execution-{identity}.json"
    return path if path.resolve() == path else None


def _remember_references(path, response):
    from glass.api import _atomic_json, read_job_event_detail

    result = response.get("result") or {}
    groups = result.get("groups", {})
    registration, normalization = {}, {}
    for group_id, group in groups.items():
        binding = group.get("registration_reference") or {}
        if source_id := binding.get("source_id"):
            registration[group_id] = {"source_id": source_id}
    for event in response.get("stages", []):
        stage = event.get("stage", "")
        if stage.endswith("/ln_reference") and event.get("status") == "succeeded":
            group_id = stage.removesuffix("/ln_reference")
            if groups.get(group_id, {}).get("status") != "succeeded":
                continue
            detail = read_job_event_detail(response["output_dir"], event["event_id"])
            if ids := detail.get("selection", {}).get("reference_source_ids"):
                normalization[group_id] = {"source_ids": ids}
    entries = {name: {"by_group": values} for name, values in
               (("registration_reference", registration), ("ln_reference", normalization)) if values}
    if entries:
        _atomic_json(path, entries)


def _run_agent(agent_main, args, response, *, controller_cancel=None):
    cache = None
    temporary = None
    control = response.parent.resolve(strict=True)
    try:
        if args[0] in ("wbpp-independent-preflight", "wbpp-independent-run") and "--request" in args:
            position = args.index("--request") + 1
            request = json.loads(Path(args[position]).read_text(encoding="utf-8-sig"))
            try:
                cache = _reference_cache(control, request)
            except (AttributeError, KeyError, TypeError, ValueError):
                cache = None  # The agent validates the request independently.
            if cache is not None and cache.is_file():
                try:
                    saved = json.loads(cache.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    saved = {}
                parameters = request.get("wbpp_parameters", {})
                decisions = request.setdefault("decisions", {})
                if parameters.get("reuseLastReferenceFrames") and not parameters.get("referenceImage"):
                    if "registration_reference" in saved:
                        decisions.setdefault("registration_reference", saved["registration_reference"])
                if parameters.get("reuseLastLNReferenceFrames") and "ln_reference" in saved:
                    decisions.setdefault("ln_reference", saved["ln_reference"])
                if decisions:
                    temporary = response.with_name(response.name.removesuffix(".response.json") + ".effective-request.json")
                    with temporary.open("x", encoding="utf-8") as stream:
                        json.dump(request, stream)
                    args[position] = str(temporary)
        stdout = StringIO()
        with redirect_stdout(stdout):
            status = agent_main(args) if controller_cancel is None else agent_main(args, controller_cancel=controller_cancel)
        response = json.loads(stdout.getvalue())
        if cache is not None and args[0] == "wbpp-independent-run" and response.get("status") == "succeeded":
            try:
                _remember_references(cache, response)
            except (KeyError, OSError, ValueError) as error:
                response["execution_cache_warning"] = str(error)
        return status, response
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    if len(sys.argv) < 3:
        return 2
    response = Path(sys.argv[1])
    if not response.is_absolute() or not response.parent.is_dir():
        return 2
    command = sys.argv[2]
    controller_cancel = None
    if command == "wbpp-independent-run":
        _contain_windows_process_tree()
        controller_cancel = response.with_name(response.name.removesuffix(".response.json") + ".cancel")
    repository = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repository / "src"))
    from glass.agent_cli import main as agent_main
    from glass.api import _atomic_json

    if command == "wbpp-panel-write-wcs":
        from astropy.io.fits import VerifyError
        from glass.wbpp_astrometry import write_fits_wcs

        try:
            original, solved, flag, request = sys.argv[3:]
            if flag != "--request":
                raise ValueError("Expected ImageSolver samples in --request")
            document = json.loads(Path(request).read_text(encoding="utf-8-sig"))
            result = write_fits_wcs(original, solved, document)
            _atomic_json(response, {"api_version": "1", "status": "succeeded", **result})
            return 0
        except (ImportError, KeyError, OSError, ValueError, VerifyError) as error:
            _atomic_json(response, {"api_version": "1", "status": "rejected",
                                    "error": {"code": "invalid_host_wcs", "message": str(error)}})
            return 2
    if command in ("wbpp-panel-cache-size", "wbpp-panel-purge-cache", "wbpp-panel-orientation-probe"):
        root = response.parent.resolve(strict=True)
        if command == "wbpp-panel-orientation-probe":
            from astropy.io import fits
            import numpy as np

            probe = root / "fits_orientation.fits"
            if not probe.exists():
                fits.PrimaryHDU(np.array([[32768, 32768], [16384, 16384]], dtype=np.uint16)).writeto(probe)
            result = {"path": str(probe)}
        else:
            files = [item for item in root.iterdir()
                     if re.fullmatch(r"execution-[0-9a-f]{64}\.json", item.name)
                     and item.resolve() == item and item.is_file()]
            result = {"bytes": sum(item.stat().st_size for item in files)}
            if command == "wbpp-panel-purge-cache":
                for item in files:
                    item.unlink(missing_ok=True)
                result["removed"] = len(files)
        _atomic_json(response, {"api_version": "1", "status": "succeeded", **result})
        return 0
    status, value = _run_agent(agent_main, sys.argv[2:], response, controller_cancel=controller_cancel)
    _atomic_json(response, value)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
