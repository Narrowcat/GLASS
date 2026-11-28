"""One full original35raw run of a relocated portable package on a chosen card."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import time


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    for name in ("package", "input", "manifest", "request", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--timeout", type=int, default=480)
    args = parser.parse_args()
    package, raw, output = args.package.resolve(), args.input.resolve(), args.out.resolve()
    # Physical SSD placement is proved by the caller's storage inventory.
    assert package.drive == raw.drive == output.drive
    manifest = json.loads(args.manifest.read_text(encoding="utf8"))
    assert manifest["counts"] == {"bias": 5, "dark": 5, "flat": 5, "light": 20}
    assert len(manifest["files"]) == 35
    for item in manifest["files"]:
        file = (raw / item["relative_path"]).resolve()
        assert file.is_relative_to(raw) and file.stat().st_size == item["bytes"]
        assert sha(file) == item["sha256"], str(file)
        assert item["shape"] == [6422, 9600]
    output.mkdir(parents=True, exist_ok=False)
    request = json.loads(args.request.read_text(encoding="utf-8-sig"))
    # The user entry resolves these relative paths; the strict API stays intact.
    request["input_root"] = os.path.relpath(raw, output)
    request["output_dir"] = "raw_job"
    request["options"]["timeout_seconds"] = args.timeout
    request_file = output / "request.json"
    request_file.write_text(json.dumps(request, indent=2) + "\n", encoding="utf8")
    for key in list(os.environ):
        if key.startswith(("GLASS_", "PYTHONHOME", "PYTHONPATH", "CUDA_PATH", "CUDA_HOME")):
            os.environ.pop(key, None)
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu_uuid, GLASS_WBPP_PRECISION="all=fp64",
                      GLASS_WBPP_REG_THREADS="1", GLASS_WBPP_REG_INITIAL_THREADS="4",
                      PYTHONUTF8="1", TEMP=str(output / "temp"), TMP=str(output / "temp"))
    (output / "temp").mkdir()
    guard_path = Path(__file__).with_name("wbpp_test_owned_process.py")
    spec = importlib.util.spec_from_file_location("wbpp_test_owned_process", guard_path)
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    command = [str(package / "runtime/python.exe"), "-I", "-B", str(package / "run-wbpp.py"),
               "--request", str(request_file), "--gpu", args.gpu_uuid]
    started, previous, child, error, code = time.monotonic(), None, None, None, None
    with (output / "stdout.log").open("xb") as stdout, (output / "stderr.log").open("xb") as stderr:
        try:
            child = guard.OwnedProcess(command, str(output), stdout, stderr)
            while child.process.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed > args.timeout + 20:
                    raise TimeoutError("Full raw job exceeded its bounded processing deadline")
                job_path = output / "raw_job/job.json"
                try:
                    job = json.loads(job_path.read_text(encoding="utf8"))
                    phase = (job.get("phase"), len(job.get("stages", [])))
                    if phase != previous:
                        print(json.dumps(dict(elapsed_s=round(elapsed, 1), phase=phase[0], stages=phase[1])), flush=True)
                        previous = phase
                except (FileNotFoundError, json.JSONDecodeError, PermissionError):
                    pass
                time.sleep(2)
            code = child.process.returncode
        except BaseException as failure:
            error = dict(type=type(failure).__name__, message=str(failure))
            if child is not None:
                child.terminate()
        finally:
            if child is not None:
                child.close()
    job_path = output / "raw_job/job.json"
    job = json.loads(job_path.read_text(encoding="utf8")) if job_path.exists() else {}
    cache = ((job.get("result") or {}).get("scheduler") or {}).get("cache")
    closure = None
    if cache is not None:
        cache_keys = ("gpu_live_bytes", "gpu_workspace_bytes", "gpu_producer_bytes", "gpu_pending_retirement_bytes",
                      "gpu_pending_workspace_bytes", "gpu_failed_workspace_bytes", "ram_live_bytes",
                      "transient_live_bytes", "queued_write_bytes", "pinned_bytes")
        native_keys = ("live_tensors", "live_device_bytes", "live_events", "leaked_device_bytes", "pinned_bytes")
        closure = dict(cache={k: cache[k] for k in cache_keys}, native={k: cache["native"][k] for k in native_keys},
                       cache_closed=cache["closed"], native_closed=cache["native"]["closed"])
        if "gpu_arena" in cache["native"]:
            closure["gpu_arena"] = cache["native"]["gpu_arena"]
    closed = (closure is not None and closure["cache_closed"] and closure["native_closed"]
              and all(v == 0 for v in closure["cache"].values()) and all(v == 0 for v in closure["native"].values()))
    if closed and closure.get("gpu_arena"):
        arena = closure["gpu_arena"]
        closed = (arena["reserved_bytes"] == arena["active_bytes"] == 0
                  and not arena["poisoned"] and arena["driver_allocations"] == arena["driver_frees"] == 1)
    passed = code == 0 and error is None and job.get("status") == "succeeded" and closed
    summary = dict(status="passed" if passed else "failed", gpu_uuid=args.gpu_uuid,
                   input_manifest_sha256=sha(args.manifest), full_original_raw_files=35,
                   image_shape=[6422, 9600], package_manifest_sha256=sha(package / "candidate_manifest.json"),
                   controller_wall_s=time.monotonic() - started, job_wall_s=job.get("elapsed_seconds"),
                   job_status=job.get("status"), job_error=job.get("error"), error=error,
                   resource_closure=closure, request_sha256=sha(request_file),
                   scope="Full original20Light+5eachBias/Dark/Flat; scientific comparison remains separate")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
