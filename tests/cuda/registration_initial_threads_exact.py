"""S10 K4 engine patch: initial-thread variants must be bit-identical on the frozen S8 fixture.

Runs match_catalogs_cohort from the given worktree with the given immutable native,
all=fp64 and a fixed distortion thread count, once per listed K in one process.
Every variant is checked against the frozen FP64 baseline (science audit, model
arrays) and against the first variant (all result arrays, science audit and the
raw per-call workspace records). Each variant uses a fresh job context that must
close with zero live resources. Correctness only; timings are informative.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(value):
    if isinstance(value, dict):
        return {k: signature(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [signature(v) for v in value]
    if isinstance(value, np.ndarray):
        a = np.ascontiguousarray(value)
        return {"dtype": a.dtype.str, "shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worktree", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--native-sha", required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--helper", type=Path, required=True)
    p.add_argument("--distortion-threads", default="1")
    p.add_argument("--threads", default="1,4,1,4")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    assert not a.out.exists(), a.out
    assert sha(a.native) == a.native_sha, "native SHA mismatch"
    tools = load("s8_cohort_fixture", a.helper)
    fixture = tools.validate_fixture(a.fixture)
    baseline, ids = fixture["baseline"], fixture["source_ids"]
    with np.load(a.fixture / "inputs.npz", allow_pickle=False) as data:
        reference = data["reference/xy"].copy()
        sources = [data[s + "/xy"].copy() for s in ids]
        bounds = [data[s + "/bounds"].copy() for s in ids]
    os.environ["GLASS_WBPP_PRECISION"] = "all=fp64"
    os.environ["GLASS_WBPP_REG_THREADS"] = a.distortion_threads
    native = load("_glass_wbpp_native", a.native)
    sys.path.insert(0, str(a.worktree / "src"))
    import glass.engine.wbpp_registration_gpu as reg
    assert Path(reg.__file__).resolve().is_relative_to(a.worktree.resolve())
    native.prepare_job_cuda_context(device_id=0, required_stack_bytes=32768)
    settings = reg.RegistrationSettings(**baseline["settings"])
    report = {"worktree": str(a.worktree), "native": str(a.native), "native_sha256": a.native_sha,
              "precision": native.precision_summary(), "stream_mode": native.cuda_compute_stream_mode,
              "distortion_threads": a.distortion_threads, "fixture": str(a.fixture),
              "workspace_limit_bytes": baseline["workspace_limit_bytes"], "variants": [], "status": "running"}
    reference_signature = None
    try:
        for k in [int(x) for x in a.threads.split(",")]:
            os.environ[reg.INITIAL_THREADS_ENV] = str(k)
            context = native.create_job_transfer_context(pinned_slot_bytes=4096)
            anchor = context.upload(np.zeros(1, np.uint8))
            started = time.perf_counter()
            results, cohort = reg.match_catalogs_cohort(reference, sources, source_star_bounds=bounds,
                settings=settings, workspace_anchor=anchor, workspace_limit_bytes=baseline["workspace_limit_bytes"])
            wall = time.perf_counter() - started
            tools.checked_rows(results, ids, baseline)  # raises on any baseline difference
            rows = []
            for row in results:
                if isinstance(row, reg.RegistrationError):
                    rows.append({"failed": str(row), "audit": signature(row.audit)})
                else:
                    rows.append(signature(row))
            science = {"rows": rows, "cohort": signature({k2: v for k2, v in cohort.items() if k2 != "initial_scheduler"})}
            digest = hashlib.sha256(json.dumps(science, sort_keys=True).encode()).hexdigest()
            if reference_signature is None:
                reference_signature = science
            exact = science == reference_signature
            scheduler = dict(cohort["initial_scheduler"])
            results = cohort = row = rows = science = None
            anchor = None
            context.close()
            closure = dict(context.info())
            closed = all(closure.get(key, 0) == 0 for key in
                         ("live_tensors", "live_device_bytes", "live_events", "leaked_device_bytes", "pinned_bytes"))
            variant = {"initial_threads": k, "baseline_exact": True, "exact_to_first_variant": exact,
                       "digest": digest, "cohort_wall_seconds": wall, "initial_wall_seconds": scheduler["wall_seconds"],
                       "scheduler": scheduler, "closure": closure, "zero_closure": closed}
            report["variants"].append(variant)
            print(json.dumps({k3: variant[k3] for k3 in ("initial_threads", "exact_to_first_variant", "digest",
                  "cohort_wall_seconds", "initial_wall_seconds", "zero_closure")}), flush=True)
            assert exact and closed
            assert (scheduler["serial_reason"] is None) == (k > 1)
        report["status"] = "passed"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(report["status"])
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
