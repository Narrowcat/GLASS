"""Exercise installed wheels as an external caller with no source/toolkit paths."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


WBPP_SMOKE = """
import importlib.resources
import json
import numpy as np
from glass.engine import wbpp_gpu
from glass.engine.wbpp_local_normalization import WBPPNormalizationData
from glass.api import wbpp_job_schema
resource = importlib.resources.files('glass').joinpath('wbpp_native_prepare.js')
assert len(resource.read_bytes()) > 100
status = wbpp_gpu.backend_status()
assert status['available'] and status['local_rejection_row_shift'], status
assert status['imageintegration_ln_arithmetic'], status
data = np.ones((5, 2, 2))
data[-1] = 100
masks = wbpp_gpu.generalized_esd_masks(data, local_normalization_rows=True)
assert masks['rejected'].sum() == 4 and masks['high'][-1].all()
average = wbpp_gpu.weighted_average(data, np.ones(5), ~masks['rejected'])
np.testing.assert_array_equal(average['image'], np.ones((2, 2)))
model = WBPPNormalizationData(reference_width=2, reference_height=2, scale=1,
    data_version=2, valid=True, scaling=np.ones((1, 2, 2)),
    zero_offset=np.full((1, 2, 2), 0.125), bias=np.zeros(1))
np.testing.assert_array_equal(
    wbpp_gpu.apply_ln(np.ones((2, 2)), model,
                      arithmetic='imageintegration', dtype=np.float32),
    np.full((2, 2), 1.125, dtype=np.float32))
assert wbpp_job_schema()['profile'] == 'wbpp-3.1.2-native-assisted-cuda'
print(json.dumps({'passed': True, 'backend': status, 'native_script': str(resource),
    'ln_application': True, 'directional_gesd': True, 'weighted_average': True}))
"""


INDEPENDENT_SMOKE = """
import hashlib
import json
from pathlib import Path
import numpy as np
from glass.api import run_wbpp_independent_job, wbpp_independent_job_schema
from glass.engine import wbpp_gpu
from glass.engine.wbpp_masters import build_master
from glass.engine.wbpp_warp_gpu import warp
schema = wbpp_independent_job_schema()
assert callable(run_wbpp_independent_job)
assert schema['x-profile'] == 'wbpp-3.1.2-independent-cuda-raw-v1'
assert schema['x-status'] == 'experimental'
assert schema['x-wbpp-equivalence'] == 'not_certified'
status = wbpp_gpu.backend_status()
assert status['available'] and not status['cpu_fallback'], status
assert status['independent_components'] and all(status['independent_components'].values()), status
stack = np.full((7, 16, 16), .25, dtype=np.float32)
master = build_master(stack, frame_type='bias')
np.testing.assert_array_equal(master.pixels, stack[0])
np.testing.assert_array_equal(master.coverage, np.full((16, 16), 7))
np.testing.assert_array_equal(warp(master.pixels, np.eye(3)).pixels, stack[0])
print(json.dumps({'passed': True, 'profile': schema['x-profile'],
    'schema': schema, 'backend': status,
    'native_sha256': hashlib.sha256(Path(status['module_path']).read_bytes()).hexdigest(),
    'masters': True, 'resampling': True}))
"""


INSTALLED_WHEEL_AUDIT = """
import hashlib
import json
from pathlib import Path
import sys
import sysconfig
import zipfile
base = Path(sysconfig.get_path('purelib'))
records = {}
for arg in sys.argv[1:]:
    wheel = Path(arg)
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.endswith('/') or '.dist-info/' in name:
                continue
            installed = base / name
            assert installed.is_relative_to(base) and installed.is_file(), str(installed)
            assert installed.read_bytes() == archive.read(name), str(installed)
    records[wheel.name] = hashlib.sha256(wheel.read_bytes()).hexdigest()
print(json.dumps(records))
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-wbpp-cuda", action="store_true",
                        help="Require the paired WBPP extension, JS resource, and CUDA stage smoke")
    parser.add_argument("--expected-version", help="Require this version of both installed wheels")
    parser.add_argument("--wbpp-request", type=Path,
                        help="Optional fresh native-assisted job JSON; requires installed PixInsight")
    parser.add_argument("--wbpp-timeout", type=int, default=7200)
    parser.add_argument("--require-independent-cuda", action="store_true",
                        help="Check independent API/schema, every native stage, and CUDA smoke")
    parser.add_argument("--independent-request", type=Path,
                        help="Run this raw job through the installed independent CLI without PixInsight")
    parser.add_argument("--wheel", type=Path, action="append", default=[],
                        help="Exact installed core/native wheel to audit; pass both for assembly")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    python = args.python.resolve()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("PYTHON", "CUDA_PATH", "GLASS_"))}
    windows = Path(os.environ.get("SystemRoot", "C:/Windows"))
    env["PATH"] = os.pathsep.join([str(python.parent), str(windows / "System32")])
    env["PYTHONUTF8"] = "1"

    def call(arguments: list[str], *, payload: dict | None = None, extra_env: dict | None = None,
             timeout: int = 120):
        return subprocess.run(
            [str(python), "-I", *arguments], cwd=root, env={**env, **(extra_env or {})},
            input=json.dumps(payload) if payload else None, capture_output=True,
            text=True, encoding="utf-8", timeout=timeout,
        )

    location = call(["-c", "import glass, _glass_cuda_native, sys, json; "
                     "print(json.dumps({'glass':glass.__file__, 'native':_glass_cuda_native.__file__, "
                     "'prefix':sys.prefix}))"])
    assert location.returncode == 0, location.stderr
    locations = json.loads(location.stdout)
    assert all(Path(locations[k]).is_relative_to(locations["prefix"]) for k in ("glass", "native"))
    versions = call(["-c", "import importlib.metadata as m,json; print(json.dumps({"
                     "name:m.version(name) for name in ('glass-stack','glass-cuda-native')}))"])
    assert versions.returncode == 0, versions.stderr
    installed_versions = json.loads(versions.stdout)
    assert len(set(installed_versions.values())) == 1, installed_versions
    if args.expected_version:
        assert all(value == args.expected_version for value in installed_versions.values())
    validated_wheels = {}
    if args.wheel:
        wheel_audit = call(["-c", INSTALLED_WHEEL_AUDIT,
                            *(str(path.resolve()) for path in args.wheel)])
        assert wheel_audit.returncode == 0, wheel_audit.stdout + wheel_audit.stderr
        validated_wheels = json.loads(wheel_audit.stdout)
    wbpp_smoke = None
    if args.require_wbpp_cuda or args.wbpp_request:
        smoke = call(["-c", WBPP_SMOKE])
        assert smoke.returncode == 0, smoke.stdout + smoke.stderr
        wbpp_smoke = json.loads(smoke.stdout)
        assert Path(wbpp_smoke["backend"]["module_path"]).is_relative_to(locations["prefix"])
        assert Path(wbpp_smoke["native_script"]).is_relative_to(locations["prefix"])
    independent_smoke = None
    if args.require_independent_cuda or args.independent_request:
        smoke = call(["-c", INDEPENDENT_SMOKE])
        assert smoke.returncode == 0, smoke.stdout + smoke.stderr
        independent_smoke = json.loads(smoke.stdout)
        assert Path(independent_smoke["backend"]["module_path"]).is_relative_to(locations["prefix"])
        schema_response = call(["-m", "glass.agent_cli", "wbpp-independent-schema"])
        assert schema_response.returncode == 0, schema_response.stdout + schema_response.stderr
        assert json.loads(schema_response.stdout) == independent_smoke["schema"]
    capability = call(["-m", "glass.agent_cli", "capabilities"])
    assert capability.returncode == 0, capability.stdout + capability.stderr
    cap = json.loads(capability.stdout)
    assert cap["backends"]["cuda"] is True, cap
    source = root / "input with spaces"
    generated = call(["-m", "glass.cli", "synthetic", "--out", str(source),
                      "--frames", "8", "--width", "256", "--height", "256", "--known-shift"])
    assert generated.returncode == 0, generated.stderr
    jobs = {}
    for backend in ("cpu", "cuda"):
        request = {"api_version": "1", "input_root": str(source),
                   "output_dir": str(root / f"{backend}_job"), "backend": backend,
                   "options": {"timeout_seconds": 90}}
        if backend == "cuda":
            request["options"]["vram_budget_gb"] = 2
        response = call(["-m", "glass.agent_cli", "run", "--request", "-"], payload=request)
        job = json.loads(response.stdout)
        assert response.returncode == 0 and job["status"] == "succeeded", job
        assert not any("postcondition failed" in warning for warning in job["result"]["warnings"])
        assert Path(job["result"]["outputs"][0]["files"]["master"]).stat().st_size > 0
        jobs[backend] = job
    # Explicit CUDA requests must fail, not silently complete on CPU.
    request["output_dir"] = str(root / "unavailable_job")
    unavailable = call(["-m", "glass.agent_cli", "run", "--request", "-"],
                       payload=request, extra_env={"CUDA_VISIBLE_DEVICES": "-1"})
    unavailable_job = json.loads(unavailable.stdout)
    assert unavailable.returncode == 3, unavailable_job
    assert unavailable_job["error"]["code"] == "cuda_unavailable", unavailable_job
    wbpp_job = None
    if args.wbpp_request:
        payload = json.loads(args.wbpp_request.read_text(encoding="utf-8-sig"))
        result = call(["-m", "glass.agent_cli", "wbpp-run", "--request", "-"],
                      payload=payload, timeout=args.wbpp_timeout)
        wbpp_job = json.loads(result.stdout)
        assert result.returncode == 0 and wbpp_job["status"] == "succeeded", wbpp_job
    independent_job = None
    independent_unavailable = None
    independent_request_digest = None
    if args.independent_request:
        raw_request = args.independent_request.read_bytes()
        independent_request_digest = hashlib.sha256(raw_request).hexdigest()
        payload = json.loads(raw_request.decode("utf-8-sig"))
        result = call(["-m", "glass.agent_cli", "wbpp-independent-run", "--request", "-"],
                      payload=payload, timeout=args.wbpp_timeout)
        independent_job = json.loads(result.stdout)
        assert result.returncode == 0 and independent_job["status"] == "succeeded", independent_job
        assert independent_job["profile"] == "wbpp-3.1.2-independent-cuda-raw-v1"
        assert independent_job["wbpp_equivalence"] == "not_certified"
        payload["output_dir"] = str(root / "independent_cuda_unavailable")
        unavailable = call(["-m", "glass.agent_cli", "wbpp-independent-run", "--request", "-"],
                           payload=payload, extra_env={"CUDA_VISIBLE_DEVICES": "-1"})
        independent_unavailable = json.loads(unavailable.stdout)
        assert unavailable.returncode == 3, independent_unavailable
        assert independent_unavailable["error"]["code"] == "cuda_unavailable", independent_unavailable
    report = {"passed": True, "locations": locations, "capabilities": cap,
              "installed_versions": installed_versions, "wbpp_cuda_smoke": wbpp_smoke,
              "validated_wheels": validated_wheels,
              "wbpp_native_assisted_job": wbpp_job,
              "independent_cuda_smoke": independent_smoke,
              "wbpp_independent_job": independent_job,
              "independent_request_sha256": independent_request_digest,
              "independent_cuda_unavailable": independent_unavailable,
              "pixinsight_execution_requested": args.wbpp_request is not None,
              "jobs": jobs, "cuda_unavailable_error": unavailable_job["error"],
              "isolation": "-I, clean venv, no source path or CUDA toolkit on PATH"}
    (root / "validation.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"passed": True, "report": str(root / "validation.json")}, indent=2))


if __name__ == "__main__":
    main()
