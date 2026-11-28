"""Extract production kernels and pristine 1abcee21 kernels for the serial GPU probe.

This script is CPU-only. Build/run commands are in manifest.json; GPU execution
is intentionally separate from preparation and compilation.
"""
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BASE = "1abcee215f15edc2bb6ae0225bb6d34af20b8b15"


def baseline(path):
    return subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=ROOT).decode("utf8")


def function(source, name):
    match = re.search(r"^[^\n]*\b" + re.escape(name) + r"\([^;\n]*", source, re.M)
    if not match:
        raise ValueError(name)
    start = match.start()
    opening = source.index("{", match.start())
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


measurement_path = "cpp/cuda/wbpp_measurement_kernels.cu"
detector_path = "cpp/cuda/wbpp_star_detector_kernels.cu"
sources = {}
for prefix, path in [("mom", measurement_path), ("det", detector_path)]:
    sources[prefix + "_old"] = baseline(path)
    sources[prefix + "_new"] = (ROOT / path).read_text(encoding="utf8")

moments = ["precise_moments", "precise_finish", "image_moment_rows", "image_moment_finish", "mrs_samples"]
detector = ["moment_blocks", "finish_moments"]
output = '#pragma once\n#include "wbpp_real.cuh"\n#include <math_constants.h>\n'
kernel_hashes = {}
for name, source in sources.items():
    kernels = moments if name.startswith("mom") else detector
    output += f"namespace {name} {{\n"
    for kernel in kernels:
        text = function(source, kernel)
        output += text + "\n"
        kernel_hashes[f"{name}.{kernel}"] = hashlib.sha256(text.encode()).hexdigest()
    output += "}\n"

# These controls, rank operations and B3 experiment boundaries are unchanged.
unchanged = {
    "measurement": ["b3_2d", "rank_value", "node_geometry", "geometry_stats_parts",
                    "geometry_stats_finish", "geometry_radius_parts", "geometry_radius_finish",
                    "traversal_keys", "scalar_evaluation", "background_residual"],
    "detector": ["select_rank", "median", "sort_descending", "make_gaussian", "auto_size",
                 "grow_segments", "threshold_map", "reject_neighbors", "native_flux_order"],
}
for name in unchanged["measurement"]:
    assert function(sources["mom_old"], name) == function(sources["mom_new"], name), name
for name in unchanged["detector"]:
    assert function(sources["det_old"], name) == function(sources["det_new"], name), name
assert "bool take=pixel>lo&&pixel<hi;" in sources["mom_new"]
assert "__shared__ int counts[16]" in sources["mom_new"]
assert "parts[3*blockIdx.x+2]=counts[0]" in sources["mom_new"]
assert "if(k==2){double sum=0,error=0;" in sources["mom_new"]
assert "iteration>16" in sources["mom_new"]
assert "it<=200" in sources["det_new"]
assert "iteration==9" in sources["det_new"]

build = HERE / "build"
build.mkdir(exist_ok=True)
(build / "extracted_kernels.cuh").write_text(output, encoding="utf8")
report = {"baseline": BASE, "kernel_hashes": kernel_hashes,
          "unchanged_functions": unchanged, "gpu_executed": False,
          "checks": "passed: exact count lane/finish, lo-hi predicates, iteration caps, rank/B3/control functions"}
(build / "preparation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
print(json.dumps({"status": "prepared", "kernels": len(kernel_hashes), "unchanged_functions": sum(map(len, unchanged.values()))}))
