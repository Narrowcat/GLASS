"""CPU-only audit of the probe's stored values against exact Fraction moments."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"


def read_json(path):
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf8"))


summary = read_json(BUILD / "probe_result.json")
records = [json.loads(line) for line in (BUILD / "probe_values.jsonl").read_text().splitlines()]
centers = [0., .50000000000000011, .12345678901234567]
truth = []
for n in [1, 15, 16, 17, 65535, 65536, 65537, 131073]:
    periods, remainder = divmod(n, 4096)
    tail = [Fraction((i * 13) % 4096, 4096) for i in range(remainder)]
    # 13 permutes all 4096 samples once per period; every input is exact F32.
    sx = periods * Fraction(4095, 2) + sum(tail, Fraction(0))
    sx2 = periods * Fraction(4095 * 8191, 6 * 4096) + sum((x*x for x in tail), Fraction(0))
    for center in centers:
        c = Fraction(center)
        truth.append([sx - n*c, sx2 - 2*c*sx + n*c*c])
mu = Fraction(1, 2) + Fraction(1, 2**52)
for center in centers:
    c = Fraction(center)
    truth.append([17*(mu-c), 17*(mu-c)**2 + Fraction(408, 2**40)])
assert len(truth) == 27

report = {mode: {"comparisons": 0, "max_absolute": 0., "max_relative_nonzero": 0.,
                 "worst_relative": None} for mode in ["fp64", "df64", "fp32"]}
for record in records:
    local_case = record["case"] % 73
    if local_case >= 27 or record["label"] != "vector finish":
        continue
    mode = report[record["actual_precision"]]
    for component, (actual, exact) in enumerate(zip(record["actual"], truth[local_case])):
        error = abs(Fraction(actual) - exact)
        mode["comparisons"] += 1
        mode["max_absolute"] = max(mode["max_absolute"], float(error))
        relative = float(error / abs(exact)) if exact else None
        if relative is not None and relative > mode["max_relative_nonzero"]:
            mode["max_relative_nonzero"] = relative
            mode["worst_relative"] = {
                "case": record["case"], "component": component, "actual": actual,
                "exact_numerator": str(exact.numerator), "exact_denominator": str(exact.denominator),
                "absolute_error": float(error), "reference_fp64": record["reference"][component],
            }
assert all(mode["comparisons"] == 54 for mode in report.values())
metadata = {
    "source_commit": "98ed9c19",
    "baseline": "1abcee215f15edc2bb6ae0225bb6d34af20b8b15",
    "actual_types": ["double", "glass_real::df64", "float"],
    "runtime_dispatch": "production selects each component; standalone explicitly instantiates each same production kernel type",
    "flags": ["CUDA13.2", "sm_120", "-O3", "-std=c++17", "--fmad=false"],
    "gpu_scope": "root-granted serial 219-case probe; no timing/fullstage",
    "summary": summary,
    "math_truth": {
        "scope": "27 vector input/center cases per mode; exact Fraction sum and squared-deviation of original Float32/Float64 inputs and original Double center",
        "output": report,
    },
    "files": {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
              for p in [BUILD / "probe_values.jsonl", BUILD / "preparation.json"]},
}
(HERE / "probe_audit.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
print(json.dumps({mode: data["max_relative_nonzero"] for mode, data in report.items()}))
