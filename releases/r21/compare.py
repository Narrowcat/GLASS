"""Compare two successful fixed-science WBPP jobs after their GPU processes have exited."""
import argparse
import json
from pathlib import Path

FINAL_ARRAYS = {
    "integration/master.npy", "integration/coverage.npy",
    "integration/rejection_high.npy", "integration/rejection_low.npy",
    "drizzle/pixels.npy", "drizzle/weights.npy",
}


def read(path):
    return json.loads(path.read_bytes())


def science(directory):
    job = read(directory / "job.json")
    if job["status"] != "succeeded":
        raise ValueError(f"Incomplete job in {directory}")

    def details(stage):
        return [e["detail"] if "detail" in e else read(directory / e["detail_path"])
                for e in job["stages"] if e["stage"] == stage and e["status"] == "succeeded"]

    metrics = {}
    for path in (directory / "calibrated").glob("*_measurement.json"):
        record = read(path)
        metrics[path.name] = {k: record[k] for k in ("ic", "ss", "statistics", "failed") if k in record}
    ledger = {k: v for k, v in job["result"].items() if k.endswith("source_ids")}
    result = {"ledger": ledger, "measurements": metrics, "selection": details("frame_selection"),
              "reference_ids": [r["source_id"] for r in details("registration_reference")]}
    if not all(result.values()):
        raise ValueError(f"Missing fixed-science records in {directory}")
    return result


def same_bytes(left, right):
    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open("rb") as first, right.open("rb") as second:
        while block := first.read(8 << 20):
            if block != second.read(len(block)):
                return False
    return True


def inventory(directory):
    return {p.relative_to(directory).as_posix() for p in directory.rglob("*")
            if p.suffix in {".npy", ".npz"} and "cache_spill" not in p.relative_to(directory).parts}


def compare(reference, result, finals_only):
    left, right = science(reference), science(result)
    names = FINAL_ARRAYS if finals_only else inventory(reference) | inventory(result) | FINAL_ARRAYS
    different = [n for n in sorted(names) if not (reference/n).is_file() or not (result/n).is_file()
                 or not same_bytes(reference/n, result/n)]
    fields = [k for k in left if left[k] != right[k]]
    return {"scope": "six retained final arrays" if finals_only else "all saved arrays",
            "array_count": len(names), "binary_differences": different, "scientific_differences": fields,
            "measurement_count": len(right["measurements"]), "reference_ids": right["reference_ids"],
            "equal": not (different or fields)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--finals-only", action="store_true", help="Compare the six retained integration and drizzle arrays")
    args = parser.parse_args()
    report = compare(args.reference, args.result, args.finals_only)
    print(json.dumps(report, indent=2))
    return 0 if report["equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
