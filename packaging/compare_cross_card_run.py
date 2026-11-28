"""Freeze/read a small CPU reference; compare whole arrays by verified SHA256.

No GPU execution. A hash mismatch is reported for numerical follow-up, never
converted into a scientific pass. Exact full arrays imply exact central90 ROI
and identical aperture sums against this FP64 reference.
"""
from pathlib import Path
import argparse
import collections
import hashlib
import json
import math
import struct


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def canonical(path):
    text = str(path)
    if text.startswith("\\\\?\\"):
        text = text[4:]
    return Path(text).resolve()


def science_records(root):
    result = {}
    for file in sorted((root / "calibrated").glob("*_measurement.json")):
        data = read(file)
        if file.name.endswith("_ic_measurement.json"):
            result[file.name] = dict(ic=data["ic"], statistics={k: v for k, v in data["statistics"].items() if k != "audit"})
        else:
            result[file.name] = dict(**{k: data[k] for k in ("ic", "signal", "ss", "catalogs")},
                                    statistics={k: data["statistics"][k] for k in ("minimum", "maximum", "ssMedian", "ssMedianMeanDev")})
    assert len(result) == 40
    return result


def reference_choices(root, job):
    result = {}
    for row in job["stages"]:
        if row["status"] == "succeeded" and row["stage"] in ("registration_reference", "ln_reference"):
            detail = read(root / row["detail_path"])
            result[row["stage"]] = detail["selection"] if row["stage"] == "ln_reference" else {
                k: detail[k] for k in ("source_id", "rows", "by_group", "failed_group_ids")}
    assert set(result) == {"registration_reference", "ln_reference"}
    return result


def snapshot(root):
    root = canonical(root)
    job = read(root / "job.json")
    assert job["status"] == "succeeded"
    arrays = {}
    for group, planes in job["result"]["masters"].items():
        for kind, entry in planes.items():
            path = canonical(entry["path"])
            assert path.is_relative_to(root)
            arrays["master/" + group + "/" + kind] = dict(relative=path.relative_to(root).as_posix(),
                                                          bytes=path.stat().st_size, sha256=sha(path))
    for kind, file in job["result"]["outputs"].items():
        path = canonical(file)
        assert path.is_relative_to(root)
        arrays["final/" + kind] = dict(relative=path.relative_to(root).as_posix(), bytes=path.stat().st_size, sha256=sha(path))
    assert len(arrays) == 18
    models = {file.relative_to(root).as_posix(): sha(file) for name in ("registered", "local_normalization")
              for file in (root / name).glob("*.npz")}
    decisions = {k: job["result"][k] for k in ("included_source_ids", "registration_failed_source_ids", "ln_failed_source_ids",
                                             "measurement_failed_source_ids", "frame_selection_rejected_source_ids")}
    return dict(arrays=arrays, models=models, science=science_records(root), decisions=decisions,
                references=reference_choices(root, job))


def changed(left, right, path=""):
    changes = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right), key=str):
            p = path + "/" + str(key)
            changes.extend(changed(left[key], right[key], p) if key in left and key in right else [p])
    elif isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            changes.append(path + "/length")
        for i, (x, y) in enumerate(zip(left, right)):
            changes.extend(changed(x, y, path + "/" + str(i)))
    elif isinstance(left, float) and isinstance(right, float):
        if struct.pack("d", left) != struct.pack("d", right):
            changes.append(path)
    elif type(left) is not type(right) or left != right:
        changes.append(path)
    return changes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "compare"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    current = snapshot(a.run)
    if a.action == "freeze":
        result = dict(scope="Full24 complete18arrays + 40IC/SS science records + models and reference/decision lists", snapshot=current)
    else:
        baseline = read(a.reference)["snapshot"]
        array_changes = changed(baseline["arrays"], current["arrays"])
        metadata_changes = changed(baseline["science"], current["science"])
        model_changes = changed(baseline["models"], current["models"])
        decision_changes = changed(baseline["decisions"], current["decisions"])
        reference_changes = changed(baseline["references"], current["references"])
        exact = not any((array_changes, metadata_changes, model_changes, decision_changes, reference_changes))
        job = read(a.run / "job.json")
        groups = collections.defaultdict(lambda: dict(count=0, callable_s=0., admission_s=0.))
        for line in (a.run / "scheduler_events.jsonl").read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row["event"] == "compute_published":
                name = row["stage"].split(":")[0]
                if name.startswith("master_"):
                    name = "master"
                groups[name]["count"] += 1
                groups[name]["callable_s"] += row.get("callable_s", 0.)
                groups[name]["admission_s"] += row.get("admission_s", 0.)
        result = dict(status="passed" if exact else "numerical_followup_required", exact_gate=exact,
                      arrays_checked=18, science_records_checked=40, models_checked=len(current["models"]),
                      arrays_bitexact=not array_changes, scientific_metadata_bitexact=not metadata_changes,
                      models_bitexact=not model_changes, decisions_same=not decision_changes, references_same=not reference_changes,
                      differences=dict(arrays=array_changes[:50], metadata=metadata_changes[:100], models=model_changes[:50],
                                       decisions=decision_changes[:50], references=reference_changes[:50]),
                      central90_roi_and_r8_r12_vs_fp64="identical_from_full_array_bitexactness" if not array_changes else "pending_numeric_comparison",
                      wall_s=job["elapsed_seconds"], stage_table=dict(groups), scheduler=job["result"]["scheduler"],
                      candidate_snapshot=current, reference_sha256=sha(a.reference))
    assert not a.out.exists()
    a.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("snapshot", "candidate_snapshot", "scheduler", "stage_table")}))


if __name__ == "__main__":
    main()
