"""Development-only view-mode LocalNormalization oracle; never production input."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from wbpp_native_probe import write_json, write_probe_xisf


def make_inputs(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    source = root / "input"
    source.mkdir()
    yy, xx = np.indices((385, 513), dtype=np.float64)
    reference = np.asarray(0.2 + 0.02 * xx / 512 + 0.01 * yy / 384, dtype=np.float32)
    target = np.asarray(0.1 + 0.03 * xx / 512 + 0.02 * yy / 384, dtype=np.float32)
    paths = {}
    for name, array in {"reference": reference, "target": target}.items():
        path = source / (name + ".xisf")
        write_probe_xisf(path, array)
        paths[name] = path.as_posix()
    cases = []
    for scale in (32, 47, 48, 49, 63, 64, 95, 96, 97, 127, 128, 159, 160,
                  161, 192, 255, 256, 384, 512, 768, 1024, 1536, 1605):
        name = f"linear_scale_{scale}"
        (root / name).mkdir()
        cases.append({"name": name, "reference": paths["reference"], "target": paths["target"],
                      "parameters": {"scale": scale, "noScale": True, "rejection": False,
                                     "hotPixelFilterRadius": 0, "noiseReductionFilterRadius": 0,
                                     "lowClippingLevel": 0, "highClippingLevel": 1}})
    write_json(root / "config.json", {"schema_version": 1, "root": root.as_posix(),
                                       "cases": cases,
                                       "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                        for p in source.glob("*.xisf")}})


def launch(root: Path, executable: Path, timeout: float) -> dict:
    script = root / "launch.js"
    script.write_text("var GLASS_LN_CONFIG = " + json.dumps((root / "config.json").as_posix())
                      + ";\n" + Path(__file__).with_suffix(".js").read_text(encoding="utf-8"),
                      encoding="utf-8")
    args = [str(executable), "-n", "--automation-mode", "--no-startup-scripts",
            "--no-startup-check-updates", "-r=" + script.as_posix(), "--force-exit"]
    info = None
    if os.name == "nt":
        info = subprocess.STARTUPINFO()
        info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        info.wShowWindow = 0
    started = time.monotonic()
    with (root / "stdout.txt").open("wb") as out, (root / "stderr.txt").open("wb") as err:
        process = subprocess.Popen(args, stdout=out, stderr=err, startupinfo=info)
        result = {"arguments": args, "pid": process.pid, "status": "running",
                  "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest()}
        write_json(root / "launch.json", result)
        try:
            result["returncode"] = process.wait(timeout=timeout)
            result["status"] = "exited"
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            result["status"] = "interrupted_or_timed_out"
        result["elapsed_s"] = time.monotonic() - started
        write_json(root / "launch.json", result)
    return result


def collect(root: Path) -> dict:
    from glass.io.xisf_io import read_xisf_data, read_xisf_image_spec
    from glass.engine.wbpp_local_normalization import read_xnml
    result = {"native_reference_only": True, "images": {}, "models": {}}
    for path in sorted(root.glob("*/*.xisf")):
        if path.parent.name == "input":
            continue
        data = read_xisf_data(path, dtype=read_xisf_image_spec(path).dtype)
        np.save(path.with_suffix(".npy"), data)
        result["images"][path.relative_to(root).as_posix()] = {
            "shape": list(data.shape), "dtype": str(data.dtype), "min": float(data.min()),
            "max": float(data.max()), "mean": float(data.mean()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    for path in sorted(root.glob("*/*.xnml")):
        model = read_xnml(path)
        members = {field.name: getattr(model, field.name) for field in dataclasses.fields(model)}
        result["models"][path.relative_to(root).as_posix()] = {
            "metadata": {k: str(v) for k, v in members.items() if not isinstance(v, np.ndarray)},
            "arrays": {k: {"shape": list(v.shape), "min": float(v.min()), "max": float(v.max())}
                       for k, v in members.items() if isinstance(v, np.ndarray)},
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    write_json(root / "summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pixinsight", type=Path,
                        default=Path("C:/Program Files/PixInsight/bin/PixInsight.exe"))
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--existing-config", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.collect_only:
        print(json.dumps(collect(root)))
        return 0
    if not args.existing_config:
        make_inputs(root)
    if args.prepare_only:
        return 0
    print(json.dumps(launch(root, args.pixinsight, args.timeout)))
    report_path = root / "native_report.json"
    if not report_path.exists():
        return 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    collect(root)
    return 0 if report["completed"] and all(c["ok"] for c in report["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
