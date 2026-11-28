"""Reproducible small numerical probes of installed PixInsight native processes.

This is a reference-data generator, not an implementation or an equivalence test.
All generated files live under --root; a fresh hidden PixInsight instance is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import struct

import numpy as np
from astropy.io import fits


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def enum(name: str) -> dict[str, str]:
    return {"enum": name}


def write_probe_xisf(path: Path, data: np.ndarray) -> None:
    """Write one uncompressed float32 image without a FITS reader's range policy."""
    array = np.asarray(data, dtype="<f4", order="C")
    if array.ndim != 2:
        raise ValueError("probe images must be two dimensional")
    height, width = array.shape
    header = (f'<?xml version="1.0" encoding="UTF-8"?>'
              f'<xisf version="1.0" xmlns="http://www.pixinsight.com/xisf">'
              f'<Image geometry="{width}:{height}:1" sampleFormat="Float32" bounds="0:1" colorSpace="Gray" '
              f'location="attachment:4096:{array.nbytes}"/></xisf>').encode("utf-8")
    if len(header) + 16 > 4096:
        raise ValueError("probe header is too large")
    with path.open("xb") as stream:
        stream.write(b"XISF0100" + struct.pack("<II", len(header), 0) + header)
        stream.write(b"\0" * (4096 - 16 - len(header)))
        stream.write(array.tobytes())


def make_integration_inputs(root: Path) -> dict:
    """Independent random stacks across sample counts and algorithm controls."""
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(1951707)
    source = root / "input"
    source.mkdir()
    cases = []
    for count in [3, 8, 15, 50]:
        stack = rng.normal(0.3, 0.03, (count, 128, 128)).astype(np.float32)
        contamination = rng.random(stack.shape) < 0.08
        stack[contamination] = rng.uniform(0.01, 0.9, np.count_nonzero(contamination))
        stack[:, 64, 10] = 0.2
        stack[-1, 64, 10] = 0.8
        stack[:, 64, 11] = np.linspace(-0.1, 0.2, count)
        stack[:, 64, 12] = 0.2
        paths = []
        for i, frame in enumerate(stack):
            path = source / f"n{count}_{i:03d}.xisf"
            write_probe_xisf(path, frame)
            paths.append(path.as_posix())
        for suffix, rejection, alpha, fraction, clip in [
            ("esd", "Rejection_ESD", 0.05, 0.3, False),
            ("esd_strict", "Rejection_ESD", 0.001, 0.1, False),
            ("esd_loose_range", "Rejection_ESD", 0.2, 0.5, True),
            ("winsor", "WinsorizedSigmaClip", 0.05, 0.3, False),
        ]:
            name = f"ii_n{count}_{suffix}"
            (root / name).mkdir()
            parameters = {
                "images": [[True, p, "", ""] for p in paths],
                "inputHints": "", "combination": enum("Average"),
                "weightMode": enum("DontCare"), "normalization": enum("NoNormalization"),
                "rejectionNormalization": enum("NoRejectionNormalization"),
                "rejection": enum(rejection), "esdOutliersFraction": fraction,
                "esdAlpha": alpha, "esdLowRelaxation": 1.0, "clipLow": True, "clipHigh": True,
                "sigmaLow": 4.0, "sigmaHigh": 3.0, "winsorizationCutoff": 5.0,
                "rangeClipLow": clip, "rangeLow": 0, "rangeClipHigh": False,
                "mapRangeRejection": True, "generateIntegratedImage": True,
                "generateRejectionMaps": True, "generateDrizzleData": False,
                "evaluateSNR": False, "useCache": False, "showImages": False,
                "noGUIMessages": True, "subtractPedestals": False,
                "truncateOnOutOfRange": False, "useFileThreads": False,
            }
            cases.append({"name": name, "process": "ImageIntegration", "parameters": parameters})
    config = {"schema_version": 1, "root": root.as_posix(), "cases": cases,
              "coordinates_yx": {"one_high": [64, 10], "range": [64, 11], "constant": [64, 12]},
              "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(source.glob("*.xisf"))}}
    write_json(root / "config.json", config)
    return config


def make_inputs(root: Path) -> dict:
    root.mkdir(parents=True, exist_ok=False)
    source = root / "input"
    source.mkdir()
    rng = np.random.default_rng(1951706)
    size = 128
    bias = np.full((size, size), 0.1, dtype=np.float32)
    raw = np.asarray(0.1 + rng.normal(0, 0.001, (size, size)), dtype=np.float32)
    positive = np.asarray(0.15 + rng.normal(0, 0.001, (size, size)), dtype=np.float32)
    positive[64, 64] = 0.8
    positive[0, 0] = 0.8
    positive[20, 20:22] = 0.8
    flat = np.linspace(0.01, 0.9, size * size, dtype=np.float32).reshape(size, size) ** 2
    flat[0, :5] = [0, 1e-8, 0.001, 0.025, 0.049]
    dark = np.asarray(rng.normal(0.1, 0.0001, bias.shape), dtype=np.float32)
    dark[64, 64] = 0.7
    dark[0, 0] = 0.7
    dark[20, 20:22] = 0.7
    inputs = {"bias": bias, "negative_tail": raw, "positive_hot": positive, "flat": flat,
              "dark_hot": dark, "dim_constant": np.full_like(bias, 1e-6),
              "constant": np.full_like(bias, 0.2), "small_bias": bias[:64, :64],
              "small_negative_tail": raw[:64, :64]}
    paths = {}
    for name, data in inputs.items():
        path = source / f"{name}.fits"
        fits.writeto(path, data)
        paths[name] = path.as_posix()
    conversions = []
    for name in ["bias", "small_bias", "flat", "dark_hot"]:
        target = str(Path(paths[name]).with_suffix(".xisf")).replace("\\", "/")
        conversions.append({"source": paths[name], "target": target})
        paths[name] = target
    cases = []

    def ic(name: str, target: str, **params):
        out = root / name
        out.mkdir()
        baseline = {
            "targetFrames": [[True, paths[target]]], "enableCFA": False,
            "inputHints": "fits-keywords normalize", "outputHints": "no-compress-data",
            "pedestalMode": enum("Literal"), "pedestal": 0,
            "masterBiasEnabled": True, "masterBiasPath": paths["bias"],
            "masterDarkEnabled": False, "masterFlatEnabled": False,
            "calibrateBias": False, "calibrateDark": False, "calibrateFlat": False,
            "optimizeDarks": False, "cosmeticCorrectionLow": False,
            "cosmeticCorrectionHigh": False, "cosmeticHighSigma": 10,
            "cosmeticKernelRadius": 1, "evaluateNoise": False, "evaluateSignal": False,
            "outputDirectory": out.as_posix(), "outputExtension": ".xisf",
            "outputPostfix": "_c", "outputSampleFormat": enum("f32"),
            "outputPedestal": 0, "outputPedestalMode": enum("OutputPedestal_Literal"),
            "autoPedestalLimit": 0.0001, "overwriteExistingFiles": False,
            "noGUIMessages": True, "onError": enum("Abort"), "useFileThreads": False,
        }
        baseline.update(params)
        cases.append({"name": name, "process": "ImageCalibration", "parameters": baseline})

    ic("ic_literal0", "negative_tail")
    ic("ic_literal100", "negative_tail", outputPedestal=100)
    for limit in [0.0001, 0.001, 0.01]:
        ic(f"ic_auto_{limit}", "negative_tail", outputPedestalMode=enum("OutputPedestal_Auto"),
           autoPedestalLimit=limit)
    ic("ic_small_auto", "small_negative_tail", masterBiasPath=paths["small_bias"],
       outputPedestalMode=enum("OutputPedestal_Auto"))
    ic("ic_hot_off", "positive_hot")
    ic("ic_hot_on", "positive_hot", cosmeticCorrectionHigh=True)
    ic("ic_positive_auto", "positive_hot", outputPedestalMode=enum("OutputPedestal_Auto"))
    for enabled in [False, True]:
        ic(f"ic_dark_hot_{enabled}", "positive_hot", masterBiasEnabled=False,
           masterDarkEnabled=True, masterDarkPath=paths["dark_hot"], cosmeticCorrectionHigh=enabled)
    for clip in [0.0, 0.05, 0.25]:
        ic(f"ic_flat_{clip}", "constant", masterBiasEnabled=False,
           masterFlatEnabled=True, masterFlatPath=paths["flat"], flatScaleClippingFactor=clip)
    ic("ic_dim_flat", "dim_constant", masterBiasEnabled=False,
       masterFlatEnabled=True, masterFlatPath=paths["flat"], flatScaleClippingFactor=0.05)
    vectors = {
        "mixed_outliers": [0.01, 0.19, 0.191, 0.192, 0.193, 0.194, 0.195, 0.196, 0.197,
                           0.198, 0.199, 0.20, 0.201, 0.202, 0.203, 0.204, 0.205, 0.206, 0.5, 0.8],
        "range_zero": [0, 0, *np.linspace(0.01, 0.18, 18).tolist()],
        "constant": [0.2] * 20,
        "one_high": [0.2] * 19 + [0.8],
        "two_high": [0.2] * 18 + [0.6, 0.8],
        "six_high": [*np.linspace(0.19, 0.21, 14).tolist(), 0.4, 0.45, 0.5, 0.55, 0.6, 0.8],
    }
    stack_paths = []
    coordinates = {key: [64, 10 + i] for i, key in enumerate(vectors)}
    for i in range(20):
        data = np.asarray(rng.normal(0.2, 0.001, (size, size)), dtype=np.float32)
        for key, vector in vectors.items():
            y, x = coordinates[key]
            data[y, x] = vector[i]
        path = source / f"stack_{i:02d}.fits"
        fits.writeto(path, data)
        stack_paths.append(path.as_posix())
    for name, rejection, clip in [("ii_esd", "Rejection_ESD", False),
                                  ("ii_esd_range", "Rejection_ESD", True),
                                  ("ii_range", "NoRejection", True)]:
        (root / name).mkdir()
        cases.append({"name": name, "process": "ImageIntegration", "parameters": {
            "images": [[True, p, "", ""] for p in stack_paths],
            "inputHints": "fits-keywords normalize", "combination": enum("Average"),
            "weightMode": enum("DontCare"), "normalization": enum("NoNormalization"),
            "rejectionNormalization": enum("NoRejectionNormalization"),
            "rejection": enum(rejection), "esdOutliersFraction": 0.3, "esdAlpha": 0.05,
            "esdLowRelaxation": 1.0, "clipLow": True, "clipHigh": True,
            "rangeClipLow": clip, "rangeLow": 0, "rangeClipHigh": False,
            "mapRangeRejection": True, "generateIntegratedImage": True,
            "generateRejectionMaps": True, "generateDrizzleData": False,
            "evaluateSNR": False, "useCache": False, "showImages": False,
            "noGUIMessages": True, "subtractPedestals": False,
            "truncateOnOutOfRange": False, "useFileThreads": False,
        }})
    config = {"schema_version": 1, "root": root.as_posix(), "cases": cases,
              "conversions": conversions,
              "sample_vectors": vectors, "coordinates_yx": coordinates,
              "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(source.glob("*.fits"))}}
    write_json(root / "config.json", config)
    return config


def launch_probe(root: Path, executable: Path, timeout: float = 180) -> dict:
    config_path = root / "config.json"
    script_source = Path(__file__).with_suffix(".js")
    script = root / "launch.js"
    script.write_text("var GLASS_PROBE_CONFIG = " + json.dumps(config_path.as_posix()) + ";\n"
                      + script_source.read_text(encoding="utf-8"), encoding="utf-8")
    args = [str(executable), "-n", "--automation-mode", "--no-startup-scripts",
            "--no-startup-check-updates", "-r=" + script.as_posix(), "--force-exit"]
    startupinfo = None
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = 0
    started = time.monotonic()
    with (root / "stdout.txt").open("wb") as stdout, (root / "stderr.txt").open("wb") as stderr:
        process = subprocess.Popen(args, stdout=stdout, stderr=stderr, startupinfo=startupinfo)
        write_json(root / "launch.json", {"arguments": args, "pid": process.pid,
                   "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
                   "status": "running"})
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # Stop only the exact child created above, never an existing PI instance.
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            result = {"arguments": args, "pid": process.pid, "status": "timed_out",
                      "elapsed_s": time.monotonic() - started}
            write_json(root / "launch.json", result)
            return result
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            raise
    result = {"arguments": args, "pid": process.pid, "returncode": code,
              "elapsed_s": time.monotonic() - started, "status": "exited"}
    write_json(root / "launch.json", result)
    return result


def collect(root: Path) -> dict:
    from glass.io.xisf_io import read_xisf_data, read_xisf_header_prefix, read_xisf_image_spec
    import re

    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    result = {"schema_version": 1, "native_reference_only": True, "outputs": {}}
    output_paths = (path for case in config["cases"]
                    for path in (root / case["name"]).glob("*.xisf"))
    for path in sorted(output_paths):
        data = read_xisf_data(path, dtype=read_xisf_image_spec(path).dtype)
        np.save(path.with_suffix(".npy"), data)
        text = read_xisf_header_prefix(path)
        result["outputs"][path.relative_to(root).as_posix()] = {
            "shape": list(data.shape), "dtype": str(data.dtype),
            "minimum": float(data.min()), "maximum": float(data.max()),
            "median": float(np.median(data)), "mean": float(np.mean(data)),
            "zero_count": int(np.count_nonzero(data == 0)),
            "samples": {key: float(data[y, x]) for key, (y, x) in config["coordinates_yx"].items()
                        if y < data.shape[0] and x < data.shape[1]},
            "pedestal_attributes": re.findall(r'<FITSKeyword[^>]+name="PEDESTAL"[^>]*/>', text),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    write_json(root / "pixel_summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pixinsight", type=Path,
                        default=Path("C:/Program Files/PixInsight/bin/PixInsight.exe"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--existing-config", action="store_true")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--suite", choices=["calibration", "integration"], default="calibration")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.collect_only:
        print(json.dumps(collect(root)))
        return 0
    if not args.existing_config:
        (make_integration_inputs if args.suite == "integration" else make_inputs)(root)
    if args.prepare_only:
        print(json.dumps({"config": (root / "config.json").as_posix()}))
        return 0
    result = launch_probe(root, args.pixinsight, args.timeout)
    print(json.dumps(result))
    if (root / "native_report.json").exists():
        report = json.loads((root / "native_report.json").read_text(encoding="utf-8"))
        collect(root)
        return 0 if report["completed"] and all(c["ok"] for c in report["cases"]) else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
