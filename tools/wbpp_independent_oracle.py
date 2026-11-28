"""Development-only, repeatable native PixInsight numerical oracle launcher.

No scientific algorithm is implemented here. Native pixels, parameters, and
full-precision JSON values are captured for independent implementation tests.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_hashes(value: object) -> dict[str, str]:
    """Hash existing absolute file references, without guessing missing outputs."""
    result: dict[str, str] = {}
    if isinstance(value, dict):
        for item in value.values():
            result.update(input_hashes(item))
    elif isinstance(value, list):
        for item in value:
            result.update(input_hashes(item))
    elif isinstance(value, str):
        path = Path(value)
        if path.is_absolute() and path.is_file():
            result[path.resolve().as_posix()] = sha256(path)
    return result


def prepare_raw_crop(root: Path, source_root: Path, crop_xywh: tuple[int, int, int, int],
                     counts: dict[str, int]) -> dict:
    """Copy stored FITS pixels and headers into a shared raw-only oracle fixture.

    Scaling is deliberately disabled: signed storage and BZERO/BSCALE remain
    paired, and no calibrated/native intermediate is accepted as input.
    """
    from astropy.io import fits

    root.mkdir(parents=True, exist_ok=True)
    destination = root / "input"
    destination.mkdir(exist_ok=False)
    x, y, w, h = crop_xywh
    manifest = {"schema_version": 1, "input_kind": "raw_fits_stored_pixel_crop",
                "source_root": source_root.resolve().as_posix(), "crop_xywh": list(crop_xywh),
                "coordinate_convention": "zero-based FITS stored array x,y; no flip or intensity conversion",
                "header_policy": "Preserve all original cards except dimensions and stale integrity checks; append crop history",
                "counts": counts, "files": []}
    for kind, count in counts.items():
        paths = sorted((source_root / kind).glob("*.fits"))[:count]
        if len(paths) != count:
            raise ValueError(f"Need {count} raw {kind} frames, found {len(paths)}")
        (destination / kind).mkdir()
        for source in paths:
            output = destination / kind / source.name
            with fits.open(source, memmap=True, do_not_scale_image_data=True) as hdus:
                if len(hdus) != 1 or hdus[0].data.ndim != 2:
                    raise ValueError("Expected a single 2D raw FITS image")
                original_shape = list(hdus[0].data.shape)
                pixels = hdus[0].data[y:y+h, x:x+w].copy()
                if pixels.shape != (h, w):
                    raise ValueError("Crop exceeds raw FITS image")
                header = hdus[0].header.copy()
                for key in ("CHECKSUM", "DATASUM"):
                    header.remove(key, ignore_missing=True, remove_all=True)
                header["NAXIS1"] = w
                header["NAXIS2"] = h
                header.add_history(f"Development raw crop x={x} y={y} width={w} height={h}; stored pixels unchanged")
                payload = pixels.tobytes(order="C")
                with output.open("xb") as stream:
                    stream.write(header.tostring(sep="", endcard=True, padding=True).encode("ascii"))
                    stream.write(payload)
                    stream.write(b"\0" * ((-len(payload)) % 2880))
            with fits.open(output, memmap=True, do_not_scale_image_data=True) as check:
                if check[0].data.tobytes() != payload:
                    raise ValueError("Stored FITS crop verification failed")
                if any(check[0].header.get(k) != header.get(k) for k in ("BITPIX", "BZERO", "BSCALE", "ROWORDER")):
                    raise ValueError("FITS scaling/orientation metadata changed")
            manifest["files"].append({
                "image_type": kind, "source": source.resolve().as_posix(), "path": output.resolve().as_posix(),
                "source_sha256": sha256(source), "sha256": sha256(output), "source_shape": original_shape,
                "crop_shape": list(pixels.shape), "stored_dtype": str(pixels.dtype),
                "stored_pixel_sha256": hashlib.sha256(payload).hexdigest(),
                "fits": {k: header.get(k) for k in ("BITPIX", "BZERO", "BSCALE", "ROWORDER", "EXPTIME", "EXPOSURE", "FILTER", "IMAGETYP")},
            })
    manifest["frame_count"] = len(manifest["files"])
    write_json(root / "input_manifest.json", manifest)
    return manifest


def read_pixels(path: Path, image_index: int = 0) -> tuple[np.ndarray, str]:
    """Decode uncompressed native output, including small embedded images."""
    with path.open("rb") as stream:
        prefix = stream.read(16)
        if prefix[:8] != b"XISF0100":
            raise ValueError(f"Not XISF: {path}")
        header = stream.read(struct.unpack("<I", prefix[8:12])[0]).decode("utf-8")
        root = ET.fromstring(header)
        images = [e for e in root.iter() if e.tag.split("}")[-1] == "Image"]
        image = images[image_index]
        if "compression" in image.attrib:
            raise ValueError("Oracle outputs must be uncompressed")
        dtype = np.dtype({"Float32": "<f4", "Float64": "<f8", "UInt8": "u1",
                          "UInt16": "<u2", "UInt32": "<u4"}[image.attrib["sampleFormat"]])
        w, h, c = map(int, image.attrib["geometry"].split(":"))
        location = image.attrib["location"].split(":")
        if location[0] == "attachment":
            stream.seek(int(location[1]))
            pixels = stream.read(int(location[2]))
        elif location[0] == "embedded":
            node = next(e for e in image if e.tag.split("}")[-1] == "Data")
            if node.attrib.get("encoding", "base64") != "base64" or "compression" in node.attrib:
                raise ValueError("Unsupported embedded encoding")
            pixels = base64.b64decode(node.text or "")
        else:
            raise ValueError(f"Unsupported XISF location: {location}")
    result = np.frombuffer(pixels, dtype=dtype).copy().reshape(c, h, w)
    return (result[0] if c == 1 else result), header


def collect(root: Path) -> dict:
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    result = {"native_reference_only": True, "outputs": {}}
    for case in config["cases"]:
        for path in sorted((root / case["name"]).glob("*.xisf")):
            pixels, header = read_pixels(path)
            np.save(path.with_suffix(".npy"), pixels)
            path.with_suffix(".header.xml").write_text(header, encoding="utf-8")
            result["outputs"][path.relative_to(root).as_posix()] = {
                "shape": list(pixels.shape), "dtype": str(pixels.dtype),
                "minimum": float(pixels.min()), "maximum": float(pixels.max()),
                "sha256": sha256(path),
                "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
            }
    report_path = root / "native_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for row in report["cases"]:
            for output in row.get("json_outputs", []):
                path = Path(output["path"])
                pixels = np.asarray(json.loads(path.read_text(encoding="utf-8")),
                                    dtype=output["dtype"]).reshape(output["shape"])
                np.save(path.with_suffix(".npy"), pixels)
                result["outputs"][path.relative_to(root).as_posix()] = {
                    "shape": list(pixels.shape), "dtype": str(pixels.dtype), "sha256": sha256(path),
                }
    write_json(root / "pixel_summary.json", result)
    return result


def launch(root: Path, executable: Path, timeout: float = 300) -> dict:
    root = root.resolve()
    config_path = root / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if Path(config["root"]).resolve() != root:
        raise ValueError("config.root must equal the launch directory")
    if (root / "native_report.json").exists() or (root / "launch.json").exists():
        raise FileExistsError("Use a fresh job directory to preserve native evidence")
    for case in config["cases"]:
        if not case["name"] or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in case["name"]):
            raise ValueError("case.name must be a simple path component")
        (root / case["name"]).mkdir(exist_ok=True)
    script = root / "launch.js"
    script.write_text('#engine v8\nvar GLASS_ORACLE_CONFIG = ' + json.dumps(config_path.as_posix()) + ';\n'
                      + Path(__file__).with_suffix(".js").read_text(encoding="utf-8"), encoding="utf-8")
    return launch_script(root, script, executable, timeout, config)


def launch_script(root: Path, script: Path, executable: Path, timeout: float = 300,
                  inputs: object = None) -> dict:
    """Run an explicitly supplied development script in an owned hidden process.

    The script owns its output protocol. Never evaluates scripts in an existing
    PixInsight instance, and terminates only the process created by this call.
    """
    root = root.resolve()
    script = script.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "launch.json").exists():
        raise FileExistsError("Use a fresh launch directory to preserve evidence")
    args = [str(executable), "-n", "--automation-mode", "--no-startup-scripts",
            "--no-startup-check-updates", "-r=" + script.as_posix(), "--force-exit"]
    startupinfo = None
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = 0
    result = {"arguments": args, "script_sha256": sha256(script),
              "executable_sha256": sha256(executable), "input_sha256": input_hashes(inputs)}
    if (root / "config.json").is_file():
        result["config_sha256"] = sha256(root / "config.json")
    started = time.monotonic()
    with (root / "stdout.txt").open("wb") as out, (root / "stderr.txt").open("wb") as err:
        process = subprocess.Popen(args, stdout=out, stderr=err, startupinfo=startupinfo)
        result.update(pid=process.pid, status="running")
        write_json(root / "launch.json", result)
        try:
            result.update(returncode=process.wait(timeout=timeout), status="exited")
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            result["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "timed_out"
        finally:
            result["elapsed_s"] = time.monotonic() - started
            write_json(root / "launch.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pixinsight", type=Path, default=Path("C:/Program Files/PixInsight/bin/PixInsight.exe"))
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--script", type=Path, help="Run an explicit development script; no automatic collection")
    args = parser.parse_args()
    if args.script:
        result = launch_script(args.root, args.script, args.pixinsight, args.timeout)
        print(json.dumps(result))
        return 0 if result.get("returncode") == 0 else 1
    if args.collect_only:
        print(json.dumps(collect(args.root)))
        return 0
    print(json.dumps(launch(args.root, args.pixinsight, args.timeout)))
    report_path = args.root / "native_report.json"
    if not report_path.exists():
        return 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    collect(args.root)
    return 0 if report["completed"] and all(c["ok"] for c in report["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
