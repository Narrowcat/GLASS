"""Run installed WBPP through LocalNormalization, export its actual groups.

Calibration, measurement, registration and LN estimation are native PixInsight
CPU stages. This adapter makes no GPU or standalone-engine claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from glass.wbpp_parameters import build_wbpp_arguments
from glass.wbpp_group_parameters import validate_group_overrides, verify_group_overrides


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def input_frame_inventory(manifest: dict[str, Any]) -> dict[str, Any]:
    """Summarize the saved pre-execution groups, deduplicating PRE/POST members.

    Post-execution calibration groups may contain a generated master instead of
    its raw inputs. They are intentionally never used as membership evidence.
    """
    groups = manifest.get("input_groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Native manifest lacks pre-execution input group evidence")
    frames: dict[str, dict[str, Any]] = {}
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("source_frames"), list):
            raise ValueError("Invalid native input group")
        for frame in group["source_frames"]:
            if not isinstance(frame, dict):
                raise ValueError("Invalid native input frame")
            path = frame.get("source_path")
            kind = frame.get("image_type")
            if not isinstance(path, str) or not path or type(kind) is not int:
                raise ValueError("Invalid native input frame identity")
            key = os.path.normcase(path.replace("\\", "/"))
            if key in frames:
                if frames[key]["image_type"] != kind:
                    raise ValueError("Native input frame has conflicting image types")
                frames[key]["group_ids"].append(group.get("id"))
            else:
                frames[key] = {**frame, "group_ids": [group.get("id")]}
    counts: dict[str, int] = {}
    for frame in frames.values():
        kind = str(frame["image_type"])
        counts[kind] = counts.get(kind, 0) + 1
    return {"source": "native_pre_execution_groups", "source_frame_count": len(frames),
            "counts_by_image_type": counts, "frames": list(frames.values())}


def prepare_config(
    root: Path, *, files: list[str], directories: list[str],
    parameters: dict[str, Any], source_root: Path,
    group_overrides: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    group_overrides = validate_group_overrides(group_overrides)
    for name, value in parameters.items():
        if name in {
            "integrate", "localNormalization", "imageRegistration", "usePipelineScript",
            "usePipelineBuilderScript", "frameSelectionInteractive", "localNormalizationInteractiveMode",
            "platesolveFallbackManual", "platesolve", "autocrop", "recombineRGB", "outputDirectory",
        }:
            raise ValueError(f"{name} is controlled by the native preparation profile")
    # Fixed controls are recorded. This stage produces registered images and LN
    # models; final master postprocessing belongs to the integration backend.
    effective = {
        "platesolve": False, "reuseLastReferenceFrames": False,
        "reuseLastLNReferenceFrames": False,
        **parameters,
        "integrate": True, "localNormalization": True, "imageRegistration": True,
        "autocrop": False, "recombineRGB": False,
        "usePipelineScript": False, "usePipelineBuilderScript": False,
        "frameSelectionInteractive": False, "localNormalizationInteractiveMode": False,
        "platesolveFallbackManual": False, "outputDirectory": (root / "wbpp").as_posix(),
    }
    # Retain shared validation; image paths travel in JSON instead of the
    # Windows command line, whose total size is limited to 32767 UTF-16 units.
    validated_args = build_wbpp_arguments(effective, files=files, directories=directories)
    args = [arg for arg in validated_args if not arg.startswith(("file=", "dir="))]
    main_path = source_root / "BPP-Main.js"
    if not main_path.is_file():
        raise ValueError(f"Installed WBPP main script missing: {main_path}")
    if not files and not directories:
        raise ValueError("At least one explicit input file or directory is required")
    root.mkdir(parents=True, exist_ok=False)
    (root / "wbpp").mkdir()
    config = {
        "schema_version": 1, "root": root.as_posix(), "files": files,
        "directories": directories, "requested_parameters": parameters,
        "group_overrides": group_overrides,
        "input_transport": "json_file_list",
        "effective_requested_parameters": effective, "runtime_arguments": args,
        "internal_profile_controls": {"autoIntegrationMode": False,
            "final_light_integration": "deferred_after_native_pipeline_build"},
        "source_root": source_root.as_posix(),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(source_root.glob("BPP-*.js"))},
    }
    _write_json(root / "config.json", config)
    source = Path(__file__).with_name("wbpp_native_prepare.js").read_text(encoding="utf-8")
    source = source.replace('"GLASS_WBPP_MAIN"', json.dumps(main_path.as_posix()))
    prefix = "var GLASS_PREPARE_CONFIG = " + json.dumps((root / "config.json").as_posix()) + ";\n"
    (root / "launch.js").write_text(prefix + source, encoding="utf-8")
    return config


def launch_prepare(root: Path, executable: Path, timeout: float = 3600) -> dict[str, Any]:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    root = root.resolve()
    manifest_path = root / "native_prepare.json"
    if manifest_path.exists():
        raise ValueError("A native preparation manifest already exists; use a fresh job directory")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    validate_group_overrides(config.get("group_overrides"))
    script_arg = ",".join([(root / "launch.js").as_posix(), *config["runtime_arguments"]])
    bootstrap = root / "bootstrap.js"
    bootstrap.write_text("console.beginLog(" + json.dumps((root / "bootstrap.log").as_posix())
                         + ");\n", encoding="utf-8")
    args = [str(executable), "-n", "--automation-mode", "--no-startup-scripts",
            "--no-startup-check-updates", "-r=" + bootstrap.as_posix(),
            "-r=" + script_arg, "--force-exit"]
    windows_command_units = len(subprocess.list2cmdline(args).encode("utf-16-le")) // 2 + 1
    if os.name == "nt" and windows_command_units > 32767:
        raise ValueError("Native PixInsight command exceeds the Windows 32767 UTF-16 unit limit; "
                         "shorten the job path or oversized parameter strings")
    startupinfo = None
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = 0
    started = time.monotonic()
    with (root / "stdout.txt").open("wb") as stdout, (root / "stderr.txt").open("wb") as stderr:
        process = subprocess.Popen(args, stdout=stdout, stderr=stderr, startupinfo=startupinfo)
        binaries = [executable, executable.parent / "ImageCalibration-pxm.dll",
                    executable.parent / "ImageIntegration-pxm.dll",
                    executable.parent / "ImageRegistration-pxm.dll"]
        launch = {"arguments": args, "pid": process.pid, "status": "running",
                  "input_transport": config.get("input_transport", "legacy_command_line"),
                  "config_sha256": hashlib.sha256((root / "config.json").read_bytes()).hexdigest(),
                  "input_file_count": len(config.get("files", [])),
                  "input_directory_count": len(config.get("directories", [])),
                  "windows_command_utf16_units": windows_command_units,
                  "native_binaries_sha256": {
                      path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in binaries if path.is_file()},
                  "launch_script_sha256": hashlib.sha256((root / "launch.js").read_bytes()).hexdigest()}
        _write_json(root / "launch.json", launch)
        try:
            launch["returncode"] = process.wait(timeout=timeout)
            launch["status"] = "exited"
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            launch["status"] = "timed_out"
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            launch["status"] = "interrupted"
            launch["elapsed_s"] = time.monotonic() - started
            _write_json(root / "launch.json", launch)
            raise
        launch["elapsed_s"] = time.monotonic() - started
        _write_json(root / "launch.json", launch)
    if launch["status"] == "exited" and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "prepared":
            verification = verify_group_overrides(config.get("group_overrides"), manifest)
            if config.get("group_overrides"):
                _write_json(root / "group_override_verification.json", verification)
        inventory = input_frame_inventory(manifest) if manifest.get("input_groups") else None
        if inventory is not None:
            _write_json(root / "input_inventory.json", inventory)
        return {"launch": launch, "manifest_path": manifest_path.as_posix(), "manifest": manifest,
                "input_inventory": inventory}
    return {"launch": launch, "manifest_path": None, "error": "Native preparation did not produce a manifest"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--file", action="append", default=[])
    parser.add_argument("--directory", action="append", default=[])
    parser.add_argument("--parameters", type=Path)
    parser.add_argument("--group-overrides", type=Path)
    parser.add_argument("--source-root", type=Path,
                        default=Path("C:/Program Files/PixInsight/src/scripts/BatchPreprocessing"))
    parser.add_argument("--pixinsight", type=Path,
                        default=Path("C:/Program Files/PixInsight/bin/PixInsight.exe"))
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--existing-config", action="store_true")
    args = parser.parse_args()
    if not args.existing_config:
        parameters = json.loads(args.parameters.read_text(encoding="utf-8")) if args.parameters else {}
        group_overrides = json.loads(args.group_overrides.read_text(encoding="utf-8")) if args.group_overrides else []
        prepare_config(args.root, files=args.file, directories=args.directory,
                       parameters=parameters, source_root=args.source_root, group_overrides=group_overrides)
    if args.prepare_only:
        print(json.dumps({"config": (args.root / "config.json").as_posix()}))
        return 0
    result = launch_prepare(args.root, args.pixinsight, args.timeout)
    print(json.dumps({key: value for key, value in result.items()
                      if key not in {"manifest", "input_inventory"}}))
    return 0 if result.get("manifest", {}).get("status") == "prepared" else 1


if __name__ == "__main__":
    raise SystemExit(main())
