"""Assemble a hashed offline Windows CPython 3.12 agent distribution."""
from __future__ import annotations

import argparse
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
import zipfile


INDEPENDENT_PROFILE = "wbpp-3.1.2-independent-cuda-raw-v1"
INDEPENDENT_MODULES = (
    "wbpp_independent", "wbpp_independent_contract", "engine/wbpp_masters",
    "engine/wbpp_cosmetic", "engine/wbpp_star_detector", "engine/wbpp_psf",
    "engine/wbpp_measurement_gpu", "engine/wbpp_frame_selection",
    "engine/wbpp_registration_gpu", "engine/wbpp_warp_gpu",
    "engine/wbpp_ln_estimator", "engine/wbpp_final_integration",
    "wbpp_independent_integration", "wbpp_independent_fast", "wbpp_independent_drizzle",
    "engine/wbpp_calibration_extensions", "engine/wbpp_dark_optimization",
    "engine/wbpp_cosmetic_template", "engine/wbpp_linear_pattern",
    "engine/wbpp_large_scale_rejection", "engine/wbpp_drizzle_integration",
    "engine/wbpp_fast_integration", "engine/wbpp_fast_registration_gpu",
)


def wheel_inventory(artifacts: Path, version: str, *, require_wbpp_native: bool = False,
                    require_independent_cuda: bool = False) -> list[dict]:
    """Inspect wheels before creating output; ambiguous versions cannot enter a lock."""
    records = {}
    for path in sorted([*artifacts.glob("*.whl"), *artifacts.glob("wheelhouse/*.whl")]):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with zipfile.ZipFile(path) as archive:
            metadata_paths = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
            if len(metadata_paths) != 1:
                raise ValueError(f"Wheel must contain one METADATA file: {path}")
            metadata = BytesParser().parsebytes(archive.read(metadata_paths[0]))
            name, found_version = metadata.get("Name"), metadata.get("Version")
            if not name or not found_version:
                raise ValueError(f"Wheel metadata lacks name/version: {path}")
            normalized = name.lower().replace("_", "-").replace(".", "-")
            if normalized in records:
                previous = records[normalized]
                if previous["sha256"] == digest and previous["path"].name == path.name:
                    continue
                raise ValueError(f"Multiple versions or builds of {name} in artifact directory")
            records[normalized] = {"path": path, "name": name, "version": found_version,
                                   "sha256": digest, "members": archive.namelist()}
    for name in ("glass-stack", "glass-cuda-native"):
        if name not in records or records[name]["version"] != version:
            raise ValueError(f"Exactly one {name} {version} wheel is required")
    if require_wbpp_native or require_independent_cuda:
        native = records["glass-cuda-native"]["members"]
        for module in ("_glass_cuda_native.", "_glass_wbpp_native."):
            if not any(name.startswith(module) and name.endswith(".pyd") for name in native):
                raise ValueError(f"Native wheel is missing {module}pyd")
        if "glass/wbpp_native_prepare.js" not in records["glass-stack"]["members"]:
            raise ValueError("Core wheel is missing the WBPP preparation JavaScript resource")
    if require_independent_cuda:
        for module in INDEPENDENT_MODULES:
            if f"glass/{module}.py" not in records["glass-stack"]["members"]:
                raise ValueError(f"Core wheel is missing the independent CUDA module {module}")
    return list(records.values())


def independent_schema_from_wheel(wheel: Path) -> dict:
    """Read the public contract from the wheel being shipped, not the source tree."""
    program = (
        "import sys,json; sys.path.insert(0,sys.argv[1]); "
        "from glass.api import wbpp_independent_job_schema; "
        "print(json.dumps(wbpp_independent_job_schema()))"
    )
    result = subprocess.run([sys.executable, "-I", "-c", program, str(wheel.resolve())],
                            capture_output=True, text=True, encoding="utf-8", check=True)
    schema = json.loads(result.stdout)
    if (schema.get("x-profile") != INDEPENDENT_PROFILE
            or schema.get("x-status") != "experimental"
            or schema.get("x-wbpp-equivalence") != "not_certified"):
        raise ValueError("Independent wheel schema must identify its experimental scope")
    return schema


def verify_independent_validation(path: Path, inventory: list[dict], version: str) -> dict:
    """Bind installed validation to both exact wheels before assigning a profile."""
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    expected = {record["path"].name: record["sha256"] for record in inventory
                if record["name"].lower().replace("_", "-") in {"glass-stack", "glass-cuda-native"}}
    if not report.get("passed") or report.get("validated_wheels") != expected:
        raise ValueError("Independent validation must pass for these exact core/native wheels")
    versions = report.get("installed_versions", {})
    if versions != {"glass-stack": version, "glass-cuda-native": version}:
        raise ValueError("Independent validation has different installed package versions")
    smoke = report.get("independent_cuda_smoke") or {}
    if not smoke.get("passed") or smoke.get("profile") != INDEPENDENT_PROFILE:
        raise ValueError("Independent validation lacks its installed CUDA/API checks")
    job = report.get("wbpp_independent_job") or {}
    if job.get("status") != "succeeded" or job.get("profile") != INDEPENDENT_PROFILE:
        raise ValueError("Independent validation requires a successful installed raw job")
    if report.get("pixinsight_execution_requested") is not False:
        raise ValueError("Independent validation must run without requesting PixInsight")
    return report


def assemble(
    artifacts: Path, out: Path, *, repo: Path | None = None, version: str | None = None,
    evidence_paths: tuple[Path, ...] = (), require_wbpp_native: bool = False,
    require_independent_cuda: bool = False, independent_validation: Path | None = None,
) -> dict:
    repo = (repo or Path(__file__).resolve().parents[1]).resolve()
    project_version = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    version = version or project_version
    if version != project_version:
        raise ValueError("Bundle version must match the working source pyproject.toml")
    inventory = wheel_inventory(artifacts, version, require_wbpp_native=require_wbpp_native,
                                require_independent_cuda=require_independent_cuda)
    core = next(record for record in inventory
                if record["name"].lower().replace("_", "-") == "glass-stack")
    # A same-version wheel can still predate a source fix. Do not pair its binary
    # distribution with a newer source snapshot and imply they are the same code.
    with zipfile.ZipFile(core["path"]) as archive:
        sources = [path for path in (repo / "src/glass").rglob("*")
                   if path.suffix in {".py", ".js"} and "__pycache__" not in path.parts]
        sources.append(repo / "src/glass_cuda.py")
        for source in sources:
            name = source.relative_to(repo / "src").as_posix()
            if name not in core["members"] or archive.read(name) != source.read_bytes():
                raise ValueError(f"Core wheel does not match current working source: {name}")
    independent_schema = None
    if require_independent_cuda:
        if independent_validation is None:
            raise ValueError("Independent release requires installed validation evidence")
        verify_independent_validation(independent_validation, inventory, version)
        independent_schema = independent_schema_from_wheel(core["path"])
        if independent_validation not in evidence_paths:
            evidence_paths = (*evidence_paths, independent_validation)
    names = [path.name for path in evidence_paths]
    if len(set(names)) != len(names):
        raise ValueError("Evidence files must have unique names")
    for path in evidence_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    out = out.resolve()
    archive_path = Path(str(out) + ".zip")
    if archive_path.exists():
        raise FileExistsError(archive_path)
    out.mkdir(parents=True, exist_ok=False)
    wheels = out / "wheelhouse"
    wheels.mkdir()
    for record in inventory:
        wheel = record["path"]
        shutil.copy2(wheel, wheels / wheel.name)
    lock = []
    for record in sorted(inventory, key=lambda record: record["name"]):
        lock.append(f"{record['name']}=={record['version']} --hash=sha256:{record['sha256']}")
    (out / "requirements.lock").write_text("\n".join(lock)+"\n", encoding="utf-8")
    (out / "install.cmd").write_text(
        '@echo off\nsetlocal\n'
        'if not exist "%~dp0runtime\\Scripts\\python.exe" (\n'
        '  py -3.12 -m venv "%~dp0runtime"\n'
        '  if errorlevel 1 exit /b 1\n)\n'
        '"%~dp0runtime\\Scripts\\python.exe" -m pip install --no-index --require-hashes '
        '--find-links "%~dp0wheelhouse" -r "%~dp0requirements.lock"\n'
        'if errorlevel 1 exit /b 1\n'
        '"%~dp0runtime\\Scripts\\python.exe" -m glass.agent_cli capabilities\n'
        'exit /b %errorlevel%\n', encoding="ascii",
    )
    (out / "glass-agent.cmd").write_text(
        '@echo off\nsetlocal\n'
        '"%~dp0runtime\\Scripts\\python.exe" -m glass.agent_cli %*\n'
        'exit /b %errorlevel%\n', encoding="ascii",
    )
    independent_start = (
        'For independent GPU WBPP jobs, query `glass-agent.cmd wbpp-independent-schema`, '
        'then run `glass-agent.cmd wbpp-independent-run --request <absolute-request.json>`. '
        'Python callers use `glass.api.run_wbpp_independent_job(request)`. '
        'This experimental profile does not require PixInsight. Read '
        '`wbpp_independent_api.md`; `wbpp-independent-request.schema.json`, '
        '`wbpp-independent-request.example.json` and `call_wbpp_independent.py` '
        'provide the machine contract and subprocess example. Unsupported controls '
        'fail explicitly. Whole-WBPP interface equivalence is not certified.\n\n'
    ) if require_independent_cuda else ""
    (out / "START_HERE.md").write_text(
        f'# GLASS Agent {version}\n\n'
        'Windows x64 + Python 3.12 + compatible NVIDIA driver. Run `install.cmd` once; '
        'dependencies install offline with verified hashes. Python itself is not bundled.\n\n'
        + independent_start +
        'The separate native-assisted endpoint is `runtime/Scripts/python.exe -m glass.agent_cli wbpp-run '
        '--request <absolute-request.json>` as a subprocess, or import `glass.api` from '
        'that environment. Query `wbpp-run-schema` first. The separate resident profile '
        'uses `run`. `glass-agent.cmd` is a convenience launcher.\n\n'
        'Read `agent_api.md` for the calling contract, `wbpp_agent_release.md` for '
        'the native-assisted CUDA profile, and the supplied evidence for validation. '
        'Only the native-assisted profile needs your separately installed, licensed PixInsight 1.9.5 '
        'build 1706 / WBPP 3.1.2; PixInsight is not bundled. The supplied WBPP CUDA '
        'binary targets Blackwell compute capability 12.0; earlier GPU architectures '
        'require a compatible rebuild and validation.\n', encoding="utf-8",
    )
    for name in ("agent_api.md", "agent_release_validation.md",
                 *(path.name for path in sorted((repo / "docs").glob("wbpp*.md")))):
        shutil.copy2(repo / "docs" / name, out / name)
    shutil.copy2(repo / "LICENSE", out / "LICENSE")
    shutil.copy2(repo / "examples" / "call_glass.py", out / "call_glass.py")
    shutil.copy2(repo / "examples" / "call_wbpp.py", out / "call_wbpp.py")
    if independent_schema is not None:
        shutil.copy2(repo / "examples" / "call_wbpp_independent.py", out / "call_wbpp_independent.py")
        shutil.copy2(repo / "examples" / "wbpp-independent-request.example.json",
                     out / "wbpp-independent-request.example.json")
        (out / "wbpp-independent-request.schema.json").write_text(
            json.dumps(independent_schema, indent=2) + "\n", encoding="utf-8")
    evidence = out / "evidence"
    evidence.mkdir()
    for path in evidence_paths:
        shutil.copy2(path, evidence / path.name)
    # Capture the actual working source, including preserved pre-existing engine edits.
    # It is intentionally independent of whether those edits are committed yet.
    with zipfile.ZipFile(out / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for directory in ("src/glass", "cpp", "cmake", "docs", "tests", "benchmarks", "packaging",
                          "examples", "tools", "pixinsight"):
            for path in sorted((repo / directory).rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts and (path.suffix in {
                    ".py", ".js", ".cu", ".cuh", ".cpp", ".hpp", ".h", ".cmake", ".in", ".md", ".ps1", ".iss", ".json"
                } or path.name == "CMakeLists.txt"):
                    archive.write(path, path.relative_to(repo).as_posix())
        for name in ("src/glass_cuda.py", "pyproject.toml", "MANIFEST.in", "CMakeLists.txt", "LICENSE", "README.md"):
            archive.write(repo / name, name)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    has_wbpp_native = any(name.startswith("_glass_wbpp_native.") and name.endswith(".pyd")
                          for record in inventory for name in record["members"])
    manifest = {
        "product": "GLASS Agent", "version": version, "api_version": "1",
        "platform": "Windows x64 / CPython 3.12", "source_base_commit": revision,
        "source_note": "source_snapshot.zip contains the working snapshot, including uncommitted engine edits",
        "native_note": "prebuilt native binaries; native_manifest.json records hashes; validate with this core before delivery",
        "wbpp_native_module_included": has_wbpp_native,
        "wbpp_profile": "wbpp-3.1.2-native-assisted-cuda" if has_wbpp_native else None,
        "independent_profile": {
            "name": INDEPENDENT_PROFILE, "status": "experimental",
            "wbpp_equivalence": "not_certified", "requires_pixinsight": False,
            "cli": "wbpp-independent-run", "schema": "wbpp-independent-request.schema.json",
            "python_api": "glass.api.run_wbpp_independent_job",
            "validation": independent_validation.name,
        } if require_independent_cuda else None,
        "pixinsight_bundled": False,
        "validation_evidence": names,
        "validation_note": "Only explicitly supplied evidence belongs to this release; presence alone is not a pass assertion",
        "sha256": {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(out.rglob("*")) if p.is_file()},
    }
    (out / "release_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                archive.write(path, f"{out.name}/{path.relative_to(out).as_posix()}")
    return {"bundle": str(out), "zip": str(archive_path),
            "zip_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", help="Must match pyproject.toml; defaults to its version")
    parser.add_argument("--evidence", type=Path, action="append", default=[],
                        help="Current-release validation evidence; repeat for each file")
    parser.add_argument("--require-wbpp-native", action="store_true")
    parser.add_argument("--require-independent-cuda", action="store_true")
    parser.add_argument("--independent-validation", type=Path,
                        help="Isolated installed raw-job report bound to these exact wheels")
    args = parser.parse_args()
    print(json.dumps(assemble(args.artifacts, args.out, version=args.version,
                              evidence_paths=tuple(args.evidence),
                              require_wbpp_native=args.require_wbpp_native,
                              require_independent_cuda=args.require_independent_cuda,
                              independent_validation=args.independent_validation), indent=2))


if __name__ == "__main__":
    main()
