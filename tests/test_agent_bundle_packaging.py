"""Distribution contents and stale-artifact guards, without building native code."""

import base64
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import zipfile

import pytest


def _module(name):
    path = Path(__file__).resolve().parents[1] / "packaging" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _core(directory, version="0.2.0a2", *, include_js=True):
    path = directory / f"glass_stack-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"glass_stack-{version}.dist-info/METADATA",
                         f"Metadata-Version: 2.1\nName: glass-stack\nVersion: {version}\n")
        archive.writestr("glass/__init__.py", "")
        archive.writestr("glass_cuda.py", "")
        if include_js:
            archive.writestr("glass/wbpp_native_prepare.js", "// project-owned native adapter\n")
    return path


def _native(directory, *, wbpp=True, version="0.2.0a2"):
    legacy = directory / "_glass_cuda_native.cp312-win_amd64.pyd"
    extra = directory / "_glass_wbpp_native.cp312-win_amd64.pyd"
    legacy.write_bytes(b"synthetic test fixture, not a loadable module")
    extra.write_bytes(b"second synthetic test fixture")
    return _module("build_native_wheel").build(
        legacy, [], directory, version, extra if wbpp else None,
    )


def test_paired_native_wheel_contains_both_modules_and_verifiable_record(tmp_path):
    wheel = _native(tmp_path)
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert "_glass_wbpp_native.cp312-win_amd64.pyd" in names
        assert "_glass_cuda_native.cp312-win_amd64.pyd" in names
        manifest = json.loads(archive.read("glass_cuda_native-0.2.0a2.dist-info/native_manifest.json"))
        assert manifest["modules"] == ["_glass_cuda_native", "_glass_wbpp_native"]
        for name, digest in manifest["sha256"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        for name, digest, size in csv.reader(io.StringIO(
            archive.read("glass_cuda_native-0.2.0a2.dist-info/RECORD").decode()
        )):
            if not digest:
                continue
            raw = archive.read(name)
            assert len(raw) == int(size)
            assert digest == "sha256=" + base64.urlsafe_b64encode(
                hashlib.sha256(raw).digest()
            ).rstrip(b"=").decode()


def test_native_wheel_rejects_wbpp_abi_mismatch(tmp_path):
    first = tmp_path / "_glass_cuda_native.cp312-win_amd64.pyd"
    second = tmp_path / "_glass_wbpp_native.cp311-win_amd64.pyd"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    with pytest.raises(ValueError, match="same CPython"):
        _module("build_native_wheel").build(first, [], tmp_path, "0.2.0a2", second)
    assert not list(tmp_path.glob("*.whl"))


def test_native_wheel_never_overwrites_existing_artifact(tmp_path):
    wheel = _native(tmp_path)
    before = wheel.read_bytes()
    with pytest.raises(FileExistsError):
        _native(tmp_path)
    assert wheel.read_bytes() == before


def test_inventory_validates_core_js_native_pair_and_versions(tmp_path):
    module = _module("assemble_agent_bundle")
    _core(tmp_path)
    _native(tmp_path)
    records = module.wheel_inventory(tmp_path, "0.2.0a2", require_wbpp_native=True)
    assert {r["name"] for r in records} == {"glass-stack", "glass-cuda-native"}
    with pytest.raises(ValueError, match="0.2.0a1"):
        module.wheel_inventory(tmp_path, "0.2.0a1")


@pytest.mark.parametrize("missing", ["javascript", "native"])
def test_inventory_refuses_incomplete_new_profile(tmp_path, missing):
    _core(tmp_path, include_js=missing != "javascript")
    _native(tmp_path, wbpp=missing != "native")
    with pytest.raises(ValueError, match="missing"):
        _module("assemble_agent_bundle").wheel_inventory(
            tmp_path, "0.2.0a2", require_wbpp_native=True,
        )


def test_inventory_refuses_stale_core_version_among_new_wheels(tmp_path):
    _core(tmp_path)
    _core(tmp_path, "0.2.0a1")
    _native(tmp_path)
    with pytest.raises(ValueError, match="Multiple versions"):
        _module("assemble_agent_bundle").wheel_inventory(tmp_path, "0.2.0a2")


def test_bundle_uses_current_evidence_and_includes_owned_javascript(tmp_path, monkeypatch):
    module = _module("assemble_agent_bundle")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    _core(artifacts)
    _native(artifacts)
    repo = tmp_path / "repo"
    repo.mkdir()
    content = {
        "pyproject.toml": '[project]\nversion="0.2.0a2"\n',
        "src/glass/wbpp_native_prepare.js": "// project-owned native adapter\n",
        "src/glass/__init__.py": "", "src/glass_cuda.py": "",
        "MANIFEST.in": "", "CMakeLists.txt": "", "LICENSE": "MIT", "README.md": "GLASS",
        "docs/agent_api.md": "API", "docs/agent_release_validation.md": "Historical a1 evidence",
        "docs/wbpp_agent_release.md": "New native-assisted profile",
        "docs/wbpp_executable_stages.md": "Stages", "docs/wbpp_shared_parameters.md": "Controls",
        "examples/call_glass.py": "# example",
        "examples/call_wbpp.py": "# native-assisted example",
        "runs/agent_delivery/validation.json": '{"old_evidence":true}',
    }
    for name, value in content.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, newline="\n")
    evidence = tmp_path / "fresh_validation.json"
    evidence.write_text('{"passed":true,"version":"0.2.0a2"}')
    monkeypatch.setattr(module.subprocess, "check_output", lambda *args, **kwargs: "abc123\n")
    output = tmp_path / "GLASS-Agent-0.2.0a2-win64-cp312"
    result = module.assemble(artifacts, output, repo=repo, evidence_paths=(evidence,),
                             require_wbpp_native=True)
    manifest = json.loads((output / "release_manifest.json").read_text())
    assert manifest["version"] == "0.2.0a2"
    assert manifest["validation_evidence"] == ["fresh_validation.json"]
    assert manifest["pixinsight_bundled"] is False
    assert manifest["wbpp_native_module_included"] is True
    assert {p.name for p in (output / "evidence").iterdir()} == {"fresh_validation.json"}
    assert "0.2.0a2" in (output / "START_HERE.md").read_text()
    assert (output / "call_wbpp.py").read_text() == "# native-assisted example"
    assert "--require-hashes" in (output / "install.cmd").read_text()
    assert "glass-stack==0.2.0a2 --hash=sha256:" in (output / "requirements.lock").read_text()
    with zipfile.ZipFile(output / "source_snapshot.zip") as archive:
        assert archive.read("src/glass/wbpp_native_prepare.js") == (
            repo / "src/glass/wbpp_native_prepare.js"
        ).read_bytes()
        assert not any(name.endswith(".pyd") or "runs/" in name for name in archive.namelist())
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
    assert Path(result["zip"]).is_file()
    # Source edits after a wheel build must force another build, even when the
    # project version has not changed yet.
    (repo / "src/glass/__init__.py").write_text("changed = True\n")
    stale_output = tmp_path / "stale_bundle"
    with pytest.raises(ValueError, match="does not match current working source"):
        module.assemble(artifacts, stale_output, repo=repo, require_wbpp_native=True)
    assert not stale_output.exists()


def test_installed_smoke_program_is_valid_python():
    module = _module("validate_agent_release")
    for name in ("WBPP_SMOKE", "INDEPENDENT_SMOKE", "INSTALLED_WHEEL_AUDIT"):
        compile(getattr(module, name), name, "exec")


def test_native_wheel_requires_the_approved_wbpp_binary(tmp_path):
    legacy = tmp_path / "_glass_cuda_native.cp312-win_amd64.pyd"
    wbpp = tmp_path / "_glass_wbpp_native.cp312-win_amd64.pyd"
    legacy.write_bytes(b"legacy")
    wbpp.write_bytes(b"new independently implemented CUDA binary")
    builder = _module("build_native_wheel").build
    with pytest.raises(ValueError, match="approved SHA-256"):
        builder(legacy, [], tmp_path, "0.2.0a3", wbpp, "0" * 64)
    assert not list(tmp_path.glob("*.whl"))
    digest = hashlib.sha256(wbpp.read_bytes()).hexdigest()
    wheel = builder(legacy, [], tmp_path, "0.2.0a3", wbpp, digest)
    with zipfile.ZipFile(wheel) as archive:
        assert hashlib.sha256(archive.read(wbpp.name)).hexdigest() == digest


def test_independent_inventory_rejects_an_assisted_only_core(tmp_path):
    _core(tmp_path)
    _native(tmp_path)
    with pytest.raises(ValueError, match="missing the independent CUDA module"):
        _module("assemble_agent_bundle").wheel_inventory(
            tmp_path, "0.2.0a2", require_independent_cuda=True)


def _independent_validation(module, tmp_path):
    records = [
        {"name": "glass-stack", "path": tmp_path / "core.whl", "sha256": "a" * 64},
        {"name": "glass-cuda-native", "path": tmp_path / "native.whl", "sha256": "b" * 64},
    ]
    report = {
        "passed": True,
        "validated_wheels": {record["path"].name: record["sha256"] for record in records},
        "installed_versions": {"glass-stack": "0.2.0a3", "glass-cuda-native": "0.2.0a3"},
        "independent_cuda_smoke": {"passed": True, "profile": module.INDEPENDENT_PROFILE},
        "wbpp_independent_job": {"status": "succeeded", "profile": module.INDEPENDENT_PROFILE},
        "pixinsight_execution_requested": False,
    }
    path = tmp_path / "installed_validation.json"
    path.write_text(json.dumps(report))
    return records, report, path


def test_independent_validation_binds_both_exact_wheels(tmp_path):
    module = _module("assemble_agent_bundle")
    records, report, path = _independent_validation(module, tmp_path)
    assert module.verify_independent_validation(path, records, "0.2.0a3") == report
    records[1]["sha256"] = "c" * 64
    with pytest.raises(ValueError, match="exact core/native wheels"):
        module.verify_independent_validation(path, records, "0.2.0a3")


@pytest.mark.parametrize("field,value,message", [
    ("passed", False, "must pass"),
    ("wbpp_independent_job", None, "successful installed raw job"),
    ("independent_cuda_smoke", {}, "CUDA/API checks"),
    ("pixinsight_execution_requested", True, "without requesting PixInsight"),
    ("installed_versions", {"glass-stack": "0.2.0a2"}, "different installed package versions"),
])
def test_independent_release_refuses_missing_or_mismatched_validation(tmp_path, field, value, message):
    module = _module("assemble_agent_bundle")
    records, report, path = _independent_validation(module, tmp_path)
    report[field] = value
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=message):
        module.verify_independent_validation(path, records, "0.2.0a3")


def test_schema_is_loaded_from_the_packaged_wheel(tmp_path):
    module = _module("assemble_agent_bundle")
    wheel = _core(tmp_path, version="0.2.0a3")
    schema = {"x-profile": module.INDEPENDENT_PROFILE, "x-status": "experimental",
              "x-wbpp-equivalence": "not_certified", "wheel_only_marker": "current-wheel"}
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("glass/api.py", "def wbpp_independent_job_schema():\n    return " + repr(schema))
    assert module.independent_schema_from_wheel(wheel) == schema


def test_independent_bundle_contains_callable_contract_and_bound_evidence(tmp_path, monkeypatch):
    module = _module("assemble_agent_bundle")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    wheel = _core(artifacts, version="0.2.0a3")
    _native(artifacts, version="0.2.0a3")
    schema = {"x-profile": module.INDEPENDENT_PROFILE, "x-status": "experimental",
              "x-wbpp-equivalence": "not_certified"}
    api = "def wbpp_independent_job_schema():\n    return " + repr(schema)
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("glass/api.py", api)
        for name in module.INDEPENDENT_MODULES:
            archive.writestr(f"glass/{name}.py", "")
    repo = tmp_path / "repo"
    contents = {
        "pyproject.toml": '[project]\nversion="0.2.0a3"\n',
        "src/glass/wbpp_native_prepare.js": "// project-owned native adapter\n",
        "src/glass/__init__.py": "", "src/glass_cuda.py": "", "src/glass/api.py": api,
        "MANIFEST.in": "", "CMakeLists.txt": "", "LICENSE": "MIT", "README.md": "GLASS",
        "docs/agent_api.md": "API", "docs/agent_release_validation.md": "Historical a1",
        "docs/wbpp_independent_api.md": "Experimental local CLI and Python API",
        "examples/call_glass.py": "# old example", "examples/call_wbpp.py": "# assisted",
        "examples/call_wbpp_independent.py": "# independent caller",
        "examples/wbpp-independent-request.example.json": '{"api_version":"1"}',
        **{f"src/glass/{name}.py": "" for name in module.INDEPENDENT_MODULES},
    }
    for name, value in contents.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, encoding="utf-8", newline="\n")
    _, report, validation = _independent_validation(module, tmp_path)
    inventory = module.wheel_inventory(artifacts, "0.2.0a3", require_independent_cuda=True)
    report["validated_wheels"] = {record["path"].name: record["sha256"] for record in inventory}
    validation.write_text(json.dumps(report))
    monkeypatch.setattr(module.subprocess, "check_output", lambda *a, **kw: "abc123\n")
    out = tmp_path / "bundle"
    with pytest.raises(ValueError, match="requires installed validation evidence"):
        module.assemble(artifacts, out, repo=repo, require_independent_cuda=True)
    assert not out.exists()
    result = module.assemble(artifacts, out, repo=repo, require_independent_cuda=True,
                             independent_validation=validation)
    manifest = json.loads((out / "release_manifest.json").read_text())
    profile = manifest["independent_profile"]
    assert profile["name"] == module.INDEPENDENT_PROFILE
    assert profile["requires_pixinsight"] is False
    assert profile["wbpp_equivalence"] == "not_certified"
    assert manifest["validation_evidence"] == [validation.name]
    assert json.loads((out / profile["schema"]).read_text()) == schema
    assert (out / "call_wbpp_independent.py").read_text() == "# independent caller"
    assert "does not require PixInsight" in (out / "START_HERE.md").read_text()
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    assert Path(result["zip"]).is_file()
