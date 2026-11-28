import json
import os
from pathlib import Path
import subprocess

import pytest

from glass.wbpp_native import input_frame_inventory, launch_prepare, prepare_config


def source_root(tmp_path):
    source = tmp_path / "vendor"
    source.mkdir()
    (source / "BPP-Main.js").write_text("// installed source fixture\n")
    return source


def test_fresh_job_records_native_controls_and_literal_include(tmp_path):
    root = tmp_path / "job"
    config = prepare_config(root, files=["C:/frames/a.fits"], directories=[],
                            parameters={"minWeight": 0}, source_root=source_root(tmp_path))
    assert config["effective_requested_parameters"]["integrate"] is True
    assert config["effective_requested_parameters"]["localNormalization"] is True
    assert config["internal_profile_controls"] == {"autoIntegrationMode": False,
        "final_light_integration": "deferred_after_native_pipeline_build"}
    text = (root / "launch.js").read_text()
    assert "GLASS_WBPP_MAIN" not in text
    assert '#include "' in text
    assert 'WBPPUtils.cacheFName = function()' in text
    assert config["source_sha256"]["BPP-Main.js"]
    assert "automationMode=true" in config["runtime_arguments"]


@pytest.mark.parametrize("parameters", [
    {"integrate": True}, {"localNormalization": False}, {"usePipelineScript": True},
    {"outputDirectory": "C:/other"}, {"fake_setting": True}, {"minWeight": float("nan")},
])
def test_unattended_controls_or_unknown_parameters_fail_before_output(tmp_path, parameters):
    root = tmp_path / "job"
    with pytest.raises(ValueError):
        prepare_config(root, files=["C:/frames/a.fits"], directories=[],
                       parameters=parameters, source_root=source_root(tmp_path))
    assert not root.exists()


def test_existing_output_directory_is_preserved(tmp_path):
    root = tmp_path / "job"
    root.mkdir()
    (root / "keep.txt").write_text("user data")
    with pytest.raises(FileExistsError):
        prepare_config(root, files=["C:/frames/a.fits"], directories=[],
                       parameters={}, source_root=source_root(tmp_path))
    assert (root / "keep.txt").read_text() == "user data"


def test_group_override_transport_is_separate_from_automation_globals(tmp_path):
    request = [{"selector": {"image_type": 4}, "parameters": {"lightOutputPedestal": 100}}]
    config = prepare_config(tmp_path / "job", files=["C:/raw/a.fits"], directories=[],
                            parameters={}, source_root=source_root(tmp_path), group_overrides=request)
    assert config["group_overrides"][0]["expected_matches"] == 1
    assert config["group_overrides"][0]["parameters"]["lightOutputPedestal"] == 100
    assert all("lightOutputPedestal" not in argument for argument in config["runtime_arguments"])


def test_unsupported_group_icon_fails_before_creating_job(tmp_path):
    root = tmp_path / "job"
    with pytest.raises(ValueError, match="process-icon import"):
        prepare_config(root, files=["C:/raw/a.fits"], directories=[], parameters={},
                       source_root=source_root(tmp_path), group_overrides=[{
                           "selector": {"image_type": 4}, "parameters": {"ccData.CCTemplate": "icon"}}])
    assert not root.exists()


def test_512_long_input_paths_use_bounded_json_transport(tmp_path, monkeypatch):
    root = tmp_path / "job"
    files = ["C:/frames/" + "camera_session_" * 10 + f"/LIGHT_{index:04d}.fits" for index in range(512)]
    config = prepare_config(root, files=files, directories=[], parameters={}, source_root=source_root(tmp_path))
    assert config["files"] == files
    assert config["input_transport"] == "json_file_list"
    assert not any(arg.startswith(("file=", "dir=")) for arg in config["runtime_arguments"])
    assert sum(map(len, files)) > 32767
    launched = []

    class Child:
        pid = 456

        def wait(self, timeout):
            (root / "native_prepare.json").write_text('{"status":"prepared"}')
            return 0

    def popen(args, **kwargs):
        launched.extend(args)
        return Child()

    monkeypatch.setattr("glass.wbpp_native.subprocess.Popen", popen)
    result = launch_prepare(root, Path("not-launched.exe"))
    assert all(file not in " ".join(launched) for file in files)
    assert result["launch"]["windows_command_utf16_units"] < 4096
    assert result["launch"]["input_file_count"] == 512
    assert result["launch"]["input_transport"] == "json_file_list"
    assert len(result["launch"]["config_sha256"]) == 64


@pytest.mark.skipif(os.name != "nt", reason="Windows command-line limit")
def test_oversized_remaining_parameters_fail_clearly_before_launch(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"runtime_arguments": ["value=" + "a" * 32767]}))
    (tmp_path / "launch.js").write_text("// fixture")
    monkeypatch.setattr("glass.wbpp_native.subprocess.Popen", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(ValueError, match="Windows 32767 UTF-16"):
        launch_prepare(tmp_path, Path("not-launched.exe"))


def test_existing_manifest_is_never_accepted_as_a_new_execution(tmp_path):
    (tmp_path / "native_prepare.json").write_text('{"status":"prepared"}')
    with pytest.raises(ValueError, match="already exists"):
        launch_prepare(tmp_path, Path("not-launched.exe"))


def test_input_inventory_keeps_raw_master_members_and_deduplicates_light_modes():
    frames = [{"source_path": "C:/raw/bias1.fits", "image_type": 1, "enabled": True},
              {"source_path": "C:/raw/bias2.fits", "image_type": 1, "enabled": True}]
    light = {"source_path": "C:/raw/light.fits", "image_type": 4, "enabled": True}
    manifest = {
        "input_groups": [{"id": "bias", "source_frames": frames},
                         {"id": "light-pre", "source_frames": [light]},
                         {"id": "light-post", "source_frames": [light]}],
        "groups": [{"id": "bias", "all_frames": [{"source_path": "C:/output/master.xisf"}]}],
    }
    inventory = input_frame_inventory(manifest)
    assert inventory["source_frame_count"] == 3
    assert inventory["counts_by_image_type"] == {"1": 2, "4": 1}
    assert inventory["frames"][-1]["group_ids"] == ["light-pre", "light-post"]
    assert all("master.xisf" not in row["source_path"] for row in inventory["frames"])


def test_post_execution_groups_cannot_substitute_for_raw_input_evidence():
    with pytest.raises(ValueError, match="pre-execution"):
        input_frame_inventory({"groups": [{"all_frames": []}]})


def test_timeout_terminates_only_the_owned_child(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"runtime_arguments": ["automationMode=true"]}))
    (tmp_path / "launch.js").write_text("// child fixture")
    calls = []

    class Child:
        pid = 12345

        def wait(self, timeout):
            calls.append(("wait", timeout))
            if len(calls) == 1:
                raise subprocess.TimeoutExpired("owned", timeout)
            return 1

        def terminate(self):
            calls.append(("terminate", self.pid))

        def kill(self):
            pytest.fail("gracefully terminated child must not be killed")

    def popen(args, **kwargs):
        assert "-n" in args
        assert "--automation-mode" in args
        assert "--force-exit" in args
        return Child()

    monkeypatch.setattr("glass.wbpp_native.subprocess.Popen", popen)
    result = launch_prepare(tmp_path, Path("PixInsight.exe"), timeout=0.1)
    assert result["launch"]["status"] == "timed_out"
    assert calls == [("wait", 0.1), ("terminate", 12345), ("wait", 5)]
    assert result["manifest_path"] is None


@pytest.mark.parametrize("timeout", [-1, 0, float("nan"), float("inf")])
def test_invalid_timeout_fails_without_launch(tmp_path, timeout):
    with pytest.raises(ValueError, match="timeout"):
        launch_prepare(tmp_path, Path("not-launched.exe"), timeout=timeout)
