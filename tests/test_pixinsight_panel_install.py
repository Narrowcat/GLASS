import json
from pathlib import Path
import sys

from pixinsight.glass_agent_bridge import _reference_cache
from pixinsight.install_wbpp_panel import install


def _app(tmp_path):
    app = tmp_path / "PixInsight"
    source = app / "src" / "scripts" / "BatchPreprocessing" / "BPP-Main.js"
    source.parent.mkdir(parents=True)
    source.write_text("// Host fixture", encoding="utf-8")
    return app


def _config(entry):
    line = next(line for line in entry.read_text(encoding="utf-8").splitlines()
                if line.startswith("glassPanelMain("))
    return json.loads(line.removeprefix("glassPanelMain(").removesuffix(");"))


def test_default_panel_state_is_persistent_and_reused(tmp_path):
    app = _app(tmp_path)
    output = tmp_path / "bundle" / "GLASS.js"
    config = _config(install(app, sys.executable, output))
    state = output.parent / ".glass-state"
    assert Path(config["controlRoot"]) == state
    probe = Path(config["orientationProbe"])
    assert probe.parent == state and probe.is_file()
    reference = state / "execution-test.json"
    reference.write_text("{}", encoding="utf-8")
    before = probe.stat().st_mtime_ns
    second = install(app, sys.executable, output.with_name("Independent.js"))
    assert _config(second)["controlRoot"] == config["controlRoot"]
    assert probe.stat().st_mtime_ns == before
    assert reference.read_text(encoding="utf-8") == "{}"


def test_panel_installer_accepts_an_explicit_state_directory(tmp_path):
    custom = tmp_path / "state" / "GLASS"
    entry = install(_app(tmp_path), sys.executable, tmp_path / "bundle" / "GLASS.js", state_dir=custom)
    config = _config(entry)
    assert Path(config["controlRoot"]) == custom
    assert Path(config["orientationProbe"]).parent == custom


def test_final_checkpoints_keep_the_existing_reference_cache_key(tmp_path):
    source = tmp_path / "Light.fits"
    source.write_bytes(b"reference cache only reads the file signature")
    state = tmp_path / ".glass-state"
    request = {
        "api_version": "1",
        "output_dir": str(tmp_path / "old-output"),
        "processing": {"mode": "multi_group", "frames": [{"path": str(source)}]},
        "wbpp_parameters": {"reuseLastReferenceFrames": True},
        "options": {"interactive_decisions": True, "pixinsight_plate_solver": True},
    }
    old = _reference_cache(state, request)
    assert old is not None
    request["output_dir"] = str(tmp_path / "new-output")
    request["options"]["checkpoint_policy"] = "final"
    assert _reference_cache(state, request) == old
    request["wbpp_parameters"]["pixelInterpolation"] = 4
    assert _reference_cache(state, request) != old
