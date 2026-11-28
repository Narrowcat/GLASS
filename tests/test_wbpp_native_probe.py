from pathlib import Path
import importlib.util
import json
import struct

import numpy as np
import pytest

from glass.io.xisf_io import read_xisf_data


_SPEC = importlib.util.spec_from_file_location(
    "glass_native_probe_tool", Path(__file__).parents[1] / "tools" / "wbpp_native_probe.py")
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


def test_probe_xisf_stores_exact_float32_samples_without_overwriting(tmp_path):
    image = np.array([[0, -0.2, 1.5], [0.25, 0.4, 1]], dtype=np.float32)
    path = tmp_path / "source.xisf"
    probe.write_probe_xisf(path, image)
    np.testing.assert_array_equal(read_xisf_data(path), image)
    with pytest.raises(FileExistsError):
        probe.write_probe_xisf(path, image + 1)
    np.testing.assert_array_equal(read_xisf_data(path), image)


def test_probe_fixture_preserves_independent_controls_and_sources(tmp_path):
    config = probe.make_inputs(tmp_path / "fixture")
    cases = {case["name"]: case for case in config["cases"]}
    assert cases["ic_hot_on"]["parameters"]["cosmeticCorrectionHigh"] is True
    assert cases["ic_hot_off"]["parameters"]["cosmeticCorrectionHigh"] is False
    assert cases["ic_small_auto"]["parameters"]["autoPedestalLimit"] == 0.0001
    assert cases["ii_esd"]["parameters"]["esdAlpha"] == 0.05
    assert cases["ii_range"]["parameters"]["rejection"] == {"enum": "NoRejection"}
    assert len(config["input_sha256"]) == 29
    with pytest.raises(FileExistsError):
        probe.make_inputs(tmp_path / "fixture")


def test_collect_preserves_native_float64_output_precision(tmp_path):
    case = tmp_path / "native64"
    case.mkdir()
    image = np.array([[0.5, np.nextafter(0.5, 1.0)]], dtype="<f8")
    header = ('<xisf version="1.0"><Image geometry="2:1:1" '
              'sampleFormat="Float64" bounds="0:1" colorSpace="Gray" '
              'location="attachment:4096:16"/></xisf>').encode()
    (case / "integration.xisf").write_bytes(
        b"XISF0100" + struct.pack("<II", len(header), 0) + header
        + b"\0" * (4096 - 16 - len(header)) + image.tobytes())
    (tmp_path / "config.json").write_text(json.dumps({
        "cases": [{"name": "native64"}], "coordinates_yx": {"last": [0, 1]}}))
    report = probe.collect(tmp_path)
    actual = np.load(case / "integration.npy")
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, image)
    assert report["outputs"]["native64/integration.xisf"]["dtype"] == "float64"
