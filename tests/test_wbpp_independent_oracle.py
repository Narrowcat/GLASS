"""Protect oracle sample precision and embedded-map decoding."""
import base64
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from tools.wbpp_independent_oracle import collect, prepare_raw_crop, read_pixels


@pytest.mark.parametrize("dtype,sample", [("<f4", "Float32"), ("<f8", "Float64"), ("u1", "UInt8")])
@pytest.mark.parametrize("embedded", [False, True])
def test_native_sample_storage_preserves_bits(tmp_path, dtype, sample, embedded):
    values = np.array([0, 1, 2, 7, 5, 4], dtype=dtype).reshape(2, 3)
    if sample.startswith("Float"):
        values[0, 1] = np.nextafter(values[0, 1], np.array(2, dtype=dtype))
        values[1, 1] = -0.0
    payload = values.tobytes()
    location = "embedded" if embedded else f"attachment:4096:{len(payload)}"
    data = '<Data encoding="base64">' + base64.b64encode(payload).decode() + '</Data>' if embedded else ""
    xml = f'<xisf><Image geometry="3:2:1" sampleFormat="{sample}" location="{location}">{data}</Image></xisf>'
    header = xml.encode()
    prefix = b"XISF0100" + struct.pack("<II", len(header), 0) + header
    path = tmp_path / "output.xisf"
    path.write_bytes(prefix if embedded else prefix.ljust(4096, b"\0") + payload)
    actual, text = read_pixels(path)
    assert actual.dtype == values.dtype
    assert actual.tobytes() == values.tobytes()
    assert text == xml


def test_packed_residual_preserves_float32(tmp_path: Path):
    (tmp_path / "stats").mkdir()
    path = tmp_path / "stats" / "residual.json"
    expected = np.array([0.001, -0.003, 0.007], dtype=np.float32)
    path.write_text(json.dumps(expected.tolist()))
    (tmp_path / "config.json").write_text(json.dumps({"cases": [{"name": "stats"}]}))
    (tmp_path / "native_report.json").write_text(json.dumps({"cases": [{"json_outputs": [
        {"path": str(path), "dtype": "<f4", "shape": [3]}
    ]}]}))
    collect(tmp_path)
    actual = np.load(path.with_suffix(".npy"))
    assert actual.tobytes() == expected.tobytes()


def test_raw_crop_preserves_unsigned_fits_scaling_and_orientation(tmp_path: Path):
    from astropy.io import fits

    source = tmp_path / "raw" / "Light"
    source.mkdir(parents=True)
    physical = (np.arange(8*7).reshape(7, 8) * 997).astype(np.uint16)
    header = fits.Header({"ROWORDER": "TOP-DOWN", "EXPTIME": 600.0, "FILTER": "H"})
    fits.writeto(source / "LIGHT_0001.fits", physical, header)
    root = tmp_path / "job"
    manifest = prepare_raw_crop(root, source.parent, (2, 1, 4, 3), {"Light": 1})
    output = Path(manifest["files"][0]["path"])
    with fits.open(output) as hdus:
        assert hdus[0].header["BZERO"] == 32768
        assert hdus[0].header["ROWORDER"] == "TOP-DOWN"
        assert np.array_equal(hdus[0].data, physical[1:4, 2:6])
    assert manifest["frame_count"] == 1
    assert manifest["files"][0]["fits"]["BZERO"] == 32768


def test_custom_launcher_timeout_terminates_only_its_owned_child(tmp_path, monkeypatch):
    import subprocess
    from tools import wbpp_independent_oracle as oracle

    script = tmp_path / "probe.js"
    script.write_text("#engine v8\n")
    executable = tmp_path / "PixInsight.exe"
    executable.write_bytes(b"test executable")
    events = []

    class Child:
        pid = 12345

        def wait(self, timeout):
            events.append(("wait", timeout))
            if len(events) == 1:
                raise subprocess.TimeoutExpired("owned child", timeout)
            return -15

        def terminate(self):
            events.append(("terminate", self.pid))

        def kill(self):
            raise AssertionError("Gracefully terminated child must not be killed")

    monkeypatch.setattr(oracle.subprocess, "Popen", lambda *args, **kwargs: Child())
    result = oracle.launch_script(tmp_path, script, executable, timeout=0.01)
    assert result["status"] == "timed_out"
    assert result["pid"] == 12345
    assert events == [("wait", 0.01), ("terminate", 12345), ("wait", 5)]
    assert "-n" in result["arguments"]
    assert result["script_sha256"] == oracle.sha256(script)
    with pytest.raises(FileExistsError, match="fresh launch directory"):
        oracle.launch_script(tmp_path, script, executable)
