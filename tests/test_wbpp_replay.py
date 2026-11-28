import base64
import hashlib
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from glass.engine import wbpp_gpu, wbpp_replay
from glass.engine.wbpp_integration import generalized_esd
from glass.engine.wbpp_local_normalization import read_xnml
from glass.engine.wbpp_measurements import integration_weights_from_xisf
from glass.io.fits_io import read_fits_data, write_fits_data


@pytest.fixture
def gpu():
    if not wbpp_gpu.available_cuda():
        pytest.skip("optional WBPP CUDA module/device unavailable")


def _write_xisf(path, values, flux, *, cfa=False):
    height, width = values.shape
    root = ET.Element("xisf", version="1.0")
    image = ET.SubElement(root, "Image", geometry=f"{width}:{height}:1", colorSpace="Gray",
                          sampleFormat="Float32", location=f"attachment:4096:{values.size * 4}")
    properties = {"PCL:Signal:PSFTotalFlux": flux, "PCL:Signal:PSFTotalMeanFlux": 2,
                  "PCL:Noise:MStar": 0.01, "PCL:Noise:NStar": 0.002, "PCL:Noise:Sigmas": 0.001}
    for key, value in properties.items():
        node = ET.SubElement(image, "Property", id=key, type="F64Vector", length="1",
                             location="inline:base64")
        node.text = base64.b64encode(struct.pack("<d", value)).decode()
    ET.SubElement(image, "FITSKeyword", name="FILTER", value="'H'")
    if cfa:
        ET.SubElement(image, "FITSKeyword", name="BAYERPAT", value="'RGGB'")
    header = ET.tostring(root)
    prefix = b"XISF0100" + struct.pack("<II", len(header), 0) + header
    path.write_bytes(prefix + b"\0" * (4096 - len(prefix)) + values.astype("<f4").tobytes() + b"tail")


def _write_xnml(path, image_path, width, height, offset):
    root = ET.Element("xnml", version="1.0")
    ET.SubElement(root, "ReferenceImage").text = str(path.parent / "native_reference.xisf")
    ET.SubElement(root, "TargetImage").text = str(image_path)
    ET.SubElement(root, "ReferenceGeometry", width=str(width), height=str(height), numberOfChannels="1")
    local = ET.SubElement(root, "LocalNormalization", scale="16", version="2")
    for name, value in (("Scale", 1), ("ZeroOffset", offset)):
        grid = ET.SubElement(local, name, width="1", height="1", numberOfChannels="1",
                             sampleFormat="Float32")
        ET.SubElement(grid, "ChannelData").text = base64.b64encode(struct.pack("<f", value)).decode()
    path.write_bytes(ET.tostring(root))


def _fixture(root, frames=8, *, cfa=False, nonfinite=False, offset=0.02):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7104)
    samples = rng.normal(0.2, 0.007, (frames, 19, 24)).astype(np.float32)
    samples[:, 0, 0] = 0
    samples[0, 1, 0] = -0.5
    samples[-1, 1, 1] = 1.5
    samples[-1, 5, 5] = 0.95
    if nonfinite:
        samples[0, 0, 1] = np.nan
    bindings, images = {}, []
    for index, values in enumerate(samples):
        image = root / f"frame_{index}.xisf"
        model = root / f"frame_{index}.xnml"
        identity = f"F{index:04d}"
        _write_xisf(image, values, flux=index + 1, cfa=cfa)
        _write_xnml(model, image, 24, 19, offset)
        bindings[identity] = image
        images.append({"source_id": identity, "image_path": str(image),
                       "local_normalization_path": str(model)})
    manifest = integration_weights_from_xisf(bindings)
    manifest["input_images"] = images
    path = root / "prepared.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, manifest, samples


def _expected(samples, manifest, minimum=0):
    all_weights = np.array([row["normalized_weight"][0] for row in manifest["rows"]])
    active = all_weights >= minimum
    weights = all_weights[active]
    raw = np.clip(samples[active], 0, 1)
    models = [read_xnml(row["local_normalization_path"])
              for row, selected in zip(manifest["input_images"], active) if selected]
    normalized = np.stack([model.apply(image, dtype=np.float32, arithmetic="imageintegration")
                           for model, image in zip(models, raw, strict=True)])
    normalized[raw == 0] = 0
    eligible_all = raw > 0
    row_min = np.minimum(0, np.min(np.where(eligible_all, normalized, np.inf), axis=(0, 2)))
    rejection_samples = (normalized - row_min[None, :, None]).astype(np.float32)
    output = np.zeros(raw.shape[1:], dtype=np.float32)
    coverage = np.zeros_like(output)
    low, high = np.zeros_like(output), np.zeros_like(output)
    for y in range(output.shape[0]):
        for x in range(output.shape[1]):
            eligible = raw[:, y, x] > 0
            ids = np.flatnonzero(eligible)
            rejection = generalized_esd(rejection_samples[ids, y, x])
            accepted = ids[~rejection.rejected]
            accepted = accepted[normalized[accepted, y, x] != 0]
            coverage[y, x] = len(accepted)
            low[y, x] = (rejection.low.sum() + (~eligible).sum()) / len(raw)
            high[y, x] = rejection.high.sum() / len(raw)
            if len(accepted):
                output[y, x] = (
                    np.sum(normalized[accepted, y, x].astype(float) * weights[accepted])
                    / np.sum(weights[accepted])
                )
    return {"master": output, "coverage": coverage, "rejection_low": low, "rejection_high": high}


def test_streamed_native_prepared_gpu_matches_reference_and_hashes(tmp_path, monkeypatch, gpu):
    path, manifest, samples = _fixture(tmp_path / "input")
    monkeypatch.setattr(wbpp_replay, "_WORKING_BYTES", 40 * len(samples) * 24 * 3)
    result = wbpp_replay.execute(path, tmp_path / "output", tile_rows=12)
    assert result["status"] == "succeeded"
    assert result["actual_backend"] == "cuda"
    assert result["tile_rows_effective"] == 3
    assert result["counts"]["fallback_pixels"] == 1
    assert result["counts"]["clipped_low_samples"] == 1
    assert result["counts"]["clipped_high_samples"] == 1
    for name, expected in _expected(samples, manifest).items():
        np.testing.assert_array_equal(read_fits_data(result["outputs"][name]["path"]), expected)
    for row in result["inputs"]:
        assert row["image_sha256"] == hashlib.sha256(Path(row["image_path"]).read_bytes()).hexdigest()
        assert Path(row["header_snapshot"]).read_bytes().startswith(b"<xisf")
        assert row["xnml_sha256"] == hashlib.sha256(Path(row["model_snapshot"]).read_bytes()).hexdigest()
    progress = json.loads((tmp_path / "output/progress.json").read_text())
    assert progress["status"] == "succeeded" and progress["completed_rows"] == 19
    assert json.loads((tmp_path / "output/replay_result.json").read_text()) == result


def test_minimum_weight_filters_whole_frames_including_exact_threshold(tmp_path, gpu):
    path, manifest, samples = _fixture(tmp_path / "input", frames=5)
    threshold = manifest["rows"][2]["normalized_weight"][0]
    result = wbpp_replay.execute(path, tmp_path / "output", wbpp_parameters={"minWeight": threshold})
    assert result["active_frames"] == 3
    assert [row["selected"] for row in result["inputs"]] == [False, False, True, True, True]
    for name, expected in _expected(samples, manifest, minimum=threshold).items():
        np.testing.assert_array_equal(read_fits_data(result["outputs"][name]["path"]), expected)


def test_tiny_positive_weight_remains_valid_for_a_local_population(tmp_path, gpu):
    # Installed native ImageIntegration divides positive local weight sums even
    # below machine epsilon; an old source's `1 + sum != 1` guard is obsolete.
    path, manifest, samples = _fixture(tmp_path / "input", frames=3, offset=0)
    for index in range(3):
        samples[index].fill(0.2 if index == 0 else 0)
        _write_xisf(
            Path(manifest["input_images"][index]["image_path"]), samples[index],
            flux=1e-30 if index == 0 else index + 1,
        )
    rewritten = integration_weights_from_xisf({
        row["source_id"]: row["image_path"] for row in manifest["input_images"]
    })
    rewritten["input_images"] = manifest["input_images"]
    path.write_text(json.dumps(rewritten), encoding="utf-8")
    assert 0 < rewritten["rows"][0]["normalized_weight"][0] < 1e-20
    result = wbpp_replay.execute(path, tmp_path / "output", tile_rows=5)
    np.testing.assert_array_equal(read_fits_data(result["outputs"]["master"]["path"]), samples[0])
    np.testing.assert_array_equal(read_fits_data(result["outputs"]["coverage"]["path"]), 1)


def test_normalized_zero_is_only_excluded_from_weighted_mean(tmp_path, gpu):
    path, manifest, samples = _fixture(tmp_path / "input", frames=3, offset=-0.25)
    for index in range(3):
        samples[index].fill((index + 1) / 4)
        samples[index, 0, 0] = 0.25  # all normalized samples are zero here
        _write_xisf(Path(manifest["input_images"][index]["image_path"]), samples[index], index + 1)
    result = wbpp_replay.execute(path, tmp_path / "output", tile_rows=5)
    expected = _expected(samples, manifest)
    for name, values in expected.items():
        np.testing.assert_array_equal(read_fits_data(result["outputs"][name]["path"]), values)
    assert expected["master"][0, 0] == 0
    assert expected["coverage"][0, 0] == 0
    assert expected["coverage"][1, 1] == 2
    assert result["counts"]["normalized_zero_weight_samples"] > 0


def test_negative_ln_uses_whole_row_shift_only_for_rejection(tmp_path, gpu):
    path, manifest, samples = _fixture(tmp_path / "input", offset=-0.23)
    result = wbpp_replay.execute(path, tmp_path / "output", tile_rows=4)
    expected = _expected(samples, manifest)
    assert result["counts"]["negative_eligible_ln_samples"] > 0
    for name in ("coverage", "rejection_low", "rejection_high"):
        np.testing.assert_array_equal(read_fits_data(result["outputs"][name]["path"]), expected[name])
    # The master is globally rescaled separately; rejection-only shifts must
    # never replace output normalization or hide the negative output minimum.
    assert result["output_range"]["minimum"] == float(expected["master"].min())
    assert result["output_range"]["transform"]["mode"] == "rescale"


@pytest.mark.parametrize("parameters", [{"localNormalization": False}, {"minWeight": True},
                                       {"minWeight": 1.1}, {"ESD_Outliers_4": 0},
                                       {"ESD_Significance_4": float("nan")}])
def test_replay_rejects_unsupported_parameters_before_creating_output(tmp_path, parameters):
    with pytest.raises(ValueError):
        wbpp_replay.execute(tmp_path / "missing.json", tmp_path / "output", wbpp_parameters=parameters)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("change", ["duplicate_id", "wrong_order", "duplicate_path", "wrong_weight",
                                   "negative_weight", "header_hash", "too_few"])
def test_manifest_identity_and_weight_validation(tmp_path, change):
    path, manifest, _ = _fixture(tmp_path / "input", frames=4)
    if change == "duplicate_id":
        manifest["rows"][1]["source_id"] = manifest["rows"][0]["source_id"]
    elif change == "wrong_order":
        manifest["input_images"].reverse()
    elif change == "duplicate_path":
        manifest["rows"][1]["image_path"] = manifest["rows"][0]["image_path"]
    elif change == "wrong_weight":
        manifest["rows"][0]["normalized_weight"][0] *= 0.5
    elif change == "negative_weight":
        manifest["rows"][0]["normalized_weight"][0] = -1
    elif change == "header_hash":
        manifest["rows"][0]["xisf_header_sha256"] = "0" * 64
    else:
        manifest["rows"] = manifest["rows"][:2]
        manifest["input_images"] = manifest["input_images"][:2]
    path.write_text(json.dumps(manifest))
    with pytest.raises(wbpp_replay.ReplayError):
        wbpp_replay.execute(path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_xnml_target_identity_and_cfa_are_strict(tmp_path):
    path, manifest, _ = _fixture(tmp_path / "wrong_target")
    first = manifest["input_images"][0]
    _write_xnml(Path(first["local_normalization_path"]),
                Path(manifest["input_images"][1]["image_path"]), 24, 19, 0.02)
    with pytest.raises(wbpp_replay.ReplayError, match="target identity"):
        wbpp_replay.execute(path, tmp_path / "output")
    path, _, _ = _fixture(tmp_path / "cfa", cfa=True)
    with pytest.raises(wbpp_replay.ReplayError, match="CFA"):
        wbpp_replay.execute(path, tmp_path / "output")


def test_output_exists_is_preserved(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    (output / "keep.txt").write_text("existing data")
    with pytest.raises(wbpp_replay.ReplayOutputExistsError):
        wbpp_replay.execute(tmp_path / "missing.json", output)
    assert (output / "keep.txt").read_text() == "existing data"
    assert len(list(output.iterdir())) == 1


def test_nonfinite_source_reports_failure_and_keeps_partial_evidence(tmp_path, gpu):
    path, _, _ = _fixture(tmp_path / "input", nonfinite=True)
    with pytest.raises(wbpp_replay.ReplayError, match="nonfinite"):
        wbpp_replay.execute(path, tmp_path / "output")
    progress = json.loads((tmp_path / "output/progress.json").read_text())
    assert progress["status"] == "failed" and progress["completed_rows"] == 0
    assert not (tmp_path / "output/replay_result.json").exists()


def test_claimed_full_input_hash_is_checked(tmp_path, gpu):
    path, manifest, _ = _fixture(tmp_path / "input")
    manifest["rows"][0]["image_sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(wbpp_replay.ReplayError, match="full hash"):
        wbpp_replay.execute(path, tmp_path / "output")
    assert json.loads((tmp_path / "output/progress.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("values,expected,mode", [
    ([-0.25, 0, 0.5, 1.25], [0, 1 / 6, 0.5, 1], "rescale"),
    ([0.2, 0.7, 1.4, 0], [1 / 7, 0.5, 1, 0], "divide_maximum"),
    ([-0.3] * 4, [0] * 4, "constant_clamp"),
])
def test_pcl_float_image_global_range_policy(tmp_path, values, expected, mode):
    image = np.array([values], dtype=np.float32)
    path = tmp_path / "master.fits"
    write_fits_data(path, image)
    transform = wbpp_replay._rescale_output(path, float(image.min()), float(image.max()), 4, 1, 1, {})
    assert transform["mode"] == mode
    np.testing.assert_array_equal(read_fits_data(path), np.array([expected], dtype=np.float32))


def test_cuda_unavailable_has_no_cpu_execution(tmp_path, monkeypatch):
    path, _, _ = _fixture(tmp_path / "input")
    monkeypatch.setattr(wbpp_gpu, "backend_status", lambda: {"available": False, "error": "missing GPU"})
    with pytest.raises(wbpp_gpu.CUDAUnavailableError, match="missing GPU"):
        wbpp_replay.execute(path, tmp_path / "output")
    assert not (tmp_path / "output").exists()
