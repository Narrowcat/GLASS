import base64
import json
import struct

import pytest

from glass.engine.wbpp_measurements import (
    import_wbpp_measurements,
    integration_weights_from_xisf,
    psf_signal_weight,
    select_ln_reference,
    select_registration_reference,
)


def _cache(tmp_path, metrics=None):
    paths = {f"F{i}": tmp_path / f"frame{i}.xisf" for i in range(9)}
    values = {}
    for i, path in enumerate(paths.values()):
        native = path.as_posix()
        values[native] = dict(filePath=native, FWHM=2 + i / 10, eccentricity=0.4, noise=0.001,
                              numberOfStars=100 + i, PSFSignalWeight=1 + i, PSFSNR=2 + i,
                              SNR=3 + i, median=0.1 - i / 100, mad=0.02, Mstar=0.03,
                              failed=False)
    if metrics:
        values[next(iter(values))].update(metrics)
    path = tmp_path / "cache.json"
    path.write_text(json.dumps({"__schemaVersion": "cache_v3", "cache": {"configuration": values}}))
    return path, paths


def _xisf(path, flux=100, channels=1, alter=""):
    values = {"PCL:Signal:PSFTotalFlux": flux, "PCL:Signal:PSFTotalMeanFlux": 2,
              "PCL:Noise:MStar": 0.01, "PCL:Noise:NStar": 0.002, "PCL:Noise:Sigmas": 0.001}
    props = []
    for key, value in values.items():
        data = base64.b64encode(struct.pack(f"<{channels}d", *([value] * channels))).decode()
        props.append(f'<Property id="{key}" type="F64Vector" length="{channels}" '
                     f'location="inline:base64">{data}</Property>')
    xml = (f'<xisf><Image geometry="10:10:{channels}">{"".join(props)}</Image></xisf>').encode()
    if alter:
        xml = xml.replace(b'F64Vector', alter.encode(), 1)
    path.write_bytes(b"XISF0100" + struct.pack("<II", len(xml), 0) + xml)
    return path


def test_import_preserves_precision_units_and_identity(tmp_path):
    value = 0.26738136281921515
    path, bindings = _cache(tmp_path, {"PSFSignalWeight": value})
    result = import_wbpp_measurements(path, bindings)
    assert result["rows"][0]["source_id"] == "F0"
    assert result["rows"][0]["metrics"]["PSFSignalWeight"] == value
    assert result["units"]["FWHM"] == "pixel"
    assert result["units"]["median"] == "normalized_sample"
    assert result["native_measurement_algorithm_implemented"] is False
    assert len(result["source"]["sha256"]) == 64


@pytest.mark.parametrize("metrics", [{"FWHM": float("nan")}, {"failed": True},
                                   {"numberOfStars": 0}, {"numberOfStars": 1.5},
                                   {"PSFSignalWeight": True}, {"rejected": "false"}])
def test_import_refuses_invalid_descriptors(tmp_path, metrics):
    path, bindings = _cache(tmp_path, metrics)
    with pytest.raises(ValueError):
        import_wbpp_measurements(path, bindings)


def test_cache_ambiguity_and_exact_mapping(tmp_path):
    path, bindings = _cache(tmp_path)
    data = json.loads(path.read_text())
    data["cache"]["other_configuration"] = data["cache"]["configuration"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="one complete"):
        import_wbpp_measurements(path, bindings)
    assert len(import_wbpp_measurements(path, bindings, cache_key="configuration")["rows"]) == 9
    with pytest.raises(ValueError, match="one complete"):
        import_wbpp_measurements(path, {"F0": tmp_path / "wrong_dir" / "frame0.xisf"})
    with pytest.raises(ValueError, match="same native file"):
        import_wbpp_measurements(path, {"F0": bindings["F0"], "F1": bindings["F0"]})


def test_ln_subset_uses_only_eligible_and_stable_ranks(tmp_path):
    path, bindings = _cache(tmp_path)
    doc = import_wbpp_measurements(path, bindings)
    ids = list(bindings)[:-1]  # best measured frame failed registration
    result = select_ln_reference(doc, ids)
    assert result["reference_source_ids"] == ["F7", "F6", "F5"]
    assert select_ln_reference(doc, ids, metric="median")["best_source_id"] == "F7"
    assert select_ln_reference(doc, ids, integrate=False)["reference_source_ids"] == ["F7"]
    assert select_ln_reference(doc, ids[:2])["reference_count"] == 1
    doc["rows"][6]["metrics"]["PSFSignalWeight"] = 8
    assert select_ln_reference(doc, ids)["best_source_id"] == "F6"


def test_automatic_registration_reference_limits_binning(tmp_path):
    path, bindings = _cache(tmp_path)
    doc = import_wbpp_measurements(path, bindings)
    bins = dict.fromkeys(bindings, 2)
    bins["F0"] = bins["F1"] = 1
    assert select_registration_reference(doc, list(bindings), bins) == "F1"
    doc["rows"][1]["metrics"]["numberOfStars"] = 100
    assert select_registration_reference(doc, list(bindings), bins) == "F0"


@pytest.mark.parametrize("eligible", [[], ["missing"], ["F0", "F0"], "F0"])
def test_selection_rejects_unbound_eligibility(tmp_path, eligible):
    path, bindings = _cache(tmp_path)
    doc = import_wbpp_measurements(path, bindings)
    with pytest.raises(ValueError):
        select_ln_reference(doc, eligible)


def test_native_rejected_frame_cannot_be_reintroduced(tmp_path):
    path, bindings = _cache(tmp_path, {"rejected": True})
    doc = import_wbpp_measurements(path, bindings)
    with pytest.raises(ValueError, match="rejected"):
        select_ln_reference(doc, list(bindings))


def test_published_psf_equation_and_noise_fallback():
    expected = (5.326e-6 * 100 * 2) / (9e6 * 0.001 * 0.01)
    assert psf_signal_weight(100, 2, 0.01, 0.002, 0.001) == expected
    assert psf_signal_weight(100, 2, 0.01, 0.001) == expected
    with pytest.raises(ValueError):
        psf_signal_weight(100, 2, 0, 0.001)


def test_integration_weights_use_exact_metadata_and_input_subset(tmp_path):
    paths = {"F0": _xisf(tmp_path / "one.xisf", 100),
             "F1": _xisf(tmp_path / "two.xisf", 400)}
    _xisf(tmp_path / "stale_failed.xisf", 10000)
    result = integration_weights_from_xisf(paths)
    assert [row["normalized_weight"] for row in result["rows"]] == [[0.25], [1.0]]
    assert result["origin"] == "native_XISF_Float64_properties"
    assert result["rows"][0]["psf_signal_weight"][0] == psf_signal_weight(100, 2, .01, .002, .001)
    assert len(result["rows"][0]["xisf_header_sha256"]) == 64


def test_color_weights_keep_channels_separate(tmp_path):
    result = integration_weights_from_xisf({"F0": _xisf(tmp_path / "rgb.xisf", channels=3)})
    assert result["channels"] == 3
    assert result["rows"][0]["normalized_weight"] == [1.0, 1.0, 1.0]


def test_rounded_or_unknown_metadata_encoding_refused(tmp_path):
    with pytest.raises(ValueError, match="Unsupported native property"):
        integration_weights_from_xisf({"F0": _xisf(tmp_path / "bad.xisf", alter="F32Vector")})
    path = tmp_path / "empty.xisf"
    xml = b'<xisf><Image geometry="10:10:1"><FITSKeyword name="PSFFLX00" value="100"/></Image></xisf>'
    path.write_bytes(b"XISF0100" + struct.pack("<II", len(xml), 0) + xml)
    with pytest.raises(ValueError, match="rounding refused"):
        integration_weights_from_xisf({"F0": path})


def test_channel_mismatch_refused(tmp_path):
    with pytest.raises(ValueError, match="channel counts differ"):
        integration_weights_from_xisf({"F0": _xisf(tmp_path / "mono.xisf"),
                                       "F1": _xisf(tmp_path / "rgb.xisf", channels=3)})
