from copy import deepcopy
import json
from pathlib import Path
import struct

from astropy.io import fits
import numpy as np
import pytest

from glass.wbpp_independent_contract import prepare_inputs, validate_request, IndependentContractError
from glass.wbpp_staged import digest, image_spec, FloatImageReader, publish_manifest

IDENTITY = dict(target="M81", field="field-1", channel="H")


def request(base, **parameters):
    return dict(api_version="1", input_root=str(base / "input"), output_dir=str(base / "output"),
        wbpp_parameters=dict(autocrop=False, platesolve=False, fitsCoordinateConvention=1, pixelInterpolation=4, **parameters))


def frames(root, kind, count, exposure=600):
    root.mkdir(parents=True, exist_ok=True)
    result = []
    for i in range(count):
        hdu = fits.PrimaryHDU(np.full((256, 320), 100, np.uint16))
        for key, value in dict(IMAGETYP=kind, EXPTIME=exposure, XBINNING=1, YBINNING=1, FILTER="H").items():
            hdu.header[key] = value
        path = root / f"light-{i}.fits"; hdu.writeto(path); result.append(path)
    return result


def producer(tmp_path, name, count, exposure=600, start=0, hash_inputs=False):
    base = tmp_path / name; req = request(base)
    req['options']={'scheduler':'global','hash_inputs':hash_inputs}
    paths = frames(Path(req["input_root"]), "light", count, exposure=exposure)
    req["processing"] = dict(mode="calibrate_only", identity=IDENTITY,
        frames=[dict(source_id=f"global-{start+i}", path=str(p)) for i, p in enumerate(paths)])
    prepared = prepare_inputs(req)
    output = Path(req["output_dir"]); (output / "calibrated").mkdir(parents=True)
    products = {}
    for i, row in enumerate(prepared["manifest"]["frames"]):
        p = output / "calibrated" / (row["id"] + ".npy")
        np.save(p, np.full((256, 320), i + .125, np.float32))
        products[row["id"]] = str(p)
    result = dict(frames=products, masters={}, calibration_audits={sid: dict(output_pedestal_dn=65) for sid in products})
    publish_manifest(prepared, result, output)
    return req, prepared, result["stage_manifest"]


@pytest.mark.parametrize("count", [1, 2])
def test_calibration_boundary_accepts_one_two_lights_and_keeps_requested_controls(tmp_path, count):
    req, prepared, manifest = producer(tmp_path, "producer", count)
    assert prepared["request"]["wbpp_parameters"]["integrate"] is True
    assert prepared["execution_plan"]["stages"]["integration"] is False
    data = json.loads(Path(manifest["path"]).read_text())
    assert [r["source_id"] for r in data["frames"]] == [f"global-{i}" for i in range(count)]
    assert all(r["image"]["dtype"] == "<f4" for r in data["frames"])


def test_multiple_producers_mixed_exposure_keep_global_order_and_calibration_context(tmp_path):
    _, _, first = producer(tmp_path, "first", 1, exposure=60)
    _, _, second = producer(tmp_path, "second", 2, exposure=600, start=1)
    req = request(tmp_path / "consumer", imageRegistration=False, localNormalization=False)
    req.pop("input_root")
    req["processing"] = dict(mode="post_calibrated", identity=IDENTITY,
                             producer_manifests=[dict(path=m["path"], sha256=m["sha256"]) for m in (first, second)])
    prepared = prepare_inputs(req)
    assert prepared["light_groups"][0]["frame_ids"] == ["global-0", "global-1", "global-2"]
    assert prepared["light_groups"][0]["mixed_exposures_s"] == [60., 600., 600.]
    assert prepared["light_groups"][0]["exposure_s"] is None
    assert prepared["actual_field_verified"] is False
    assert len(prepared["post_groups"]) == 1
    assert prepared["execution_plan"]["stages"]["calibration"] is False
    assert all(f["staged_calibration"]["output_pedestal_dn"] == 65 for f in prepared["manifest"]["frames"])
    duplicate = deepcopy(req); duplicate["processing"]["producer_manifests"].append(duplicate["processing"]["producer_manifests"][0])
    with pytest.raises(IndependentContractError, match="more than once"):
        prepare_inputs(duplicate)
    wrong_channel = deepcopy(req); wrong_channel["processing"]["identity"] = {**IDENTITY, "channel": "R"}
    with pytest.raises(IndependentContractError, match="different targets"):
        prepare_inputs(wrong_channel)
    ordered = deepcopy(req); ordered["processing"]["frames"] = ["global-2", "global-0", "global-1"]
    value = prepare_inputs(ordered)
    assert value["light_groups"][0]["frame_ids"] == ordered["processing"]["frames"]
    assert [f["exposure_s"] for f in value["manifest"]["frames"]] == [600., 60., 600.]
    ordered["processing"]["frames"].pop()
    with pytest.raises(IndependentContractError, match="cover every producer"):
        prepare_inputs(ordered)


def test_staged_manual_reference_resolves_original_path_to_calibrated_frame(tmp_path):
    raw, _, manifest = producer(tmp_path, "first", 3)
    original = Path(raw["processing"]["frames"][0]["path"])
    original.unlink()  # The archived raw path still identifies the saved calibrated frame.
    req = request(tmp_path / "consumer", referenceImage=str(original), bestFrameReferenceMethod=0,
                  localNormalization=False)
    req["processing"] = dict(mode="post_calibrated", identity=IDENTITY,
        producer_manifests=[dict(path=manifest["path"], sha256=manifest["sha256"])])
    plan = prepare_inputs(req)
    frame = plan["manifest"]["frames"][0]
    assert frame["original_source_path"] == str(original)
    paths = plan["execution_plan"]["reference_path_source_ids"]
    assert paths[str(original)] == paths[frame["path"]] == frame["id"]
    assert all(row["role"] != "registration_reference" for row in plan["external_inputs"])


def test_staged_manual_reference_rejects_an_ambiguous_original_path(tmp_path):
    source, _, manifest = producer(tmp_path, "first", 3)
    original = source["processing"]["frames"][0]["path"]
    path = Path(manifest["path"])
    document = json.loads(path.read_text())
    document["frames"][1]["source"]["path"] = original
    path.write_text(json.dumps(document))
    req = request(tmp_path / "consumer", referenceImage=original, bestFrameReferenceMethod=0, localNormalization=False)
    req["processing"] = dict(mode="post_calibrated", identity=IDENTITY,
        producer_manifests=[dict(path=str(path), sha256=digest(path))])
    with pytest.raises(IndependentContractError, match="multiple retained frames"):
        prepare_inputs(req)


def test_filter_aliases_are_explicit_and_original_headers_are_preserved(tmp_path):
    _, _, first = producer(tmp_path, "first", 1)
    _, _, second = producer(tmp_path, "second", 2, start=1)
    path = Path(second["path"]); doc = json.loads(path.read_text())
    for row in doc["frames"]:
        row["source"]["filter"] = "Ha"
    path.write_text(json.dumps(doc)); second["sha256"] = digest(path)
    req = request(tmp_path / "consumer", imageRegistration=False, localNormalization=False)
    req["processing"] = dict(mode="post_calibrated", identity=IDENTITY,
        producer_manifests=[dict(path=m["path"], sha256=m["sha256"]) for m in (first, second)])
    with pytest.raises(IndependentContractError, match="channel"):
        prepare_inputs(req)
    req["processing"]["allowed_original_filters"] = ["H", "Ha"]
    value = prepare_inputs(req)
    assert [f["filter"] for f in value["manifest"]["frames"]] == ["H", "Ha", "Ha"]
    assert value["light_groups"][0]["filter"] == "H"
    req["processing"]["allowed_original_filters"].append("OIII")
    with pytest.raises(IndependentContractError, match="known aliases"):
        prepare_inputs(req)


def test_post_integration_requires_combined_three_and_checks_artifact_hash(tmp_path):
    _, _, manifest = producer(tmp_path, "first", 2, hash_inputs=True)
    req = request(tmp_path / "consumer", imageRegistration=False, localNormalization=False)
    req['options']={'scheduler':'global','hash_inputs':True}
    req["processing"] = dict(mode="post_calibrated", identity=IDENTITY,
        producer_manifests=[dict(path=manifest["path"], sha256=manifest["sha256"])])
    with pytest.raises(IndependentContractError, match="3..4096"):
        prepare_inputs(req)
    doc = json.loads(Path(manifest["path"]).read_text())
    path = Path(manifest["path"]).parent / doc["frames"][0]["image"]["path"]
    path.write_bytes(b"changed")
    with pytest.raises(IndependentContractError, match="changed producer artifact"):
        prepare_inputs(req)


def test_explicit_float64_master_and_states_skip_raw_master_generation(tmp_path):
    req = request(tmp_path)
    frames(Path(req["input_root"]), "light", 1)
    bias = tmp_path / "MasterBias.fits"
    fits.PrimaryHDU(np.full((256, 320), .01, np.float64)).writeto(bias)
    dark = tmp_path / "dark.npy"; np.save(dark, np.full((256, 320), .02, np.float32))
    flat = tmp_path / "flat.npy"; np.save(flat, np.full((256, 320), .5, np.float32))
    req["processing"] = dict(mode="calibrate_only", identity=IDENTITY, master_inputs=dict(
        bias=dict(path=str(bias), state="integrated"),
        dark=dict(path=str(dark), state="bias_subtracted", exposure_s=600),
        flat=dict(path=str(flat), state="calibrated")))
    prepared = prepare_inputs(req)
    imports = [g for g in prepared["groups"] if g.get("external_master")]
    assert len(imports) == 3 and all(g["frame_ids"] == [] for g in imports)
    assert next(g for g in imports if g["group_type"] == "flat")["calibration"] == dict(master_bias=None, master_dark=None, master_flat=None)
    assert prepared["light_groups"][0]["external_dark_bias_subtracted"]
    spec = image_spec(bias); assert spec["dtype"] == ">f8"
    reader = FloatImageReader(bias, spec)
    data = reader.read_bytes_admitted(bias, 0, 16)
    np.testing.assert_array_equal(np.frombuffer(data, np.float32), np.full(4, .01, np.float32))
    req["processing"]["master_inputs"]["dark"]["state"] = "unknown"
    with pytest.raises(IndependentContractError):
        validate_request(req)


def test_xisf_explicit_image0_never_takes_second_image_metadata_or_values(tmp_path):
    p = tmp_path / "master.xisf"; offset = 4096
    first = np.arange(6, dtype="<f8").reshape(2, 3); second = np.full((2, 3), 999, dtype="<f8")
    xml = (f'<xisf><Image geometry="3:2:1" sampleFormat="Float64" location="attachment:{offset}:48">'
           '<FITSKeyword name="FILTER" value="H"/></Image>'
           f'<Image geometry="3:2:1" sampleFormat="Float64" location="attachment:{offset+48}:48">'
           '<FITSKeyword name="EXPTIME" value="999"/></Image></xisf>').encode()
    p.write_bytes(b'XISF0100'+struct.pack('<Q', len(xml))+xml+b'\0'*(offset-16-len(xml))+first.tobytes()+second.tobytes())
    spec = image_spec(p, 0); reader = FloatImageReader(p, spec)
    assert np.array_equal(np.frombuffer(reader.read_bytes_admitted(p, 0, 24), np.float32).reshape(2, 3), first)
    from glass.io.xisf_io import read_xisf_image_spec
    header = read_xisf_image_spec(p, image_index=0)
    assert header.fits_keywords == {"FILTER": "H"}
    with pytest.raises(ValueError):
        read_xisf_image_spec(p, image_index=1)


@pytest.mark.parametrize('canonical,original', [('R','Red'),('G','Green'),('B','Blue')])
@pytest.mark.parametrize('mixed', [False,True])
def test_rgb_full_names_are_same_channel_and_keep_original_filters(tmp_path,canonical,original,mixed):
    _,_,first=producer(tmp_path,'first',1)
    _,_,second=producer(tmp_path,'second',2,start=1)
    for index,m in enumerate((first,second)):
        path=Path(m['path']);doc=json.loads(path.read_text());doc['identity']['channel']=canonical
        for row in doc['frames']:row['source']['filter']=canonical if mixed and index==0 else original
        path.write_text(json.dumps(doc));m['sha256']=digest(path)
    req=request(tmp_path/'consumer',imageRegistration=False,localNormalization=False)
    req['processing']=dict(mode='post_calibrated',identity={**IDENTITY,'channel':canonical},
        producer_manifests=[dict(path=m['path'],sha256=m['sha256']) for m in (first,second)])
    if mixed:
        with pytest.raises(IndependentContractError,match='channel'):prepare_inputs(req)
        req['processing']['allowed_original_filters']=[canonical,original]
    prepared=prepare_inputs(req)
    assert prepared['light_groups'][0]['filter']==canonical
    assert prepared['manifest']['frames'][2]['filter']==original
    req['processing']['allowed_original_filters']=[original,'MysteryFilter']
    with pytest.raises(IndependentContractError,match='known aliases'):prepare_inputs(req)
    wrong={'R':'Green','G':'Blue','B':'Red'}[canonical]
    req['processing']['allowed_original_filters']=[original,wrong]
    with pytest.raises(IndependentContractError,match='known aliases'):prepare_inputs(req)


def masters_npy(tmp_path, **roles):
    out = {}
    for role, (value, exposure) in roles.items():
        p = tmp_path / f"{role}.npy"; np.save(p, np.full((256, 320), value, np.float32))
        out[role] = dict(path=str(p), state={"bias": "integrated", "flat": "calibrated"}.get(role, "bias_included"))
        if exposure is not None:
            out[role]["exposure_s"] = exposure
    return out


def test_role_bound_light_dark_and_flat_dark_keep_raw_flats(tmp_path):
    req = request(tmp_path); root = Path(req["input_root"])
    frames(root / "light", "light", 2)
    frames(root / "flat", "flat", 3, exposure=0.3)
    frames(root / "dark", "dark", 3, exposure=600)
    req["processing"] = dict(mode="calibrate_only", identity=IDENTITY,
        master_inputs=masters_npy(tmp_path, dark=(.02, 600), dark_flat=(.01, 0.3)))
    prepared = prepare_inputs(req)
    light = prepared["light_groups"][0]
    flat = next(g for g in prepared["groups"] if g["group_type"] == "flat")
    assert not flat.get("external_master") and len(flat["frame_ids"]) == 3 and "master_config" in flat
    assert light["calibration"]["master_dark"] == "EXPLICIT_MASTER_DARK"
    assert flat["calibration"]["master_dark"] == "EXPLICIT_MASTER_DARK_FLAT"
    assert light["calibration"]["master_flat"] == flat["id"]
    # Both dark roles are explicit, so no raw Dark group remains to be integrated.
    assert not [g for g in prepared["groups"] if g["group_type"] == "dark" and not g.get("external_master")]
    roles = {e["role"]: e for e in prepared["external_inputs"] if e['role'] in ('dark','dark_flat')}
    assert set(roles) == {"dark", "dark_flat"}


def test_light_dark_master_keeps_unmatched_raw_dark_flats_for_raw_flats(tmp_path):
    req = request(tmp_path); root = Path(req["input_root"])
    frames(root / "light", "light", 2)
    frames(root / "flat", "flat", 3, exposure=0.3)
    frames(root / "darkflat", "dark", 3, exposure=0.3)
    frames(root / "bias", "bias", 3, exposure=0)
    req["processing"] = dict(mode="calibrate_only", identity=IDENTITY, master_inputs=masters_npy(tmp_path, dark=(.02, 600)))
    prepared = prepare_inputs(req)
    light = prepared["light_groups"][0]
    flat = next(g for g in prepared["groups"] if g["group_type"] == "flat")
    raw_dark = [g for g in prepared["groups"] if g["group_type"] == "dark" and not g.get("external_master")]
    assert len(raw_dark) == 1 and raw_dark[0]["exposure_s"] == 0.3 and "master_config" in raw_dark[0]
    assert light["calibration"]["master_dark"] == "EXPLICIT_MASTER_DARK"
    assert flat["calibration"]["master_dark"] == raw_dark[0]["id"]


def test_flat_dark_master_is_never_matched_to_lights(tmp_path):
    req = request(tmp_path); root = Path(req["input_root"])
    frames(root / "light", "light", 2)
    frames(root / "flat", "flat", 3, exposure=0.3)
    frames(root / "dark", "dark", 3, exposure=600)
    req["processing"] = dict(mode="calibrate_only", identity=IDENTITY, master_inputs=masters_npy(tmp_path, dark_flat=(.01, 0.3)))
    prepared = prepare_inputs(req)
    light = prepared["light_groups"][0]
    raw_dark = next(g for g in prepared["groups"] if g["group_type"] == "dark" and not g.get("external_master"))
    assert light["calibration"]["master_dark"] == raw_dark["id"]
    assert next(g for g in prepared["groups"] if g["group_type"] == "flat")["calibration"]["master_dark"] == "EXPLICIT_MASTER_DARK_FLAT"


def test_role_bound_master_rejections(tmp_path):
    req = request(tmp_path); root = Path(req["input_root"])
    frames(root / "light", "light", 2)
    frames(root / "flat", "flat", 3, exposure=0.3)
    darkflats = frames(root / "darkflat", "dark", 3, exposure=0.3)
    no_exposure = deepcopy(req)
    no_exposure["processing"] = dict(mode="calibrate_only", identity=IDENTITY, master_inputs=masters_npy(tmp_path, dark_flat=(.01, None)))
    with pytest.raises(IndependentContractError):
        validate_request(no_exposure)
    conflict = deepcopy(req)
    conflict["processing"] = dict(mode="calibrate_only", identity=IDENTITY, master_inputs=masters_npy(tmp_path, dark=(.02, 600)))
    conflict["group_overrides"] = [dict(selector=dict(image_type=4, mode=1), expected_matches=1,
        parameters=dict(overrideDark=dict(image_type=2, source_path=str(darkflats[0]))))]
    with pytest.raises(IndependentContractError, match="overrideDark"):
        prepare_inputs(conflict)


def test_request_schema_with_master_roles_is_json(tmp_path):
    from glass.wbpp_independent_contract import request_schema
    roles = json.loads(json.dumps(request_schema()))["properties"]["processing"]["properties"]["master_inputs"]["properties"]
    assert set(roles) == {"bias", "dark", "dark_flat", "flat"}
    assert roles["dark_flat"]["properties"]["state"]["enum"] == ["bias_included", "bias_subtracted"]
    assert "exposure_s" in roles["dark_flat"]["required"]


def test_unneeded_or_missing_calibration_roles_never_error(tmp_path):
    # dark_flat with an explicit Master Flat: no raw Flat is calibrated, so dark_flat is ignored and reported.
    req = request(tmp_path / "a"); root = Path(req["input_root"])
    frames(root / "light", "light", 2)
    req["processing"] = dict(mode="calibrate_only", identity=IDENTITY,
        master_inputs=masters_npy(tmp_path, dark=(.02, 600), dark_flat=(.01, 0.3), flat=(.5, None)))
    prepared = prepare_inputs(req)
    assert not [g for g in prepared["groups"] if g.get("explicit_role") == "dark_flat"]
    assert "dark_flat" in prepared["master_bindings"]["unused"]
    assert prepared["master_bindings"]["bound"]["dark"] == [prepared["light_groups"][0]["id"]]
    # dark_flat without any Flat at all is ignored as well.
    req = request(tmp_path / "b"); root = Path(req["input_root"])
    frames(root / "light", "light", 2)
    req["processing"] = dict(mode="calibrate_only", identity=IDENTITY, master_inputs=masters_npy(tmp_path, dark_flat=(.01, 0.3)))
    assert "dark_flat" in prepare_inputs(req)["master_bindings"]["unused"]
    # No DarkFlat anywhere: raw Flats are calibrated with Bias only, as WBPP does.
    req = request(tmp_path / "c"); root = Path(req["input_root"])
    frames(root / "light", "light", 2)
    frames(root / "flat", "flat", 3, exposure=0.3)
    frames(root / "bias", "bias", 3, exposure=0)
    req["processing"] = dict(mode="calibrate_only", identity=IDENTITY, master_inputs=masters_npy(tmp_path, dark=(.02, 600)))
    prepared = prepare_inputs(req)
    flat = next(g for g in prepared["groups"] if g["group_type"] == "flat")
    bias = next(g for g in prepared["groups"] if g["group_type"] == "bias")
    assert flat["calibration"] == dict(master_bias=bias["id"], master_dark=None, master_flat=None)
    assert prepared["light_groups"][0]["calibration"]["master_dark"] == "EXPLICIT_MASTER_DARK"


def test_stop_after_frame_selection_skips_the_integration_count(tmp_path):
    _, _, manifest = producer(tmp_path, "first", 2)
    req = request(tmp_path / "consumer", imageRegistration=False, localNormalization=False)
    req["processing"] = dict(mode="post_calibrated", identity=IDENTITY,
        producer_manifests=[dict(path=manifest["path"], sha256=manifest["sha256"])])
    with pytest.raises(IndependentContractError, match="3..4096"):
        prepare_inputs(req)
    measure = deepcopy(req); measure["processing"]["stop_after"] = "frame_selection"
    prepared = prepare_inputs(measure)
    drizzle = request(tmp_path / "drizzle", imageRegistration=True, localNormalization=False)
    drizzle["processing"] = deepcopy(measure["processing"])
    drizzle["group_overrides"] = [dict(selector=dict(image_type=4, mode=2), expected_matches=1, parameters={"drizzleData.enabled": True})]
    with pytest.raises(IndependentContractError, match="3..4096|three Light frames"):
        full = deepcopy(drizzle); del full["processing"]["stop_after"]; prepare_inputs(full)
    assert prepare_inputs(drizzle)["request"]["processing"]["stop_after"] == "frame_selection"
    assert prepared["request"]["processing"]["stop_after"] == "frame_selection"
    assert prepared["request"]["wbpp_parameters"]["integrate"] is True
    for bad in ("registration", "integration"):
        other = deepcopy(measure); other["processing"]["stop_after"] = bad
        with pytest.raises(IndependentContractError, match="stop_after"):
            validate_request(other)
    raw = request(tmp_path / "raw"); paths = frames(Path(raw["input_root"]), "light", 3)
    raw["processing"] = dict(mode="calibrate_only", identity=IDENTITY, stop_after="frame_selection",
        frames=[dict(source_id=f"g-{i}", path=str(p)) for i, p in enumerate(paths)])
    with pytest.raises(IndependentContractError, match="stop_after"):
        validate_request(raw)
