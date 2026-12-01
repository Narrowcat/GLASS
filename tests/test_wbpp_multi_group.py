from pathlib import Path
import struct
import zlib

from astropy.io import fits
import numpy as np
import pytest

from glass.api import inventory_wbpp_independent_frames, preflight_wbpp_independent_job
from glass.engine.wbpp_autocrop import crop_rectangle, intersection
from glass.engine.wbpp_job_runtime import RAW_F32, RAW_U16, SA_F32
from glass.engine.wbpp_raw_reader import RawFitsReader
from glass.engine.wbpp_xisf_reader import XisfFrameReader
from glass.cpu.debayer import BAYER_PATTERNS, superpixel_plane, vng_planes
from glass.wbpp_independent_color import compose_rgb
from glass.wbpp_independent_contract import IndependentContractError
from tests.test_wbpp_independent_contract import frames, request


def _request(tmp_path, **settings):
    req = request(tmp_path, localNormalization=False, **settings)
    req["processing"] = {"mode": "multi_group"}
    return req, Path(req["input_root"])


def test_whole_input_merges_pre_light_groups_and_binds_each_master_once(tmp_path):
    req, raw = _request(tmp_path, lightExposureTolerance=1, lightExposureTolerancePost=100)
    frames(raw, "bias", 3, exposure=0)
    frames(raw, "flat", 3, exposure=2, filter_name="L", label="flat_L")
    frames(raw, "flat", 3, exposure=3, filter_name="R", label="flat_R")
    frames(raw, "light", 3, exposure=60, filter_name="L", label="light_L60")
    frames(raw, "light", 3, exposure=120, filter_name="L", label="light_L120")
    frames(raw, "light", 3, exposure=60, filter_name="R", label="light_R60")

    plan = preflight_wbpp_independent_job(req)
    assert not Path(req["output_dir"]).exists()
    assert len(plan["light_groups"]) == 3
    post = {group["filter"]: group for group in plan["post_groups"]}
    assert set(post) == {"L", "R"}
    assert len(post["L"]["frame_ids"]) == 6 and len(post["L"]["source_pre_group_ids"]) == 2
    assert len(post["R"]["frame_ids"]) == 3 and len(post["R"]["source_pre_group_ids"]) == 1
    masters = {group["id"]: group for group in plan["groups"] if group["group_type"] != "light"}
    assert len(masters) == 3
    assert len({group["calibration"]["master_bias"] for group in plan["light_groups"]}) == 1
    for group in plan["light_groups"]:
        assert masters[group["calibration"]["master_flat"]]["filter"] == group["filter"]


def test_split_post_reference_binding_requires_unambiguous_post_id(tmp_path):
    req, raw = _request(tmp_path, lightExposureTolerance=100, lightExposureTolerancePost=1,
                        reuseLastReferenceFrames=True)
    frames(raw, "light", 3, exposure=60, label="light_60")
    frames(raw, "light", 3, exposure=120, label="light_120")
    plan = preflight_wbpp_independent_job(req)
    (pre,) = plan["light_groups"]
    assert len(plan["post_groups"]) == 2
    req["decisions"] = {"registration_reference": {"by_group": {
        pre["id"]: {"source_id": pre["frame_ids"][0]}}}}
    with pytest.raises(IndependentContractError, match="requires a POST ID"):
        preflight_wbpp_independent_job(req)


def test_keywords_use_separate_phases_and_prefer_specific_matching_calibration(tmp_path):
    req, raw = _request(tmp_path, groupingKeywordsEnabled=True, keywords="NIGHT pre;FIELD post",
                        bestFrameReferenceMethod=2, bestFrameReferenceKeyword="FIELD")
    frames(raw / "masters", "bias", 3, exposure=0)
    frames(raw / "NIGHT_A" / "masters", "bias", 3, exposure=0)
    frames(raw / "NIGHT_A" / "FIELD_1", "light", 3)
    frames(raw / "NIGHT_B" / "FIELD_1", "light", 3)
    frames(raw / "NIGHT_B" / "FIELD_2", "light", 3)

    plan = preflight_wbpp_independent_job(req)
    pre = {group["keywords"]["NIGHT"]: group for group in plan["light_groups"]}
    post = {group["keywords"]["FIELD"]: group for group in plan["post_groups"]}
    bias = {group["id"]: group for group in plan["groups"] if group["group_type"] == "bias"}
    assert set(pre) == {"A", "B"} and set(post) == {"1", "2"}
    assert len(post["1"]["source_pre_group_ids"]) == 2
    assert bias[pre["A"]["calibration"]["master_bias"]]["keywords"] == {"NIGHT": "A"}
    assert bias[pre["B"]["calibration"]["master_bias"]]["keywords"] == {}

    req["wbpp_parameters"]["keywords"] = "NIGHT pre;night post"
    with pytest.raises(IndependentContractError, match="repeated grouping keyword"):
        preflight_wbpp_independent_job(req)
    assert not Path(req["output_dir"]).exists()


def test_only_registration_allows_post_group_to_mix_input_geometries(tmp_path):
    req, raw = _request(tmp_path)
    frames(raw, "light", 3, label="full", shape=(320, 384))
    frames(raw, "light", 3, label="trim", shape=(288, 384))
    plan = preflight_wbpp_independent_job(req)
    assert len(plan["light_groups"]) == 2
    assert len(plan["post_groups"]) == 1
    req["wbpp_parameters"]["imageRegistration"] = False
    plan = preflight_wbpp_independent_job(req)
    assert len(plan["post_groups"]) == 2


def test_inventory_is_read_only_before_master_has_enough_members(tmp_path):
    req, raw = _request(tmp_path)
    bias, = frames(raw, "bias", 1, exposure=0)
    lights = frames(raw, "light", 3)
    selection = [{"source_id": f"F{index}", "path": str(path)} for index, path in enumerate([bias, *lights])]
    editable = inventory_wbpp_independent_frames({"api_version": "1", "frames": selection})
    assert len(editable["groups"]) == 2 and len(editable["post_groups"]) == 1
    req["processing"]["frames"] = selection
    with pytest.raises(IndependentContractError, match="3..4096 raw frames"):
        preflight_wbpp_independent_job(req)
    assert not Path(req["output_dir"]).exists()


def test_multi_group_output_can_be_a_sibling_of_explicit_inputs(tmp_path):
    req, raw = _request(tmp_path)
    requests = frames(raw, "light", 3)
    req.pop("input_root")
    req["output_dir"] = str(raw / "results")
    req["processing"]["frames"] = [{"source_id": f"L{i}", "path": str(path)} for i, path in enumerate(requests)]
    assert len(preflight_wbpp_independent_job(req)["post_groups"]) == 1
    req["output_dir"] = str(raw)
    with pytest.raises(IndependentContractError, match="empty directory"):
        preflight_wbpp_independent_job(req)


@pytest.mark.parametrize("profile", (RAW_F32, RAW_U16, SA_F32))
@pytest.mark.parametrize("forced", (False, True))
def test_bottom_up_fits_preserves_arbitrary_decoded_byte_ranges(tmp_path, profile, forced):
    plane = np.arange(143, dtype=np.uint16).reshape(11, 13) * 433
    canonical = tmp_path / "top.fits"
    reversed_path = tmp_path / "bottom.fits"
    fits.writeto(canonical, plane)
    reversed_hdu = fits.PrimaryHDU(plane[::-1].copy())
    if not forced:
        reversed_hdu.header["ROWORDER"] = "BOTTOM-UP"
    reversed_hdu.writeto(reversed_path)
    expected = RawFitsReader(profile)
    reversed_input = RawFitsReader(profile, reverse_rows=forced, use_roworder=True)
    try:
        for offset, nbytes in ((0, 23), (17, 109), (51, 1), (99, 124)):
            assert reversed_input.read_bytes(reversed_path, offset, nbytes).tobytes() == (
                expected.read_bytes(canonical, offset, nbytes).tobytes())
    finally:
        expected.close()
        reversed_input.close()


def test_autocrop_uses_native_edge_threshold_and_intersection():
    first = np.ones((10, 14), dtype=np.float32)
    first[1:9, 2:11] = 0.25
    second = np.ones((10, 14), dtype=np.float32)
    second[2:10, 1:9] = 0
    assert crop_rectangle(first) == [2, 1, 10, 8]
    assert crop_rectangle(second) == [1, 2, 8, 9]
    assert intersection([crop_rectangle(first), crop_rectangle(second)]) == [2, 2, 8, 8]
    assert crop_rectangle(np.ones((10, 14), dtype=np.float32)) is None
    assert intersection([[0, 0, 2, 2], [3, 3, 4, 4]]) is None


def _write_xisf(path, plane, role):
    height, width = plane.shape
    offset = 4096
    shuffled = np.ascontiguousarray(plane.view(np.uint8).reshape(-1, 4).T).tobytes()
    split = len(shuffled) // 2
    slabs = [shuffled[:split], shuffled[split:]]
    compressed = [zlib.compress(slab) for slab in slabs]
    subblocks = ":".join(f"{len(encoded)},{len(slab)}" for encoded, slab in zip(compressed, slabs, strict=True))
    header = f"""<xisf version="1.0">
  <Image geometry="{width}:{height}:1" sampleFormat="Float32" location="attachment:{offset}:{sum(map(len, compressed))}"
    compression="zlib+sh:{plane.nbytes}:4" subblocks="{subblocks}">
    <FITSKeyword name="IMAGETYP" value="'{role}'"/>
    <FITSKeyword name="FILTER" value="'L'"/>
    <FITSKeyword name="EXPTIME" value="60"/>
    <FITSKeyword name="XBINNING" value="1"/>
    <FITSKeyword name="YBINNING" value="1"/>
  </Image>
</xisf>""".encode()
    path.write_bytes(b"XISF0100" + struct.pack("<II", len(header), 0) + header +
                     bytes(offset - 16 - len(header)) + b"".join(compressed))


def test_compressed_xisf_frame_decodes_shuffled_subblocks_and_releases_cache(tmp_path):
    values = np.ascontiguousarray(np.arange(1135, dtype=np.float32).reshape(227, 5) / 1135)
    path = tmp_path / "Light.xisf"
    _write_xisf(path, values, "Light")
    reader = XisfFrameReader(tmp_path)
    before = path.read_bytes()
    try:
        for start, count in ((0, 157), (299, 67), (301, 934)):
            assert reader.read_bytes(path, start, count).tobytes() == values.tobytes()[start:start + count]
        assert len(reader.files) == 1
    finally:
        reader.close()
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".glass-xisf-*"))


def test_existing_xisf_bias_replaces_an_underfilled_raw_group_for_float_fits(tmp_path):
    req, raw = _request(tmp_path)
    raw.mkdir()
    shape = (256, 320)
    path = raw / "MasterBias.xisf"
    _write_xisf(path, np.full(shape, 0.01, dtype=np.float32), "Master Bias")
    frames(raw, "bias", 1, exposure=0)
    for index in range(3):
        header = fits.Header({"IMAGETYP": "Light", "EXPTIME": 60, "FILTER": "L",
                              "XBINNING": 1, "YBINNING": 1})
        fits.writeto(raw / f"Light{index}.fits", np.full(shape, 0.2, dtype=np.float32), header)
    plan = preflight_wbpp_independent_job(req)
    (bias,) = [group for group in plan["groups"] if group["group_type"] == "bias"]
    light = plan["light_groups"][0]
    assert bias["has_master"] and bias["external_master"]["path"] == str(path)
    assert bias["external_master"]["spec"]["encoding"] == "xisf"
    assert light["calibration"]["master_bias"] == bias["id"]
    assert {f["header_summary"]["glass_pixel_format"] for f in plan["manifest"]["frames"]
            if f["frame_type"] == "light"} == {"fits_float32"}


def test_embedded_xisf_master_uses_native_image_type_and_fits_filter(tmp_path):
    import base64

    from glass.metadata.xisf_reader import read_xisf_metadata

    plane = np.full((10, 15), 0.25, dtype=np.float32)
    payload = base64.b64encode(zlib.compress(plane.tobytes())).decode("ascii")
    xml = f'''<xisf version="1.0"><Image geometry="15:10:1" sampleFormat="Float32" location="embedded">
        <Data compression="zlib:{plane.nbytes}" encoding="base64">{payload}</Data>
        <Property id="PCL:Image:Type" type="Int32" value="7"/>
        <FITSKeyword name="FILTER" value="'L       '"/>
    </Image></xisf>'''.encode("utf-8")
    path = tmp_path / "Flat.xisf"
    path.write_bytes(b"XISF0100" + struct.pack("<II", len(xml), 0) + xml)
    metadata = read_xisf_metadata(path, "master")
    assert metadata.frame_type == "flat" and metadata.filter == "L"
    assert metadata.header_summary["XISF_IMAGE_TYPE"] == "Master Flat"
    reader = XisfFrameReader(tmp_path)
    try:
        assert reader.read_bytes(path, 0, plane.nbytes).tobytes() == plane.tobytes()
    finally:
        reader.close()
    assert not list(tmp_path.glob(".glass-xisf-*"))


def test_rgb_fits_byte_range_crosses_channels_with_row_reversal(tmp_path):
    from glass.engine.wbpp_job_runtime import RAW_F32

    cube = np.arange(3 * 6 * 11, dtype=np.float32).reshape(3, 6, 11) / 256
    path = tmp_path / "Light.fits"
    fits.writeto(path, cube[:, ::-1], fits.Header({"COLORSPC": "RGB", "ROWORDER": "BOTTOM-UP"}))
    reader = RawFitsReader(RAW_F32, use_roworder=True)
    try:
        start, length = 6 * 11 * 4 - 13, 390
        assert reader.read_bytes(path, start, length).tobytes() == cube.tobytes()[start:start + length]
    finally:
        reader.close()


@pytest.mark.parametrize("storage", ("Planar", "Normal"))
def test_rgb_zstd_xisf_byte_range_keeps_the_declared_channel_order(tmp_path, storage):
    import zstandard

    cube = np.arange(3 * 5 * 8, dtype=np.float32).reshape(3, 5, 8) / 128
    native = cube if storage == "Planar" else np.ascontiguousarray(np.moveaxis(cube, 0, -1))
    payload = zstandard.ZstdCompressor().compress(native.tobytes())
    start = 4096
    xml = (f'<xisf version="1.0"><Image geometry="8:5:3" colorSpace="RGB" pixelStorage="{storage}" '
           f'sampleFormat="Float32" location="attachment:{start}:{len(payload)}" '
           f'compression="zstd:{native.nbytes}"/></xisf>').encode()
    prefix = b"XISF0100" + struct.pack("<II", len(xml), 0) + xml
    path = tmp_path / "Light.xisf"
    path.write_bytes(prefix + bytes(start - len(prefix)) + payload)
    reader = XisfFrameReader(tmp_path)
    try:
        for start, length in ((0, cube.nbytes), (151, 144)):
            assert reader.read_bytes(path, start, length).tobytes() == cube.tobytes()[start:start + length]
    finally:
        reader.close()


@pytest.mark.parametrize("pattern", BAYER_PATTERNS)
def test_bayer_decoders_retain_measured_channels_on_every_supported_phase(pattern):
    values = {"R": np.float32(0.125), "G": np.float32(0.25), "B": np.float32(0.5)}
    mosaic = np.empty((13, 19), dtype=np.float32)
    for index, color in enumerate(pattern):
        y, x = divmod(index, 2)
        mosaic[y::2, x::2] = values[color]
    vng = {color: np.empty_like(mosaic) for color in "RGB"}
    vng_planes(np.pad(mosaic, 2, mode="reflect"), pattern, vng)
    for color in "RGB":
        mini = np.empty((6, 9), dtype=np.float32)
        superpixel_plane(mosaic, pattern, color, mini)
        np.testing.assert_array_equal(vng[color], values[color])
        np.testing.assert_array_equal(mini, values[color])


def test_fast_integration_switches_at_150_and_honors_manual_override(tmp_path):
    req, raw = _request(tmp_path, autoIntegrationMode=True)
    selected = frames(raw, "light", count=150, shape=(18, 24))
    rows = [{"source_id": f"F{index}", "path": str(path)} for index, path in enumerate(selected)]
    req["processing"]["frames"] = rows[:-1]
    (before,) = preflight_wbpp_independent_job(req)["post_groups"]
    assert not before["parameters"]["fastIntegrationData.enabled"]
    req["processing"]["frames"] = rows
    (after,) = preflight_wbpp_independent_job(req)["post_groups"]
    assert after["automatic_fast_integration"] and after["parameters"]["fastIntegrationData.enabled"]
    req["group_overrides"] = [{"selector": {"image_type": 4, "mode": 2},
        "parameters": {"fastIntegrationData.manuallyChanged": True, "fastIntegrationData.enabled": False}}]
    (manual,) = preflight_wbpp_independent_job(req)["post_groups"]
    assert not manual.get("automatic_fast_integration") and not manual["parameters"]["fastIntegrationData.enabled"]


def test_rgb_recombination_preserves_double_precision_on_disk(tmp_path):
    plane = np.nextafter(np.ones((8, 9), dtype=np.float64), np.float64(2))
    paths = {}
    for i, channel in enumerate("RGB"):
        path = tmp_path / f"{channel}.npy"
        np.save(path, plane / (1 + i))
        paths[channel] = path
    products = compose_rgb(paths, tmp_path / "merged")
    expected = np.stack([np.load(paths[c]) for c in "RGB"])
    np.testing.assert_array_equal(np.load(products["pixels"]), expected)
    with fits.open(products["rgb_fits"]) as file:
        assert file[0].header["BITPIX"] == -64
        np.testing.assert_array_equal(file[0].data, expected)
