from __future__ import annotations

import json
import os
import copy
import gc
import weakref
from pathlib import Path

import numpy as np
import pytest

from glass.engine.wbpp_cosmetic_template import (
    CosmeticTemplateError, NativeCosmeticGeometryError, config_schema, cosmetic_correct, validate_config,
    validate_geometry,
    prepare_device_context, query_device_context_memory,
)


def test_defaults_match_native_science():
    c = validate_config({})
    assert c["amount"] == 1 and c["hotAutoValue"] == c["coldAutoValue"] == 3
    assert c["hotDarkLevel"] == 1 and c["coldDarkLevel"] == 0
    assert c["defects"] == [] and not c["useMasterDark"]
    assert config_schema()["additionalProperties"] is False


@pytest.mark.parametrize("config", [
    None, [], {"template": "icon"}, {"amount": True}, {"amount": 1.01},
    {"amount": float("nan")}, {"cfa": 1}, {"hotAutoValue": 51},
    {"coldDarkLevel": -1}, {"masterDarkPath": "a\0b"}, {"defects": None},
    {"defects": [[True, False, 0, False, 0, 0]]},
    {"defects": [{"enabled": True}]}, {"defects": [{"defectAddress": -1}]},
    {"defects": [{"defectEnd": 65536}]}, {"defects": [{"defectBegin": True}]},
    {"defects": [{"defectEnabled": 1}]}, {"amount": 10**1000},
])
def test_validation_rejects_silently_ignored_or_invalid_parameters(config):
    with pytest.raises(CosmeticTemplateError):
        validate_config(config)


def test_native_float32_parameter_and_defect_defaults():
    c = validate_config({"amount": 0.3, "defects": [{"defectEnabled": True, "defectAddress": 3}]})
    assert c["amount"] == float(np.float32(0.3))
    assert c["defects"] == [{"defectEnabled": True, "defectIsRow": False,
                            "defectIsRange": False, "defectAddress": 3,
                            "defectBegin": 0, "defectEnd": 0}]


@pytest.mark.parametrize("image", [np.zeros((4, 4)), np.zeros((3, 16, 16)),
                                   np.full((16, 16), np.nan), np.full((16, 16), np.inf)])
def test_bad_image_rejected_before_cuda(image):
    with pytest.raises(CosmeticTemplateError):
        cosmetic_correct(image, {})


def test_master_required_before_cuda():
    with pytest.raises(CosmeticTemplateError, match="master_dark"):
        cosmetic_correct(np.zeros((16, 16)), {"useMasterDark": True, "hotDarkCheck": True})


def test_template_distinct_from_ic_cosmetic_map(monkeypatch):
    from glass.engine import wbpp_gpu
    from glass.engine.wbpp_gpu import CUDAUnavailableError

    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: object())
    with pytest.raises(CUDAUnavailableError, match="templates"):
        cosmetic_correct(np.zeros((16, 16)), {"useDefectList": True})


def test_undefined_native_row_source_is_not_read():
    with pytest.raises(NativeCosmeticGeometryError, match="outside") as raised:
        cosmetic_correct(np.zeros((16, 20)), {"useDefectList": True, "defects": [
            {"defectEnabled": True, "defectIsRow": True, "defectAddress": 15}]})
    assert raised.value.code == "native_cosmetic_undefined_geometry"


@pytest.mark.parametrize("shape,row,cfa", [((16, 20), 0, False), ((16, 20), 13, False),
                                         ((16, 20), 11, True), ((20, 16), 19, True)])
def test_defined_rectangular_geometry_without_gpu(shape, row, cfa):
    assert validate_geometry(shape, {"cfa": cfa, "useDefectList": True, "defects": [
        {"defectEnabled": True, "defectIsRow": True, "defectAddress": row}]})["cfa"] == cfa


def test_native_empty_stencil_has_defined_zero_result_geometry():
    # The transposed native width excludes every possible source x here, so an
    # otherwise unsafe last row does not read any address at all.
    validate_geometry((16, 20), {"useDefectList": True, "defects": [
        {"defectEnabled": True, "defectIsRow": True, "defectAddress": 15,
         "defectIsRange": True, "defectBegin": 18, "defectEnd": 19}]})


@pytest.mark.parametrize("shape", [[], [13], [13, 13, 13], [12, 13], [True, 13], [13.0, 13]])
def test_bad_shape_metadata_rejected_without_gpu(shape):
    with pytest.raises(CosmeticTemplateError, match="shape"):
        validate_geometry(shape, {})


def test_disabled_controls_identity_cuda():
    image = np.random.default_rng(12).random((32, 48), dtype=np.float32)
    result = cosmetic_correct(image, {})
    np.testing.assert_array_equal(result.pixels.view(np.uint32), image.view(np.uint32))
    assert result.audit["backend"] == "cuda"
    assert result.audit["native_runtime_required"] is False


def test_dark_order_and_diagonal_mean_cuda():
    image = np.full((16, 16), 0.25, np.float32)
    image[4, 4] = 0.9
    image[4, 5] = 0.1  # excluded entire central row
    image[3, 4] = 0.1  # excluded entire central column
    dark = np.full_like(image, 0.2)
    dark[4, 4] = 0.9
    result = cosmetic_correct(image, {"useMasterDark": True, "hotDarkCheck": True,
                                      "hotDarkLevel": 0.8}, dark)
    assert result.pixels[4, 4] == 0.25
    assert result.audit["dark_hot_count"] == 1


@pytest.mark.parametrize("name", ["dark_hot", "dark_cold", "dark_both_amount", "dark_both_cfa",
    "auto_hot", "auto_cold", "auto_both_amount", "auto_both_cfa", "auto_zero_sigma", "auto_constant",
    "list", "list_cfa_amount", "combined", "zero_amount"])
def test_native_template_fixture(name):
    root_env = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    if not root_env:
        pytest.skip("set GLASS_WBPP_PARITY_ROOT for independently generated native fixtures")
    from glass.io.xisf_io import read_xisf_data

    root = Path(root_env) / "expansion_v2/calibration/cc_template"
    cases = json.loads((root / "cases.json").read_text())
    case = next(c for c in cases if c["name"] == name)
    output = root / "native_v1" / name / (Path(case["input"]).stem + "_cc.xisf")
    expected = read_xisf_data(output)
    actual = cosmetic_correct(np.load(case["input"]), case["config"], np.load(case["dark"]))
    np.testing.assert_array_equal(actual.pixels.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("name", ["wide_top", "wide_center", "wide_center_cfa", "tall_top",
    "tall_center", "tall_center_cfa", "tall_bottom_a", "tall_bottom_b"])
def test_native_non_square_row_fixture(name):
    root_env = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    if not root_env:
        pytest.skip("set GLASS_WBPP_PARITY_ROOT for independently generated native fixtures")
    root = Path(root_env) / "expansion_v2/calibration/cc_template"
    cases = json.loads((root / "rect_cases.json").read_text())
    case = next(c for c in cases if c["name"] == name)
    output = root / "native_rect_v1" / name / (Path(case["input"]).stem + "_cc.npy")
    expected = np.load(output)
    actual = cosmetic_correct(np.load(case["input"]), case["config"])
    np.testing.assert_array_equal(actual.pixels.view(np.uint32), expected.view(np.uint32))


def test_direct_native_binding_guards_out_of_allocation_cuda():
    from glass.engine.wbpp_gpu import _backend

    config = validate_config({"useDefectList": True, "defects": [
        {"defectEnabled": True, "defectIsRow": True, "defectAddress": 15}]})
    with pytest.raises(ValueError, match="native_cosmetic_undefined_geometry"):
        _backend().cosmetic_template(np.zeros((16, 20), np.float32), config)


@pytest.mark.parametrize("axis", [None, True, 3, -4, 0.0])
def test_rgb_requires_explicit_unambiguous_channel_axis(axis):
    with pytest.raises(CosmeticTemplateError, match="channel_axis"):
        cosmetic_correct(np.zeros((3, 16, 16), np.float32), {}, channel_axis=axis)


def test_two_dimensional_image_rejects_channel_axis():
    with pytest.raises(CosmeticTemplateError, match="channel_axis"):
        cosmetic_correct(np.zeros((16, 16), np.float32), {}, channel_axis=0)


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_rgb_axis_restored_identity_cuda(axis):
    chw = np.random.default_rng(195).random((3, 16, 20), dtype=np.float32)
    image = np.moveaxis(chw, 0, axis)
    result = cosmetic_correct(image, {}, channel_axis=axis)
    np.testing.assert_array_equal(result.pixels.view(np.uint32), image.view(np.uint32))
    assert result.audit["channel_axis"] == axis % 3
    assert result.audit["channels"] == 3


@pytest.mark.parametrize("name", ["rgb_auto", "rgb_dark", "mono_dark_broadcast", "rgb_list",
    "rgb_combined", "cfa_rgb_dark", "cfa_mono_dark", "cfa_rgb_combined", "cfa_mono_target_rgb_dark"])
def test_native_rgb_template_fixture(name):
    root_env = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    if not root_env:
        pytest.skip("set GLASS_WBPP_PARITY_ROOT for independently generated native RGB fixtures")
    root = Path(root_env) / "expansion_v2/calibration/cc_template"
    cases = json.loads((root / "rgb_cases.json").read_text())
    case = next(c for c in cases if c["name"] == name)
    output = root / "native_rgb_v1" / name / (Path(case["input"]).stem + "_cc.npy")
    expected = np.load(output)
    actual = cosmetic_correct(np.load(case["input"]), case["config"], np.load(case["dark"]),
                              channel_axis=case["channel_axis"],
                              master_dark_channel_axis=case["master_dark_channel_axis"])
    np.testing.assert_array_equal(actual.pixels.view(np.uint32), expected.view(np.uint32))


def test_rgb_target_and_master_have_independent_layout_axes_cuda():
    chw = np.random.default_rng(1995).random((3, 16, 20), dtype=np.float32)
    target = np.moveaxis(chw, 0, 2)
    master = np.moveaxis(np.full_like(chw, .2), 0, 1)
    result = cosmetic_correct(target, {"useMasterDark": True, "hotDarkCheck": True,
                                      "hotDarkLevel": 1}, master,
                              channel_axis=-1, master_dark_channel_axis=1)
    np.testing.assert_array_equal(result.pixels.view(np.uint32), target.view(np.uint32))


def test_float32_reader_clips_before_template_science_cuda():
    image = np.full((32, 32), .2, np.float32)
    image[0, 0], image[0, 1], image[3, 4], image[-1, -1] = -.1, 1.2, -.3, 1.4
    result = cosmetic_correct(image, {"useDefectList": True, "defects": [
        {"defectEnabled": True, "defectAddress": 999}]})
    np.testing.assert_array_equal(result.pixels.view(np.uint32), np.clip(image, 0, 1).view(np.uint32))
    assert result.audit["input_clipped_low_count"] == result.audit["input_clipped_high_count"] == 2


def test_native_float_reader_fixture():
    root_env = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    if not root_env:
        pytest.skip("set GLASS_WBPP_PARITY_ROOT for independently generated native fixtures")
    root = Path(root_env) / "expansion_v2/calibration/cc_template"
    actual = cosmetic_correct(np.load(root / "inputs/out_of_range.npy"), {
        "useDefectList": True, "defects": [{"defectEnabled": True, "defectAddress": 999}]})
    expected = np.load(root / "native_rgb_v1/float_range_identity/out_of_range_cc.npy")
    np.testing.assert_array_equal(actual.pixels.view(np.uint32), expected.view(np.uint32))


def test_native_master_float_reader_fixture():
    root_env = os.environ.get("GLASS_WBPP_PARITY_ROOT")
    if not root_env:
        pytest.skip("set GLASS_WBPP_PARITY_ROOT for independently generated native fixtures")
    root = Path(root_env) / "expansion_v2/calibration/cc_template"
    actual = cosmetic_correct(np.load(root / "inputs/rgb_image.npy"), {
        "useMasterDark": True, "hotDarkCheck": True, "coldDarkCheck": True,
        "hotDarkLevel": .5, "coldDarkLevel": .05, "amount": .7},
        np.load(root / "inputs/range_dark.npy"), channel_axis=0)
    expected = np.load(root / "native_dark_range_v1/range_master/rgb_image_cc.npy")
    np.testing.assert_array_equal(actual.pixels.view(np.uint32), expected.view(np.uint32))


class _ContractTensor:
    """Metadata-only tensor double that refuses accidental host materialization."""

    def __init__(self, shape=(16, 20), dtype="float32", device_id=0, domain="job1"):
        self.shape, self.dtype, self.device_id = shape, np.dtype(dtype), device_id
        self.domain = domain

    def __array__(self, *args, **kwargs):
        raise AssertionError("device facade attempted to materialize image pixels")


class _ContractContext:
    def __init__(self, anchor, parameters, master):
        self.shape, self.device_id = tuple(anchor.shape), anchor.device_id
        self.domain = anchor.domain
        if master is not None and parameters["useMasterDark"] and master.domain != self.domain:
            raise ValueError("CC master DeviceTensor belongs to a different job accounting domain")
        self.parameters = copy.deepcopy(parameters)
        self.closed, self.frames = False, 0
        self.failure = None

    def process(self, image):
        if self.closed:
            raise RuntimeError("CosmeticCorrection device context is closed")
        if self.failure is not None:
            raise self.failure
        if image.domain != self.domain:
            raise ValueError("CC input DeviceTensor belongs to a different job accounting domain")
        self.frames += 1
        audits = []
        for c in range(3 if len(self.shape) == 3 else 1):
            audits.append({"dark_hot_count": c+1, "dark_cold_count": c+2,
                           "auto_hot_count": c+3, "auto_cold_count": c+4,
                           "defect_list_count": c+5, "input_clipped_low_count": c+6,
                           "input_clipped_high_count": c+7,
                           "auto_median": c+.25, "auto_avgdev": c+.5})
        return {"pixels": _ContractTensor(self.shape, device_id=self.device_id, domain=self.domain),
                "channel_audits": audits}

    def info(self):
        return {"closed": self.closed, "frames_processed": self.frames,
                "persistent_device_bytes": 0 if self.closed else 1024,
                "workspace_bytes": 0 if self.closed else 768,
                "whole_image_h2d_bytes": 0, "whole_image_d2h_bytes": 0,
                "retains_anchor_or_master_frame": False, "outputs_owned_by_context": False}

    def close(self):
        self.closed = True


@pytest.fixture
def device_contract_backend(monkeypatch):
    from glass.engine import wbpp_gpu

    class Backend:
        DeviceTensor = _ContractTensor
        cuda_cosmetic_template_device = True

        def __init__(self):
            self.created = 0
            self.queries = 0

        def create_cosmetic_template_device_context(self, anchor, config, master):
            self.created += 1
            return _ContractContext(anchor, config, master)

        def cosmetic_template_device_requirements(self, anchor, config, master):
            self.queries += 1
            return {"workspace_bytes": 768, "template_upper_bound_bytes": 512,
                    "persistent_upper_bound_bytes": 1280, "construction_workspace_bytes": 512,
                    "output_bytes": 4*int(np.prod(anchor.shape)),
                    "workspace_includes_algorithm_scratch": True,
                    "input_and_master_bytes_included": False}

    native = Backend()
    monkeypatch.setattr(wbpp_gpu, "_backend", lambda: native)
    return native


def test_device_contract_memory_query_does_not_create_context(device_contract_backend):
    memory = query_device_context_memory(_ContractTensor(), {"amount": .3})
    assert memory["workspace_bytes"] == 768 and memory["workspace_includes_algorithm_scratch"]
    assert device_contract_backend.queries == 1
    assert device_contract_backend.created == 0


def test_device_contract_anchor_and_master_not_retained(device_contract_backend):
    anchor, master = _ContractTensor(), _ContractTensor()
    a, m = weakref.ref(anchor), weakref.ref(master)
    parameters = {"useMasterDark": True, "hotDarkCheck": True, "amount": .3}
    context = prepare_device_context(anchor, parameters, master)
    parameters["amount"] = 0
    exposed = context.parameters
    exposed["amount"] = 0
    assert context.parameters["amount"] == float(np.float32(.3))
    del anchor, master
    gc.collect()
    assert a() is None and m() is None
    assert not context.info()["retains_anchor_or_master_frame"]


def test_device_contract_reuse_new_outputs_preserves_internal_clip_audit(device_contract_backend):
    image = _ContractTensor()
    context = prepare_device_context(image, {})
    first, second = context.process(image), context.process(image)
    assert first.pixels is not second.pixels and first.pixels is not image
    assert first.audit["input_clipped_low_count"] == 6
    assert first.audit["input_clipped_high_count"] == 7
    assert first.audit["input_reader_policy"] == "truncate_0_1_before_filters_and_statistics"
    assert first.audit["device_resident"] is True
    assert context.info()["frames_processed"] == 2
    assert device_contract_backend.created == 1
    context.close()
    assert context.info()["persistent_device_bytes"] == 0
    assert first.pixels.shape == image.shape  # Closing never mutates returned handles.
    with pytest.raises(RuntimeError, match="closed"):
        context.process(image)


def test_device_contract_rgb_master_broadcast_audit(device_contract_backend):
    image, master = _ContractTensor((3, 16, 20)), _ContractTensor()
    context = prepare_device_context(image, {"useMasterDark": True, "hotDarkCheck": True}, master)
    result = context.process(image)
    assert result.pixels.shape == (3, 16, 20)
    assert result.audit["master_channel_mapping"] == [0, 0, 0]
    assert result.audit["input_clipped_low_count"] == 6+7+8
    assert result.audit["auto_median"] == [.25, 1.25, 2.25]
    assert result.audit["channel_axis"] == 0


@pytest.mark.parametrize("anchor", [np.zeros((16, 20), np.float32),
    _ContractTensor(dtype="uint16"), _ContractTensor((16, 20, 3)), _ContractTensor((3, 12, 20))])
def test_device_contract_rejects_upload_conversion_or_invalid_layout(device_contract_backend, anchor):
    with pytest.raises(CosmeticTemplateError):
        prepare_device_context(anchor, {})
    assert device_contract_backend.created == 0


@pytest.mark.parametrize("master", [None, _ContractTensor((20, 16)), _ContractTensor(device_id=1)])
def test_device_contract_master_validation_before_allocation(device_contract_backend, master):
    with pytest.raises(CosmeticTemplateError, match="master_dark"):
        prepare_device_context(_ContractTensor(), {"useMasterDark": True, "hotDarkCheck": True}, master)
    assert device_contract_backend.created == 0


def test_device_contract_input_geometry_and_device_must_match(device_contract_backend):
    context = prepare_device_context(_ContractTensor(), {})
    for image in (_ContractTensor((20, 16)), _ContractTensor(device_id=1)):
        with pytest.raises(CosmeticTemplateError, match="must match"):
            context.process(image)
    assert context.info()["frames_processed"] == 0


def test_device_contract_cross_job_tensor_is_rejected_without_host_fallback(device_contract_backend):
    context = prepare_device_context(_ContractTensor(), {})
    with pytest.raises(CosmeticTemplateError, match="different job accounting domain"):
        context.process(_ContractTensor(domain="job2"))
    assert context.info()["frames_processed"] == 0


def test_device_contract_cross_job_master_rejected_by_native_factory(device_contract_backend):
    with pytest.raises(ValueError, match="different job accounting domain"):
        prepare_device_context(_ContractTensor(), {"useMasterDark": True, "hotDarkCheck": True},
                               _ContractTensor(domain="job2"))


def test_device_contract_native_geometry_error_keeps_public_code(device_contract_backend):
    context = prepare_device_context(_ContractTensor(), {})
    context._native.failure = ValueError("native_cosmetic_undefined_geometry: invalid source address")
    with pytest.raises(NativeCosmeticGeometryError) as raised:
        context.process(_ContractTensor())
    assert raised.value.code == "native_cosmetic_undefined_geometry"


def test_device_contract_closed_context_manager(device_contract_backend):
    context = prepare_device_context(_ContractTensor(), {})
    with context:
        assert not context.info()["closed"]
    assert context.info()["closed"]
    with pytest.raises(RuntimeError, match="closed"):
        context.__enter__()


def test_device_contract_missing_feature_does_not_fallback(device_contract_backend):
    from glass.engine.wbpp_gpu import CUDAUnavailableError

    device_contract_backend.cuda_cosmetic_template_device = False
    with pytest.raises(CUDAUnavailableError, match="device-resident"):
        prepare_device_context(_ContractTensor(), {})


def test_device_source_uses_shared_accounting_without_hidden_allocators():
    repo = Path(__file__).resolve().parents[1]
    source = (repo / "cpp/cuda/wbpp_cosmetic_template_kernels.cu").read_text()
    device = source.split("using Tensor = std::shared_ptr<WbppDeviceTensor>;", 1)[1]
    assert "anchor.allocate_like" in device
    assert "input.allocate_like(input.spec(),nullptr)" in device
    assert "master->read(nullptr)" in device and "input.read(nullptr)" in device
    assert "output->publish(nullptr)" in device
    for forbidden in ("cudaMalloc(", "cudaFree(", "cudaDeviceSynchronize(",
                      "cudaMemcpy(", "thrust::device_vector"):
        assert forbidden not in device
    assert "cub::DeviceRadixSort::SortKeys(nullptr" in device
    assert "cub::DeviceSelect::If(nullptr" in device


def test_device_source_retains_cc_read_clip_and_no_whole_image_host_copy():
    repo = Path(__file__).resolve().parents[1]
    source = (repo / "cpp/cuda/wbpp_cosmetic_template_kernels.cu").read_text()
    process = source.split("CosmeticTemplateDeviceResult CosmeticTemplateDeviceContext::process", 1)[1]
    process = process.split("CosmeticTemplateDeviceInfo CosmeticTemplateDeviceContext::info", 1)[0]
    assert process.index("read_normalized<<<") < process.index("filters<<<")
    assert "cudaMemcpyHostToDevice" not in process
    assert "cudaMemcpyAsync(st,stats,sizeof(st),cudaMemcpyDeviceToHost,nullptr)" in process
    assert "cudaMemcpyAsync(ct,count,sizeof(ct),cudaMemcpyDeviceToHost,nullptr)" in process
    assert "cudaStreamSynchronize(nullptr)" in process


def test_device_source_cross_job_checks_and_all_explicit_copies_join_global_telemetry():
    repo = Path(__file__).resolve().parents[1]
    source = (repo / "cpp/cuda/wbpp_cosmetic_template_kernels.cu").read_text()
    device = source.split("using Tensor = std::shared_ptr<WbppDeviceTensor>;", 1)[1]
    assert "anchor.shares_accounting_domain(*master)" in device
    assert "p.statistics->shares_accounting_domain(input)" in device
    assert device.count("cudaMemcpyAsync(") == device.count("record_transfer_bytes(") == 7
    for copy_call in device.split("check(cudaMemcpyAsync(")[1:]:
        # Every successful explicit enqueue is recorded before another action
        # can synchronize, fail, or start a second copy.
        after_enqueue = copy_call.split(";", 1)[1]
        first_statement = after_enqueue.split(";", 1)[0]
        assert "record_transfer_bytes(" in first_statement
