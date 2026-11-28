"""CPU stub graph checks: ownership, science branching and queued artifacts."""
from types import SimpleNamespace
import json
import numpy as np
import pytest

from glass.engine.wbpp_frame_store import FrameHandle, FrameKey, FrameStore
from glass.engine.wbpp_job_runtime import JobRuntime, PROCESS_F32, XISF_F32
from glass.engine.wbpp_local_normalization import WBPPDeviceNormalizationData
from glass.engine import wbpp_ln_estimator as ln, wbpp_final_integration as ii
from glass.engine import wbpp_measurement_gpu as measurement, wbpp_frame_selection as selection
from glass.wbpp_independent_integration_store import (
    drizzle_result_document, integration_result_document, normalize_integrate_store,
)


class Tensor:
    def __init__(self, array, owner):
        self.data = np.array(array, copy=True, order="C")
        self.shape, self.dtype = self.data.shape, self.data.dtype
        self.nbytes, self.device_id, self.owner = self.data.nbytes, 0, owner

    def synchronize(self):
        pass

    def __array__(self, *args, **kwargs):
        raise AssertionError("scientific orchestration cannot implicitly gather pixels")


class Transfers:
    def allocate(self, shape, dtype):
        return Tensor(np.zeros(shape, dtype), self)

    def upload_bytes(self, tensor, offset, chunk):
        tensor.data.reshape(-1).view(np.uint8)[offset:offset + chunk.nbytes] = chunk.reshape(-1)

    def publish_upload(self, tensor):
        pass

    def download_bytes(self, tensor, offset, count):
        return tensor.data.reshape(-1).view(np.uint8)[offset:offset + count].copy()

    def clone(self, tensor):
        return Tensor(tensor.data, self)

    def owns(self, tensor):
        return tensor.owner is self

    def info(self):
        return {"pinned_bytes": 0}

    def close(self):
        pass


@pytest.fixture
def graph(tmp_path, monkeypatch):
    transfers = Transfers()
    store = FrameStore(job_id="fixture", gpu_budget_bytes=32 * 1024**3,
        ram_budget_bytes=32 * 1024**2, write_queue_bytes=1024**2,
        transient_budget_bytes=4096, chunk_bytes=4096, backend=transfers, temp_root=tmp_path / "temp")
    output = tmp_path / "products"
    output.mkdir()
    runtime = JobRuntime(store, output_dir=output)
    source_ids = ["a", "b", "c"]
    handles = {source_id: store.publish_host(FrameKey(source_id, "registered.process", PROCESS_F32),
        np.full((256, 256), .1 + .001 * i, np.float32)) for i, source_id in enumerate(source_ids)}
    paths = {source_id: str(tmp_path / "forbidden" / (source_id + ".npy")) for source_id in source_ids}
    calls, events, discarded = [], [], []
    original_discard = runtime.discard

    def discard(handle):
        discarded.append(handle)
        return original_discard(handle)

    monkeypatch.setattr(runtime, "discard", discard)
    chosen = {"reference_source_ids": ["a"], "best_source_id": "a", "reference_count": 1}

    def normalized(tensor):
        calls.append(("normalize", tensor))
        return Tensor(np.clip(tensor.data, 0, 1), transfers)

    def prepare(reference, *, config, reference_identity, **kwargs):
        calls.append(("prepare", reference_identity, config.reference_rejection))
        return ln.LNDeviceReferenceEstimate(reference, Tensor(reference.data, transfers),
            Tensor(np.zeros(reference.shape, np.uint8), transfers),
            Tensor(np.zeros(reference.shape, np.uint8), transfers), None, reference_identity,
            config, {"producer": "glass"})

    invalid = set()

    def estimate(reference, target, *, config, reference_state, target_identity, **kwargs):
        source_id = target_identity[1].source_id
        calls.append(("estimate", source_id, config.reference_rejection))
        shape = ln.ln_device_requirements(reference.shape, config=config, operation="model")["outputs"]["scaling"]["shape"]
        valid = (source_id, config.reference_rejection) not in invalid
        model = WBPPDeviceNormalizationData(reference.shape[1], reference.shape[0], int(config.scale), 2, valid,
            Tensor(np.ones(shape, np.float32), transfers) if valid else None,
            Tensor(np.zeros(shape, np.float32), transfers) if valid else None,
            np.zeros(1) if valid else None, relative_scale_factors=np.array([1.]) if valid else None,
            declared_channels=1)
        return ln.LNModelEstimate(model, {"producer": "glass"}, valid, None if valid else "invalid_test_scale")

    weights = {source_id: {"PSFSignalWeight": 2., "PSFSNR": 3., "PSFScaleSNR": 4., "SNREstimate": 5.}
               for source_id in source_ids}

    def measure(image, source_id, **kwargs):
        calls.append(("measure", source_id, kwargs))
        return {"metrics": dict(weights[source_id]), "audit": {"producer": "glass"}}

    def integrate(store, inputs, models, values, *, output_key, source_ids, **kwargs):
        assert all(isinstance(value, FrameHandle) for value in inputs)
        assert all(model is None or all(isinstance(h, FrameHandle) for h in model.device_tensors().values()) for model in models)
        assert all(value.key.reader_profile == PROCESS_F32 for value in inputs)
        calls.append(("integrate", list(source_ids), list(values), kwargs))
        pixel = store.publish_host(output_key, np.full(inputs[0].spec.shape, .11, np.float32))
        masks = {source_id: store.publish_host(FrameKey(source_id, "mask", "rejection-u8"),
            np.zeros(inputs[0].spec.shape, np.uint8)) for source_id in source_ids} if kwargs["return_rejection_masks"] else {}
        return SimpleNamespace(outputs={"pixels": pixel}, pixel_handle=pixel, mask_handles=masks,
            audit={"status": "succeeded", "active_frame_ids": list(source_ids)},
            normalization_statistics=None,
            drizzle_metadata={"source_ids": list(source_ids), "weights": [1.] * len(source_ids),
                "locations": [.1] * len(source_ids), "reference_locations": [.1] * len(source_ids),
                "scales": [1.] * len(source_ids), "pedestals": [0.] * len(source_ids)} if masks else None)

    from glass.engine import wbpp_psf
    monkeypatch.setattr(wbpp_psf, "_backend", lambda: SimpleNamespace())
    monkeypatch.setattr(measurement, "normalize_xisf_input_gpu", normalized)
    monkeypatch.setattr(measurement, "measure_integration_frame_gpu", measure)
    monkeypatch.setattr(ln, "prepare_ln_reference_gpu", prepare)
    monkeypatch.setattr(ln, "estimate_ln_model_gpu", estimate)
    monkeypatch.setattr(ln, "apply_ln_process_gpu", lambda image, model, **kw: Tensor(image.data, transfers))
    monkeypatch.setattr(selection, "select_ln_reference", lambda *a, **kw: chosen)
    monkeypatch.setattr(ii, "integrate_store_gpu", integrate, raising=False)
    context = dict(job_runtime=runtime, frame_store=store, registered_handles=handles,
                   job_transfer_context=transfers, group_id="g", group_parameters={}, calibration_audits={})
    document = {"rows": [{"source_id": source_id, "metrics": {}} for source_id in source_ids]}
    request = {"options": {"tile_rows": 64}, "decisions": {}}
    fixture = SimpleNamespace(store=store, runtime=runtime, paths=paths, output=output,
        context=context, calls=calls, events=events, chosen=chosen, invalid=invalid, weights=weights,
        ids=source_ids, document=document, request=request, discarded=discarded)
    try:
        yield fixture
    finally:
        runtime.close()


def run(graph, params, measured=None):
    return normalize_integrate_store(graph.ids, graph.paths, measured or {}, graph.document,
        params, graph.request, graph.output, lambda *event: graph.events.append(event),
        {"master": "artifact"}, ["registration_failed"], context=graph.context)


def test_cpu_no_ln_uses_original_process_handles_and_actual_dn_pedestals(graph):
    graph.context["calibration_audits"] = {"a": {"output_pedestal_dn": 23}, "b": {"output_pedestal_dn": 31}}
    result = run(graph, {"localNormalization": False, "subframeWeightingEnabled": False})
    record = next(call for call in graph.calls if call[0] == "integrate")
    assert record[2] == [1., 1., 1.]
    assert record[3]["normalization"] == "additive_with_scaling"
    assert record[3]["subtract_pedestals"] and record[3]["pedestals_dn16"] == [23, 31, 0]
    assert record[3]["weight_mode"] == "DontCare"
    assert not any(call[0] == "normalize" for call in graph.calls)
    assert result["primary_output"] == "pixels"
    assert graph.runtime.stats()["required_persistence_wait_seconds"] == 0
    assert not (graph.output / "integration" / "result.json").exists()
    graph.runtime.complete_required()
    assert np.load(result["outputs"]["pixels"]).shape == (256, 256)
    report = json.loads((graph.output / "integration" / "result.json").read_text())
    assert report["status"] == "succeeded" and "audit" not in report
    assert report["scope"] == "independent_final_integration"
    assert report["outputs"]["pixels"]["persistence"] == "complete"
    assert len(report["outputs"]["pixels"]["sha256"]) == 64
    assert report["runtime_audit"]["kind"] == "global_store_image_integration_runtime"


def test_cpu_stage_only_exports_models_async_and_normalizes_each_version_once(graph):
    result = run(graph, {"integrate": False, "subframeWeightingEnabled": False,
                         "localNormalizationGenerateImages": True})
    assert result["last_requested_stage"] == "local_normalization"
    assert result["frames"] == graph.paths
    assert not any(call[0] == "integrate" for call in graph.calls)
    assert len([call for call in graph.calls if call[0] == "normalize"]) == 3
    assert len(result["ln_models"]) == len(result["normalized_images"]) == 3
    assert all(value["persistence"] == "pending" for value in result["ln_models"].values())
    assert graph.runtime.stats()["required_persistence_wait_seconds"] == 0
    assert len([handle for handle in graph.discarded if handle.key.reader_profile == XISF_F32]) == 3
    assert not any(handle.key.version == "registered.process" for handle in graph.discarded)
    graph.runtime.complete_required()
    for source_id, artifact in result["ln_models"].items():
        assert artifact["persistence"] == "complete"
        with np.load(artifact["coefficients_path"]) as archive:
            assert archive.files == ["scaling", "zero_offset", "bias", "relative_scale_factors"]
            assert archive["scaling"].shape == (1, 32, 32)
            assert archive["bias"].dtype == np.float64
        assert (graph.output / "local_normalization" / (source_id + ".json")).exists()


def test_cpu_failed_reference_attempt_has_no_candidate_export_race_and_falls_back(graph):
    graph.chosen["reference_source_ids"] = list(graph.ids)
    graph.invalid.add(("b", True))
    result = run(graph, {"integrate": False, "subframeWeightingEnabled": False})
    assert result["ln_failed_source_ids"] == []
    assert len(result["included_source_ids"]) == 3
    assert not any(path.name.startswith("candidate_") for path in (graph.output / "local_normalization").iterdir())
    assert any(event[:2] == ("ln_reference", "failed") and event[2]["fallback_source_id"] == "a" for event in graph.events)
    assert len([call for call in graph.calls if call[0] == "prepare"]) == 2
    assert len([call for call in graph.calls if call[0] == "normalize"]) == 3


def test_cpu_candidate_measurement_cache_does_not_validate_another_weight_mode(graph):
    graph.chosen["reference_source_ids"] = list(graph.ids)
    graph.weights["a"]["PSFSNR"] = 0.
    from glass.api import GlassAPIError
    with pytest.raises(GlassAPIError, match="Not enough valid ImageIntegration"):
        run(graph, {"subframesWeightsMethod": 1})
    assert len([call for call in graph.calls if call[0] == "measure"]) == 3
    assert len([call for call in graph.calls if call[0] == "integrate"]) == 1
    assert len([call for call in graph.calls if call[0] == "normalize"]) == 4  # 3 sources + composite reference
    assert len([handle for handle in graph.discarded if handle.key.reader_profile == XISF_F32]) == 4


def test_cpu_invalid_final_ln_model_is_excluded_without_raw_tensor_publication(graph):
    graph.invalid.add(("b", False))
    result = run(graph, {"integrate": False, "subframeWeightingEnabled": False})
    assert result["included_source_ids"] == ["a", "c"]
    assert result["ln_failed_source_ids"] == ["b"]
    assert any(event[:2] == ("ln:b", "failed") and event[2]["reason"] == "invalid_test_scale" for event in graph.events)


def test_cpu_csv_weights_bypass_pixel_measurement(graph):
    graph.request["decisions"]["integration_weights"] = {"weights_by_source_id": {"a": 2., "b": 3., "c": 5.}}
    result = run(graph, {"localNormalization": False, "subframesWeightsMethod": 4})
    record = next(call for call in graph.calls if call[0] == "integrate")
    assert record[2] == [2., 3., 5.]
    assert record[3]["weight_mode"] == "CSVWeightsFile"
    assert not any(call[0] in ("measure", "normalize") for call in graph.calls)
    assert result["primary_output"] == "pixels"


def test_cpu_nonavg_disables_pixel_weights_when_drizzle_is_off(graph):
    result = run(graph, {"localNormalization": False, "subframesWeightsMethod": 1, "combination_4": 1})
    record = next(call for call in graph.calls if call[0] == "integrate")
    assert record[2] == [1., 1., 1.]
    assert record[3]["weight_mode"] == "DontCare"
    assert not any(call[0] in ("measure", "normalize") for call in graph.calls)
    assert result["primary_output"] == "pixels"


def test_cpu_explicit_external_reference_is_imported_via_store_and_never_reopens_products(graph, tmp_path):
    original = tmp_path / "selected_reference.npy"
    np.save(original, np.full((256, 256), .15, np.float32))
    before = original.read_bytes()
    graph.chosen["references"] = [{"path": str(original)}]
    result = run(graph, {"integrate": False, "subframeWeightingEnabled": False})
    assert result["included_source_ids"] == graph.ids
    event = next(event for event in graph.events if event[0] == "ln_external_reference")
    assert event[2]["input"]["path"] == str(original.resolve())
    assert event[2]["output"]["persistence"] == "pending"
    graph.runtime.complete_required()
    assert original.read_bytes() == before
    assert np.load(event[2]["output"]["path"]).shape == (256, 256)


def test_cpu_reference_data_failure_excludes_targets_and_releases_reader_views(graph, monkeypatch):
    def fail(*args, **kwargs):
        raise ln.LNDataError("reference lacks usable background nodes")

    monkeypatch.setattr(ln, "prepare_ln_reference_gpu", fail)
    result = run(graph, {"integrate": False, "subframeWeightingEnabled": False})
    assert result["included_source_ids"] == []
    assert result["ln_failed_source_ids"] == graph.ids
    assert len([handle for handle in graph.discarded if handle.key.reader_profile == XISF_F32]) == 3
    assert all(event[2]["code"] == "ln_data_failed" for event in graph.events if event[:2] in
               [("ln:" + source_id, "failed") for source_id in graph.ids])


def test_cpu_drizzle_uses_pre_sa_sources_logical_masks_and_budgeted_device_outputs(graph, monkeypatch):
    from glass import wbpp_independent_drizzle as driver
    from glass.engine import wbpp_drizzle_integration as drizzle
    graph.context["group_parameters"] = {"drizzleData.enabled": True, "drizzleData.scale": 2}
    graph.context["drizzle_source_handles"] = {source_id: graph.store.publish_host(
        FrameKey(source_id, "post_cc.pre_sa.read", XISF_F32), np.full((256, 256), .1, np.float32)) for source_id in graph.ids}
    received = []

    def dispatch(metadata, masks, models, shape, context, output, progress, **kwargs):
        assert all(isinstance(mask, FrameHandle) for mask in masks.values())
        assert all(isinstance(handle, FrameHandle) for model in models.values() for handle in model.device_tensors().values())
        assert kwargs["return_device"] and kwargs["workspace_reserved"]
        assert kwargs["source_handles"] is graph.context["drizzle_source_handles"]
        received.append(kwargs)
        owner = context["job_transfer_context"]
        return SimpleNamespace(pixels=Tensor(np.ones((512, 512), np.float32), owner),
                               weights=Tensor(np.ones((512, 512), np.float32), owner), audit={"frames": 3})

    monkeypatch.setattr(driver, "run_drizzle_integration", dispatch)
    monkeypatch.setattr(drizzle, "drizzle_memory_requirements", lambda *a, **kw: {
        "transient_workspace_bytes": 1024, "workspace_bytes_excluding_borrowed_source": 2 * 512 * 512 * 4 + 1024})
    result = run(graph, {"subframeWeightingEnabled": False, "imageRegistration": True})
    assert received and result["primary_output"] == "drizzle_pixels"
    assert result["outputs"]["pixels"].endswith("integration\\master.npy") or result["outputs"]["pixels"].endswith("integration/master.npy")
    assert result["outputs"]["drizzle_pixels"].endswith("pixels.npy")
    assert not (graph.output / "drizzle" / "result.json").exists()
    graph.runtime.complete_required()
    assert np.load(result["outputs"]["drizzle_pixels"]).shape == (512, 512)
    report = json.loads((graph.output / "drizzle" / "result.json").read_text())
    assert set(report) == {"audit", "source_ids", "metadata", "outputs", "runtime_audit"}
    assert report["metadata"]["locations"] == [.1, .1, .1]
    assert report["metadata"]["scales"] == [1., 1., 1.]
    assert all(value["persistence"] == "complete" and len(value["sha256"]) == 64
               for value in report["outputs"].values())


def test_cpu_public_ii_document_preserves_exact_science_leaves_and_live_artifacts():
    weights = np.array([1., np.nextafter(.4, 1.)], np.float64)
    statistics = np.array([[.1, .02, .03, .04, .05, 6.], [.2, .02, .03, .04, .05, 7.]])
    metadata = {"source_ids": ["a", "c"], "weights": np.array([1., .2]),
                "locations": np.array([.11, .12]), "reference_locations": np.array([.1, .1]),
                "scales": np.array([.9, 1.1]), "pedestals": np.array([0., .001])}
    audit = {"status": "succeeded", "scope": "global_store_image_integration",
             "parameters": {"combination": "average", "rejection": "gesd", "largeScaleClipLow": True},
             "active_frame_ids": ["a", "c"], "normalized_weights": weights.tolist(),
             "reference_statistics": statistics.tolist(), "counts": {"statistical_low_samples": 73},
             "diagnostics": {"statistics": [.01, .02], "finalNoiseEstimateRK": np.nextafter(.001, 1.)},
             "input_transports": {"device_stripes": 12}, "workspace_reserve_bytes": 12345}
    result = SimpleNamespace(audit=audit, normalization_statistics=statistics, drizzle_metadata=metadata)
    artifacts = {"pixels": {"path": "master.npy", "persistence": "pending"}}
    document = integration_result_document(result, artifacts, ["a", "b", "c"], [None, object(), object()],
                                           [.3, .01, .12], return_rejection_masks=True)
    assert "audit" not in document and document["scope"] == "independent_final_integration"
    assert document["active_frame_ids"] == ["a", "c"]
    np.testing.assert_array_equal(np.asarray(document["normalized_weights"]).view(np.uint64), weights.view(np.uint64))
    np.testing.assert_array_equal(np.asarray(document["reference_statistics"]).view(np.uint64), statistics.view(np.uint64))
    assert document["diagnostics"] is audit["diagnostics"]
    assert document["drizzle_metadata"] is metadata and document["drizzle_weights"] is metadata["weights"]
    assert document["inputs"][2]["normalized_weight"] == weights[1]
    assert document["inputs"][1]["selected"] is False
    assert document["large_scale_rejection_executed"] is True
    assert "input_transports" not in document
    assert document["runtime_audit"]["operator"]["input_transports"] == {"device_stripes": 12}
    assert document["outputs"] is artifacts
    artifacts["pixels"].update(sha256="exact-completed-hash", persistence="complete")
    assert document["outputs"]["pixels"]["sha256"] == "exact-completed-hash"
    assert document["outputs"]["pixels"]["persistence"] == "complete"
    assert audit["scope"] == "global_store_image_integration"  # Formatter does not mutate the producer.


def test_cpu_validation_masks_cannot_change_legacy_reference_drizzle_metadata():
    result = SimpleNamespace(audit={"active_frame_ids": ["a", "b", "c"]},
                             normalization_statistics=None, drizzle_metadata={"weights": [1., 2., 3.]})
    document = integration_result_document(result, {}, ["a", "b", "c"], [None] * 3, [1.] * 3,
                                           reference_mode=True, return_rejection_masks=False)
    assert document["drizzle_metadata"] is document["drizzle_weights"] is None
    assert document["stages"][0] == "gpu_full_image_median_two_sided_mad_bwmv"
    assert document["stages"][5] == "gpu_additive_with_scaling_output"


def test_cpu_drizzle_document_separates_runtime_from_science_without_snapshotting_pending():
    audit = {"frames": 3, "config": {"scale": 2}, "memory": {"peak_device_bytes": 42},
             "source_transport": {"reader_profile": XISF_F32}, "persistence": "caller_adopts_tensors"}
    metadata = {"locations": [np.nextafter(.1, 1.)], "scales": [.95]}
    artifacts = {"pixels": {"path": "pixels.npy", "persistence": "pending"}}
    document = drizzle_result_document(audit, ["a", "b", "c"], metadata, artifacts)
    assert document["audit"] == {"frames": 3, "config": {"scale": 2}}
    assert document["metadata"] is metadata
    assert document["runtime_audit"]["operator"]["memory"] == {"peak_device_bytes": 42}
    artifacts["pixels"].update(sha256="saved", persistence="complete")
    assert document["outputs"]["pixels"] == {"path": "pixels.npy", "sha256": "saved", "persistence": "complete"}


def test_cpu_fit_ln_catalogs_store_batches_large_frame_population(tmp_path, monkeypatch):
    from glass.engine import wbpp_psf, wbpp_compute_cohort
    from glass.wbpp_independent_integration_store import _DeferredRead, fit_ln_catalogs_store
    transfers = Transfers()
    store = FrameStore(job_id="cohort", gpu_budget_bytes=32 * 1024**3,
        ram_budget_bytes=512 * 1024**2, write_queue_bytes=1024**2,
        transient_budget_bytes=4096, chunk_bytes=4096, backend=transfers, temp_root=tmp_path / "temp")
    runtime = JobRuntime(store, output_dir=tmp_path / "out")
    monkeypatch.setattr(wbpp_psf, "_backend", lambda: SimpleNamespace(cuda_fixed_psf_cohort=True))
    monkeypatch.setattr(wbpp_compute_cohort, "supported", lambda: True)
    stars_per_frame = 4000
    fake_stars = np.ones((stars_per_frame, 6), dtype=np.float64)
    fake_fitted = {
        "catalog": np.ones((stars_per_frame, 29), dtype=np.float64),
        "valid": np.ones(stars_per_frame, dtype=bool),
        "cx": np.arange(stars_per_frame, dtype=np.float64),
        "cy": np.arange(stars_per_frame, dtype=np.float64),
        "barycenter_x": np.arange(stars_per_frame, dtype=np.float64),
        "barycenter_y": np.arange(stars_per_frame, dtype=np.float64),
        "signal": np.full(stars_per_frame, 50.0, dtype=np.float64),
        "rect": np.tile([0, 0, 4, 4], (stars_per_frame, 1)),
        "flux": np.full(stars_per_frame, 100.0, dtype=np.float64),
        "B": np.full(stars_per_frame, 0.1, dtype=np.float64),
        "A": np.full(stars_per_frame, 0.5, dtype=np.float64),
        "sx": np.full(stars_per_frame, 2.0, dtype=np.float64),
        "sy": np.full(stars_per_frame, 2.0, dtype=np.float64),
    }
    cohort_sizes = []
    monkeypatch.setattr(ln, "detect_ln_psf_catalog_gpu", lambda image, config, **kw: {"stars": fake_stars, "audit": {}})
    def fake_cohort_fit(images, stars_list, **kw):
        cohort_sizes.append(len(images))
        return {"results": [fake_fitted for _ in images], "device_workspace": {}, "device_scheduling": {"frames": len(images)}}
    monkeypatch.setattr(wbpp_psf, "fit_psf_catalog_cohort_gpu", fake_cohort_fit)
    handles = [store.publish_host(FrameKey(f"f{i}", "registered.process.read", XISF_F32),
               np.zeros((64, 64), np.float32)) for i in range(20)]
    cache, events, resolved = {}, [], []
    def resolve(d):
        resolved.append(d.source.key.source_id)
        return d.source
    try:
        fit_ln_catalogs_store(runtime, [handles[0], *[_DeferredRead(h, h.key, h.spec, h.job_id) for h in handles[1:]]],
            ln.LNConfig(scale=64, method="psf"), cache=cache,
            progress=lambda *e: events.append(e), resolve=resolve)
        assert len(cache) == 20
        assert cohort_sizes == [20]
        assert len(resolved) == 19
    finally:
        runtime.close()
