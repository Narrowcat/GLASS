"""LN reference generation and integration of independently produced stage data."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def integration_settings(parameters: dict, *, reference_build: bool = False) -> dict:
    """Translate WBPP's light controls without changing their native meaning."""
    rejections = {0: "none", 2: "percentile", 3: "sigma", 4: "winsorized",
                  6: "linear_fit", 8: "gesd", 9: "rcr", 999: "auto"}
    direct = ("ESD_Outliers_4", "ESD_Significance_4", "minWeight", "sigmaLow_4", "sigmaHigh_4",
              "percentileLow_4", "percentileHigh_4", "linearFitLow_4", "linearFitHigh_4", "rcrLimit_4",
              "generateRejectionMaps")
    result = {key: parameters[key] for key in direct if key in parameters}
    result["evaluateSNR"] = True
    if "RCR_Limit_4" in parameters:
        result["rcrLimit_4"] = parameters["RCR_Limit_4"]
    result["rejection"] = "auto" if reference_build else rejections[parameters.get("rejection_4", 999)]
    result["combination"] = "average" if reference_build else (
        "average", "median", "minimum", "maximum")[parameters.get("combination_4", 0)]
    for suffix in ("Low", "High"):
        result["largeScaleClip" + suffix] = parameters.get("lightsLargeScaleRejection" + suffix, False)
        result["largeScaleClip" + suffix + "ProtectedLayers"] = parameters.get("lightsLargeScaleRejectionLayers" + suffix, 2)
        result["largeScaleClip" + suffix + "Growth"] = parameters.get("lightsLargeScaleRejectionGrowth" + suffix, 2)
    if reference_build:
        result.update(minWeight=0, generateRejectionMaps=False)
    return result


def normalize_integrate(eligible, registered, measured, document, params, request,
                        output, progress, masters, registration_failures, *, context=None):
    from glass.api import GlassAPIError, _atomic_json
    from glass.engine.wbpp_final_integration import IntegrationDataError, integrate_gpu
    from glass.engine.wbpp_frame_selection import (
        PARAMETER_NAMES, integration_weights_from_measurements, select_ln_reference,
    )
    from glass.engine.wbpp_ln_estimator import (
        LNDataError, apply_ln_process_gpu, config_from_wbpp, estimate_ln_model_gpu, prepare_ln_reference_gpu,
    )
    from glass.engine.wbpp_measurement_gpu import (
        MeasurementError, measure_integration_frame_gpu, normalize_xisf_input_gpu,
    )
    from glass.wbpp_independent import (
        _json_value, _read_reference, _save_array, _save_model, _stage_only_result,
    )

    context = context or {}
    paths = dict(registered)
    selection_params = {key: params[key] for key in PARAMETER_NAMES if key in params}
    weighting_mode = ("PSFSignalWeight", "PSFSNR", "PSFScaleSNR", "SNREstimate", "CSVWeightsFile")[
        params.get("subframesWeightsMethod", 0)] if params.get("subframeWeightingEnabled", True) else "DontCare"
    control = context.get("group_parameters", {})
    drizzle = (control.get("drizzleData.enabled", False) and params.get("imageRegistration", True)
               and params.get("integrate", True))
    if params.get("combination_4", 0) != 0 and not drizzle:
        weighting_mode = "DontCare"
    ii_cache = {}
    ii_documents = set()
    integration_dir = output / "integration_measurements"

    def read_ln_image(source_id):
        # These NPY artifacts represent files reopened by native LN. LPS may
        # leave negative/out-of-range values when ordinary registration is off.
        return normalize_xisf_input_gpu(np.load(paths[source_id], mmap_mode="r"))

    def weight_document(ids, models, *, reference_build=False):
        mode = "PSFSignalWeight" if reference_build else weighting_mode
        rows = []
        for source_id, model in zip(ids, models, strict=True):
            if mode in ("DontCare", "CSVWeightsFile"):
                metrics = {}
            else:
                scale = None
                if mode == "PSFScaleSNR":
                    relative = None if model is None else model.relative_scale_factors
                    if relative is None or len(relative) < 1:
                        raise IntegrationDataError("PSFScaleSNR requires relative scale factors in the local normalization model")
                    scale = float(relative[0])
                inherited = measured.get(source_id)
                if not inherited or inherited.get("ic") is None:
                    inherited = None
                source_path = Path(paths[source_id]).resolve()
                snapshot = source_path.stat()
                # This cache lives only for this job. All calls use the same
                # default II measurement parameters and XISF reader profile.
                # Weighting selects one of the metrics already calculated;
                # it does not change the detector, fitting or noise profile.
                # Keep scale in the key conservatively, and invalidate if a
                # file or inherited IC document changes between the two uses.
                key = (source_id, str(source_path), snapshot.st_dev, snapshot.st_ino,
                       snapshot.st_size, snapshot.st_mtime_ns, snapshot.st_ctime_ns, scale,
                       json.dumps(_json_value(inherited), sort_keys=True, separators=(",", ":")))
                if key not in ii_cache:
                    row = measure_integration_frame_gpu(np.load(paths[source_id], mmap_mode="r"), source_id,
                        weighting=mode, inherited_metadata=inherited, relative_scale=scale, input_is_xisf=True)
                    ii_cache[key] = row
                base = ii_cache[key]
                metrics = base["metrics"]
                selected = metrics[mode]
                # A successful reference PSFSignalWeight does not establish
                # that another requested weight is significant and usable.
                if (selected is None or not math.isfinite(selected) or selected <= 0
                        or 1. + selected == 1.):
                    raise MeasurementError(f"Zero or insignificant ImageIntegration {mode} weight")
                document_key = (key, mode)
                if document_key not in ii_documents:
                    row = {**base, "weight": {"algorithm": mode, "value": selected, "normalized": False}}
                    integration_dir.mkdir(exist_ok=True)
                    _atomic_json(integration_dir / (source_id + "_" + mode + ".json"), _json_value(row))
                    ii_documents.add(document_key)
            rows.append({"source_id": source_id, "metrics": metrics})
        settings = dict(selection_params)
        settings["subframeWeightingEnabled"] = mode != "DontCare"
        if reference_build:
            settings["subframesWeightsMethod"] = 0
        overrides = request.get("decisions", {}).get("integration_weights", {}).get("weights_by_source_id")
        return integration_weights_from_measurements(
            {"rows": rows, "producer": "glass", "measurement_stage": "ImageIntegration_registered"}, ids,
            parameters=settings, formula_document=document if mode == "CSVWeightsFile" else None,
            csv_weights=overrides if mode == "CSVWeightsFile" else None,
        )

    def integrate(ids, models, directory, *, reference_build=False):
        try:
            weights = weight_document(ids, models, reference_build=reference_build)
        except MeasurementError as error:
            raise IntegrationDataError(str(error)) from error
        kwargs = {}
        if not params.get("localNormalization", True) and not reference_build:
            kwargs.update(normalization="additive_with_scaling", subtract_pedestals=True,
                pedestals_dn16=[context.get("calibration_audits", {}).get(x, {}).get("output_pedestal_dn", 0) for x in ids])
        result = integrate_gpu([paths[x] for x in ids], models, weights["raw_weights"],
            output_dir=directory, source_ids=ids, wbpp_parameters=integration_settings(params, reference_build=reference_build),
            tile_rows=request["options"]["tile_rows"], reference_mode=reference_build,
            device_cache_bytes=request["options"].get("device_cache_bytes"),
            host_cache_bytes=request["options"].get("host_cache_bytes"),
            weight_mode=weights["weight_mode"], return_rejection_masks=drizzle and not reference_build, **kwargs)
        return result

    models, included, failures, model_artifacts, normalized_images = [], list(eligible), [], {}, {}
    if params.get("localNormalization", True):
        decision = request.get("decisions", {}).get("ln_reference")
        if decision and "by_group" in decision:
            decision = decision["by_group"].get(context.get("group_id"))
            if decision:
                decision = ({key: value for key, value in decision.items() if key != "valid"}
                            if decision.get("valid", True) else None)
        bindings = {path: {"source_id": source_id, "path": registered[source_id]}
                    for path, source_id in context.get("reference_path_source_ids", {}).items() if source_id in registered}
        chosen = select_ln_reference(document, eligible, parameters=selection_params,
                                     decision=decision, reference_bindings=bindings)
        ln_dir = output / "local_normalization"
        ln_dir.mkdir()
        candidate_ids = list(chosen.get("reference_source_ids", []))
        if chosen.get("references"):
            candidate_ids = []
            for index, item in enumerate(chosen["references"]):
                source_id = item.get("source_id")
                if source_id not in paths:
                    source_id = "external_ln_" + str(index)
                    expected = next((row for row in context.get("external_inputs", []) if row["path"] == item["path"]), None)
                    pixels, provenance = _read_reference(item["path"], expected=expected)
                    artifact = _save_array(ln_dir, source_id, pixels)
                    paths[source_id] = artifact["path"]
                    progress("ln_external_reference", "succeeded", {"input": provenance, "output": artifact})
                candidate_ids.append(source_id)
        best = candidate_ids[0]
        reference = read_ln_image(best)
        if len(candidate_ids) > 1:
            progress("ln_reference", "running", chosen)
            candidate_models = []
            candidate_files = []
            config = config_from_wbpp(reference.shape, params, reference_integration=True)
            try:
                auxiliary_id = next(x for x in candidate_ids if x != best)
                state = prepare_ln_reference_gpu(reference, config=config,
                    auxiliary_target=read_ln_image(auxiliary_id))
                for source_id in candidate_ids:
                    estimate = estimate_ln_model_gpu(reference, read_ln_image(source_id),
                                                      config=config, reference_state=state)
                    if not estimate.valid:
                        raise GlassAPIError("invalid_ln_model", str(estimate.reason))
                    candidate_models.append(estimate.model)
                    _save_model(ln_dir, "candidate_" + source_id, estimate.model)
                    candidate_files.extend((ln_dir / ("candidate_" + source_id + suffix)) for suffix in (".npz", ".json"))
                combined = integrate(candidate_ids, candidate_models, output / "ln_reference", reference_build=True)
                # WBPP saves the composite reference, then LN reopens it.
                reference = normalize_xisf_input_gpu(combined.pixels)
                progress("ln_reference", "succeeded", {"selection": chosen, "audit": combined.audit})
            except (GlassAPIError, IntegrationDataError, LNDataError) as error:
                if error.code not in ("invalid_ln_model", "integration_data_failed", "ln_data_failed"):
                    raise
                for path in candidate_files:
                    # These paths are created by this attempt in a new job
                    # directory; never remove supplied external reference data.
                    path.unlink(missing_ok=True)
                progress("ln_reference", "failed", {"fallback_source_id": best, "error": str(error)})
        config = config_from_wbpp(reference.shape, params, reference_integration=False)
        reference_error = None
        try:
            state = prepare_ln_reference_gpu(reference, config=config)
        except LNDataError as error:
            reference_error = error
        included = []
        for source_id in eligible:
            progress("ln:" + source_id, "running")
            source = read_ln_image(source_id)
            try:
                if reference_error is not None:
                    raise reference_error
                estimate = estimate_ln_model_gpu(reference, source, config=config, reference_state=state)
            except LNDataError as error:
                failures.append(source_id)
                progress("ln:" + source_id, "failed", {"reason": str(error), "code": error.code})
                continue
            if not estimate.valid:
                failures.append(source_id)
                progress("ln:" + source_id, "failed", {"reason": estimate.reason, "audit": estimate.audit})
                continue
            artifact = _save_model(ln_dir, source_id, estimate.model)
            model_artifacts[source_id] = artifact
            if params.get("localNormalizationGenerateImages", False):
                normalized_images[source_id] = _save_array(ln_dir, source_id + "_normalized",
                                                            apply_ln_process_gpu(source, estimate.model))
            models.append(estimate.model)
            included.append(source_id)
            progress("ln:" + source_id, "succeeded", {"model": artifact, "audit": estimate.audit})
    else:
        models = [None] * len(included)
        progress("local_normalization", "skipped", {"reason": "localNormalization=false"})
    if not params.get("integrate", True):
        return _stage_only_result(masters, {x: registered[x] for x in included}, stage="local_normalization",
            ln_models=model_artifacts, normalized_images=normalized_images,
            registration_failed_source_ids=registration_failures, ln_failed_source_ids=failures)
    progress("final_integration", "running")
    result = integrate(included, models, output / "integration")
    progress("final_integration", "succeeded", {"outputs": result.outputs, "audit": result.audit})
    outputs = dict(result.outputs)
    drizzle_products = {}
    if drizzle:
        from glass.wbpp_independent_drizzle import run_drizzle_integration
        drizzle_paths, drizzle_products = run_drizzle_integration(
            result.drizzle_metadata, result.rejection_masks, dict(zip(included, models, strict=True)),
            result.pixels.shape, context, output, progress)
        # Ordinary II products keep their original geometry and names. The
        # separate primary_output identifies the final WBPP Drizzle master.
        outputs.update(drizzle_paths)
    return {"outputs": outputs, "primary_output": "drizzle_pixels" if drizzle else "pixels",
            "drizzle_products": drizzle_products, "masters": masters,
            "included_source_ids": result.audit.get("active_frame_ids", included),
            "registration_failed_source_ids": registration_failures, "ln_failed_source_ids": failures,
            "ln_models": model_artifacts, "normalized_images": normalized_images,
            "actual_backend": "cuda", "native_runtime_required": False, "wbpp_equivalence": "not_certified"}
