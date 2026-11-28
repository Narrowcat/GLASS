"""Private disposable process for the versioned local API."""

from __future__ import annotations

from pathlib import Path
import sys
import traceback

from glass.api import GlassAPIError, _atomic_json, _read_json


def execute(request: dict) -> None:
    from astropy.io import fits

    from glass.capabilities import cuda_extension_available
    from glass import cli
    from glass.cli import main
    from glass.io.json_io import write_json
    from glass.metadata.scanner import scan_tree
    from glass.planner.plan_builder import build_processing_plan
    from glass.wbpp_parameters import glass_option_overrides

    run = Path(request["output_dir"]) / "run"
    run.mkdir()
    if request["backend"] == "cuda" and not cuda_extension_available():
        raise GlassAPIError("cuda_unavailable", "CUDA requested but native CUDA is unavailable.")
    manifest = scan_tree(request["input_root"])
    write_json(run / "manifest.json", manifest)
    if manifest["warnings"]:
        raise GlassAPIError("invalid_input", "Some image headers could not be read; see manifest.json.")
    if manifest.get("skipped"):
        raise GlassAPIError("unsupported_input", "v1 does not yet bind source-DQ sidecars.")
    frames = manifest["frames"]
    if not frames:
        raise GlassAPIError("no_light_frames", "No FITS image frames found.")
    for frame in frames:
        if frame["file_format"] != "fits" or frame["frame_type"] == "unknown":
            raise GlassAPIError("unsupported_input", "v1 requires FITS with known IMAGETYP/FRAME headers.")
        header = fits.getheader(frame["path"])
        if header.get("NAXIS") != 2 or header.get("BAYERPAT"):
            raise GlassAPIError("unsupported_input", "v1 supports 2D monochrome images, not CFA/RGB.")
        if not frame.get("width") or not frame.get("height"):
            raise GlassAPIError("invalid_input", "Image dimensions are missing.")
    grouping_profile = request["options"].get("grouping_profile", "mono-fits-v1")
    wbpp_options = glass_option_overrides(
        request.get("wbpp_parameters", {}), grouping_profile=grouping_profile,
    )
    plan = build_processing_plan(
        manifest, run / "manifest.json",
        grouping_profile=grouping_profile,
        dark_exposure_tolerance_s=wbpp_options.get("dark_exposure_tolerance_s"),
        light_exposure_tolerance_s=wbpp_options.get("light_exposure_tolerance_s"),
    )
    write_json(run / "processing_plan.json", plan)
    if not plan.light_plans:
        raise GlassAPIError("plan_not_executable", "No executable light plan; see processing_plan.json.")
    lights = [frame for frame in frames if frame["frame_type"] == "light"]
    # Metadata groups split even a 0.1-degree sensor fluctuation. The delivery
    # boundary is one compatible integration set sharing calibration masters.
    signatures = {
        tuple(frame.get(key) for key in (
            "filter", "exposure_s", "gain", "offset", "binning_x", "binning_y",
            "width", "height", "camera",
        )) for frame in lights
    }
    calibration_sets = {
        (row.matching_bias_group, row.matching_dark_group, row.matching_flat_group)
        for row in plan.light_plans
    }
    if len(signatures) != 1 or len(calibration_sets) != 1 or not 2 <= len(lights) <= 512:
        raise GlassAPIError("unsupported_input", "v1 requires 2-512 compatible lights sharing calibration masters.")
    if not all(
        row.matching_bias_group and row.matching_dark_group and row.matching_flat_group
        for row in plan.light_plans
    ):
        raise GlassAPIError("missing_calibration", "v1 requires matching bias, dark and flat frames.")
    if not plan.executable:
        raise GlassAPIError("plan_not_executable", "See processing_plan.json for blocked frames.")
    options = request["options"]
    # Persist the chosen profile, not the planner's unrelated defaults. The
    # observed implementation and resolved values are recorded separately below.
    plan.calibration_plan.calibration_policy.flat_floor = 0.05
    plan.local_normalization_policy.enabled = options["local_normalization"]
    if request["backend"] == "cuda":
        plan.registration_policy.transform_model = "similarity"
    plan.integration_policy.rejection = options["rejection"]
    plan.integration_policy.weighting = "none"
    # A newly serialized plan labels its dataclass default as an explicit policy,
    # which prevents the historical resident auto guard from being applied.
    # Preserve the validated large-stack profile deliberately on both backends.
    if options["rejection"] == "winsorized_sigma" and len(lights) > 64:
        plan.integration_policy.rejection_max_fraction = 0.015
    write_json(run / "processing_plan.json", plan)
    args = [
        "run", "--plan", str(run / "processing_plan.json"), "--out", str(run),
        "--until-stage", "integration", "--backend", request["backend"],
        "--memory-mode", "resident" if request["backend"] == "cuda" else "tile",
        "--tile-size", str(options["tile_size"]),
        "--local-normalization", "on" if options["local_normalization"] else "off",
        "--integration-weighting", "none", "--integration-rejection", options["rejection"],
        "--flat-floor", "0.05",
    ]
    if request["backend"] == "cuda":
        args += [
            "--resident-registration", "auto",
            "--resident-warp-interpolation", "lanczos3", "--resident-output-maps", "audit",
            "--resident-local-normalization-mode", "grid_mean_std",
            "--resident-local-normalization-tile-size", "256",
        ]
        # Gate719 has only full-frame staging; Gate720 adds an explicit candidate.
        # Keep this interface usable on either source snapshot without that candidate.
        if hasattr(cli, "RESIDENT_NATIVE_STAGING_MODES"):
            args += ["--resident-native-staging-mode", "host_full_frame"]
    else:
        args += ["--registration-method", "star", "--warp-interpolation", "lanczos3"]
    for key in ("ram_budget_gb", "vram_budget_gb"):
        if key in options:
            args += ["--" + key.replace("_", "-"), str(options[key])]
    code = main(args)
    if code:
        state = _read_json(run / "run_state.json") if (run / "run_state.json").exists() else {}
        stage = state.get("failed_stage")
        raise GlassAPIError(
            "admission_blocked" if stage and "admission" in stage else "pipeline_failed",
            f"Engine returned {code}; stage={stage}; errors={state.get('errors', [])}",
        )
    # CPU run historically did not emit this audit automatically.
    if not (run / "pipeline_contract.json").exists():
        main(["pipeline-contract", "--run", str(run), "--out", str(run / "pipeline_contract.json")])
    from glass.execution import execution_manifest
    _atomic_json(run / "execution_manifest.json", execution_manifest(run))
    main(["report", "--run", str(run), "--out", str(run / "report.html")])


def main() -> int:
    request = _read_json(Path(sys.argv[1]))
    try:
        execute(request)
    except (Exception, SystemExit) as exc:
        traceback.print_exc()
        _atomic_json(Path(request["output_dir"]) / "engine_error.json", {
            "code": exc.code if isinstance(exc, GlassAPIError) else "pipeline_failed",
            "message": str(exc),
        })
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
