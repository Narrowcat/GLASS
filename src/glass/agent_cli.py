"""Machine-only local CLI: exactly one JSON object on stdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from glass.api import (
    API_VERSION, GlassAPIError, capabilities, inspect_job, request_schema, result_schema, run_job,
    audit_wbpp_steps, read_job_event_detail, wbpp_parameter_schema,
)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise GlassAPIError("invalid_arguments", message)


def main(argv: list[str] | None = None, *, controller_cancel: Path | None = None) -> int:
    parser = _Parser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("capabilities")
    schema = sub.add_parser("schema")
    schema.add_argument("--kind", choices=["request", "result"], default="request")
    run = sub.add_parser("run")
    run.add_argument("--request", required=True, help="UTF-8 JSON file, or - for stdin")
    status = sub.add_parser("status")
    status.add_argument("--out", required=True)
    event = sub.add_parser("job-event")
    event.add_argument("--out", required=True)
    event.add_argument("--event-id", required=True, type=int)
    wbpp_schema = sub.add_parser("wbpp-schema")
    wbpp_schema.add_argument("--target", choices=["wbpp", "glass"], default="wbpp")
    wbpp_parameters = sub.add_parser("wbpp-parameters")
    wbpp_parameters.add_argument("--request", required=True, help="Native parameter object file or -")
    wbpp_parameters.add_argument("--target", choices=["wbpp", "glass"], default="wbpp")
    wbpp_parameters.add_argument("--grouping-profile", choices=["mono-fits-v1", "wbpp-3.1.2"])
    audit = sub.add_parser("wbpp-audit")
    audit.add_argument("--run", required=True, help="Existing GLASS run directory")
    audit.add_argument("--log", action="append", required=True, help="WBPP logs, chronological order")
    sub.add_parser("wbpp-stage-schema")
    stage = sub.add_parser("wbpp-stage")
    stage.add_argument("--request", required=True, help="Numerical stage request file or -")
    workflow = sub.add_parser("wbpp-workflow")
    workflow.add_argument("--request", required=True, help="Workflow planning request file or -")
    sub.add_parser("wbpp-run-schema")
    wbpp_run = sub.add_parser("wbpp-run")
    wbpp_run.add_argument("--request", required=True, help="Native-assisted CUDA job request file or -")
    independent_schema = sub.add_parser("wbpp-independent-schema")
    independent_schema.add_argument("--kind", choices=["group", "batch"], default="group")
    preflight = sub.add_parser("wbpp-independent-preflight")
    preflight.add_argument("--request", required=True, help="Independent job request file or -")
    inventory = sub.add_parser("wbpp-independent-inventory")
    inventory.add_argument("--request", required=True, help="Editable frame-list request file or -")
    independent = sub.add_parser("wbpp-independent-run")
    independent.add_argument("--request", required=True, help="Independent job request file or -")
    cancel = sub.add_parser("wbpp-independent-cancel")
    cancel.add_argument("--out", required=True)
    cancel.add_argument("--job-id", required=True)
    decision = sub.add_parser("wbpp-independent-submit-decision")
    decision.add_argument("--out", required=True)
    decision.add_argument("--request", required=True, help="Selection JSON file or -")
    preview_ln = sub.add_parser("wbpp-independent-preview-ln")
    preview_ln.add_argument("--out", required=True)
    preview_ln.add_argument("--request", required=True, help="LocalNormalization source selection JSON file or -")
    products = sub.add_parser("wbpp-independent-products")
    products.add_argument("--out", required=True)
    products.add_argument("--group", help="Child ID in an independent batch")
    exports = products.add_mutually_exclusive_group()
    exports.add_argument("--export-fits", nargs="?", const="primary", metavar="PRODUCT")
    exports.add_argument("--export-final-fits", action="store_true",
                         help="Export all finished Light and calibration Masters")
    try:
        args = parser.parse_args(argv)
        if args.command == "wbpp-schema":
            result = wbpp_parameter_schema(target=args.target)
        elif args.command == "wbpp-parameters":
            from glass.wbpp_parameters import (
                build_wbpp_arguments, glass_option_overrides, validate_parameters,
            )
            raw = sys.stdin.read() if args.request == "-" else Path(args.request).read_text(encoding="utf-8-sig")
            params = validate_parameters(json.loads(raw), target=args.target,
                                         grouping_profile=args.grouping_profile)
            result = {"api_version": API_VERSION, "target": args.target,
                      "parameters": params, "executed": False, "wbpp_equivalence": "not_certified"}
            if args.target == "wbpp":
                result["runtime_arguments"] = build_wbpp_arguments(params)
            else:
                result["glass_option_overrides"] = glass_option_overrides(
                    params, grouping_profile=args.grouping_profile,
                )
        elif args.command == "wbpp-audit":
            result = audit_wbpp_steps(args.run, args.log)
        elif args.command == "wbpp-stage-schema":
            from glass.wbpp_stages import stage_schema
            result = stage_schema()
        elif args.command == "wbpp-run-schema":
            from glass.api import wbpp_job_schema
            result = wbpp_job_schema()
        elif args.command == "wbpp-run":
            from glass.api import run_wbpp_job
            raw = sys.stdin.read() if args.request == "-" else Path(args.request).read_text(encoding="utf-8-sig")
            result = run_wbpp_job(json.loads(raw))
        elif args.command == "wbpp-independent-schema":
            from glass.api import wbpp_independent_job_schema
            result = wbpp_independent_job_schema(kind=args.kind)
        elif args.command in {"wbpp-independent-run", "wbpp-independent-preflight", "wbpp-independent-inventory"}:
            from glass.api import inventory_wbpp_independent_frames, preflight_wbpp_independent_job, run_wbpp_independent_job
            raw = sys.stdin.read() if args.request == "-" else Path(args.request).read_text(encoding="utf-8-sig")
            operation = {"wbpp-independent-run": run_wbpp_independent_job,
                         "wbpp-independent-preflight": preflight_wbpp_independent_job,
                         "wbpp-independent-inventory": inventory_wbpp_independent_frames}[args.command]
            request = json.loads(raw)
            result = (operation(request, controller_cancel=controller_cancel)
                      if args.command == "wbpp-independent-run" and controller_cancel is not None else operation(request))
        elif args.command == "wbpp-independent-cancel":
            from glass.api import cancel_wbpp_independent_job
            result = cancel_wbpp_independent_job(args.out, args.job_id)
        elif args.command in ("wbpp-independent-submit-decision", "wbpp-independent-preview-ln"):
            from glass.wbpp_interactive import submit_decision, submit_ln_preview
            raw = sys.stdin.read() if args.request == "-" else Path(args.request).read_text(encoding="utf-8-sig")
            submit = submit_decision if args.command == "wbpp-independent-submit-decision" else submit_ln_preview
            result = submit(args.out, json.loads(raw))
        elif args.command == "wbpp-independent-products":
            from glass.api import wbpp_independent_job_products
            result = wbpp_independent_job_products(args.out, export_fits=args.export_fits,
                                                   export_final_fits=args.export_final_fits, group=args.group)
        elif args.command in {"wbpp-stage", "wbpp-workflow"}:
            from glass.api import plan_wbpp_workflow, run_wbpp_stage
            raw = sys.stdin.read() if args.request == "-" else Path(args.request).read_text(encoding="utf-8-sig")
            operation = run_wbpp_stage if args.command == "wbpp-stage" else plan_wbpp_workflow
            result = operation(json.loads(raw))
        elif args.command == "schema":
            result = result_schema() if args.kind == "result" else request_schema()
        elif args.command == "capabilities":
            result = capabilities()
        elif args.command == "status":
            result = inspect_job(args.out)
        elif args.command == "job-event":
            result = {"api_version": API_VERSION, "event_id": args.event_id,
                      "detail": read_job_event_detail(args.out, args.event_id)}
        else:
            text = sys.stdin.read() if args.request == "-" else Path(args.request).read_text(encoding="utf-8-sig")
            result = run_job(json.loads(text))
        status = result.get("status")
        exit_code = 0 if status in (None, "running", "succeeded", "planned") else 4 if status == "timed_out" else 3
    except (GlassAPIError, OSError, ValueError) as exc:
        result = {"api_version": API_VERSION, "status": "rejected", "error": {
            "code": getattr(exc, "code", "invalid_request"),
            "message": str(exc),
        }}
        exit_code = 2
    except KeyboardInterrupt:
        result = {"api_version": API_VERSION, "status": "cancelled", "error": {
            "code": "cancelled", "message": "Caller interrupted; engine stopped."
        }}
        exit_code = 130
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
