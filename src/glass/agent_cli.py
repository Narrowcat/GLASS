"""Machine-only local CLI: exactly one JSON object on stdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from glass.api import (
    API_VERSION, GlassAPIError, capabilities, inspect_job, request_schema, result_schema, run_job,
    audit_wbpp_steps, wbpp_parameter_schema,
)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise GlassAPIError("invalid_arguments", message)


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("capabilities")
    schema = sub.add_parser("schema")
    schema.add_argument("--kind", choices=["request", "result"], default="request")
    run = sub.add_parser("run")
    run.add_argument("--request", required=True, help="UTF-8 JSON file, or - for stdin")
    status = sub.add_parser("status")
    status.add_argument("--out", required=True)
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
    sub.add_parser("wbpp-independent-schema")
    independent = sub.add_parser("wbpp-independent-run")
    independent.add_argument("--request", required=True, help="Experimental independent CUDA raw request file or -")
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
            result = wbpp_independent_job_schema()
        elif args.command == "wbpp-independent-run":
            from glass.api import run_wbpp_independent_job
            raw = sys.stdin.read() if args.request == "-" else Path(args.request).read_text(encoding="utf-8-sig")
            result = run_wbpp_independent_job(json.loads(raw))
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
