"""Resolve customer configuration paths before entering the strict WBPP API."""
from pathlib import Path
import argparse
import json
import os


def load_request(request_path, input_root=None, output_dir=None):
    request_path = Path(request_path).resolve()
    request = json.loads(request_path.read_text(encoding="utf-8-sig"))
    processing = request.get("processing", {})
    raw_frames = processing.get("frames", []) if processing.get("mode") != "post_calibrated" else []
    for row in [*raw_frames, *processing.get("producer_manifests", []), *processing.get("master_inputs", {}).values()]:
        path = Path(row["path"]).expanduser()
        row["path"] = str((request_path.parent / path).resolve() if not path.is_absolute() else path.resolve())
    if "input_root" not in request:
        sources = processing.get("producer_manifests") or processing.get("frames")
        if sources:
            request["input_root"] = str(Path(sources[0]["path"]).parent)
    for key, override in (("input_root", input_root), ("output_dir", output_dir)):
        value = override if override is not None else request.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Specify {key} in the request or with its command-line option")
        path = Path(value).expanduser()
        # CLI paths belong to the caller; paths in a JSON belong to that JSON.
        base = Path.cwd() if override is not None else request_path.parent
        request[key] = str((base / path).resolve() if not path.is_absolute() else path.resolve())
    return request


def main():
    parser = argparse.ArgumentParser(description="Run WBPP using your input, output and parameter JSON.")
    parser.add_argument("--request", type=Path, default=Path(__file__).with_name("job.example.json"),
                        help="Parameter JSON; defaults to the example included in the package")
    parser.add_argument("--input", help="Raw FITS directory; overrides input_root in the JSON")
    parser.add_argument("--output", help="Fresh output directory on a local drive; overrides output_dir")
    parser.add_argument("--gpu", help="CUDA device index or UUID; omit to use the default device")
    args = parser.parse_args()
    request = load_request(args.request, args.input, args.output)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import _glass_wbpp_native as native
    observed=native.precision_summary()
    proof=Path(request["output_dir"]).parent/"compute_precision.json"
    proof.parent.mkdir(parents=True,exist_ok=True)
    proof.write_text(json.dumps({"requested":os.environ.get("GLASS_WBPP_PRECISION","all=fp64"),"actual":observed}),encoding="utf8")
    from glass.api import run_wbpp_independent_job
    result = run_wbpp_independent_job(request)
    print(json.dumps(result, ensure_ascii=True))
    if result.get("status") != "succeeded":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
