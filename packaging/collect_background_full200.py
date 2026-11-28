"""CPU collection after the queue owner's independent full200 execution."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    timing = read(args.root / 'evidence/timing.json')
    job = read(args.root / 'output/job.json')
    pin = read(args.root / 'plan/pin.json')
    result = job.get('result') or {}
    scheduler = result.get('scheduler') or {}
    cache = scheduler.get('cache') or {}
    native = cache.get('native') or {}
    cache_keys = ('gpu_live_bytes', 'gpu_workspace_bytes', 'gpu_producer_bytes',
        'gpu_pending_retirement_bytes', 'gpu_pending_workspace_bytes', 'gpu_failed_workspace_bytes',
        'ram_live_bytes', 'transient_live_bytes', 'queued_write_bytes', 'pinned_bytes')
    native_keys = ('live_tensors', 'live_device_bytes', 'live_events', 'leaked_device_bytes', 'pinned_bytes')
    closure = bool(cache.get('closed') and native.get('closed')
        and all(cache.get(k) == 0 for k in cache_keys) and all(native.get(k) == 0 for k in native_keys))
    decisions = {k: result.get(k, []) for k in ('included_source_ids', 'registration_failed_source_ids',
        'ln_failed_source_ids', 'measurement_failed_source_ids', 'frame_selection_rejected_source_ids')}
    accounted = set().union(*(set(v) for v in decisions.values()))
    manifest = read(args.root / 'input_manifest.json')
    light_ids = {r['source_id'] for r in manifest['files'] if r['frame_type'] == 'light'}
    checks = dict(process_succeeded=timing.get('status') == 'succeeded' and timing.get('returncode') == 0,
        job_succeeded=job.get('status') == 'succeeded', zero_closure=closure,
        input_population=pin['raw_population'] == dict(bias=20, dark=20, flat=20, light=200),
        native_matches=timing.get('actual_native_sha256') == pin['identity']['native']['sha256'],
        light_decisions_complete=accounted == light_ids and len(light_ids) == 200,
        final_products=bool(result.get('outputs') and result.get('drizzle_products')))
    summary = dict(status='passed_execution' if all(checks.values()) else 'failed', checks=checks,
        raw_population=pin['raw_population'], cli_entry_to_exit_s=timing.get('cli_entry_to_exit_seconds'),
        job_elapsed_s=job.get('elapsed_seconds'), precision=timing.get('actual_gpu_worker_precision'),
        decisions=decisions, scheduler=scheduler,
        official_comparison='pending; full20 bitwise gates do not prove full200 accuracy',
        timing_scope='background run; conditions and observer overhead recorded in evidence/timing.json')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(status=summary['status'], checks=checks,
                         cli_entry_to_exit_s=summary['cli_entry_to_exit_s'])))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
