"""Freeze the accepted full20 implementation for one newly authorized full200.

CPU preparation only; the PRO6000 queue owner executes run_normal.py later.
Small-memory adaptation remains separate from this accepted implementation.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import shutil
import subprocess


BASE = Path('C:/claude_fp_research/gpu_queue/runs/20261013_084523z_claude_tier_i1_icsync_v3')
LABEL = 'fpv_tier_i1_icsync_v3_20261013_084523z'
MANIFEST = Path('C:/claude_fp_research/official200/input_manifest.json')
TEMPLATE = Path('C:/wbpp195_benchmark_20261008/full200_v1/request.normalized.json')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def item(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--psf-overlay', type=Path)
    args = parser.parse_args()
    root = args.out.resolve()
    assert not root.exists()
    old = BASE / (LABEL + '_plan')
    old_pin = read(old / 'pin.json')
    identity = old_pin['identity']
    for entry in [identity['python'], identity['native'], identity['cuda_transport'],
                  *identity['python_modules'].values(), *old_pin['helpers'].values()]:
        assert sha(entry['path']) == entry['sha256'], entry['path']
    assert identity['native']['sha256'] == 'ea0a6c4dcaa2687238d1a98f6c2f0922f2146f6f40b15ef218dbc8eede59fa11'
    freeze = read(MANIFEST.parent / 'freeze.json')
    assert sha(MANIFEST) == freeze['files']['input_manifest.json']
    manifest = read(MANIFEST)
    assert manifest['counts'] == dict(bias=20, dark=20, flat=20, light=200)
    assert len(manifest['files']) == 260
    raw_root = Path(manifest['input_root']).resolve()
    for row in manifest['files']:
        path = Path(row['path']).resolve()
        assert path.is_relative_to(raw_root)
        st = path.stat()
        assert st.st_size == row['bytes'] and st.st_mtime_ns == row['mtime_ns']
        assert sha(path) == row['sha256'], str(path)
    # Checkpoint-final retains all science; generous spill allowance remains
    # distinct from existing inputs, which actual disk free already excludes.
    disk = dict(required_bytes=128 * 1024**3, formal_outputs_allowance_bytes=32 * 1024**3,
                spill_allowance_bytes=80 * 1024**3, reserve_bytes=16 * 1024**3,
                scope='background acceptance, final checkpoint policy, conservative allowance')
    assert shutil.disk_usage(root.parent).free >= disk['required_bytes']
    root.mkdir()
    shutil.copyfile(MANIFEST, root / 'input_manifest.json')
    source = root / 'source' / 'src'
    shutil.copytree(identity['source_root'], source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    psf_overlay = None
    if args.psf_overlay:
        target = source / 'glass/engine/wbpp_psf.py'
        original = item(target)
        text = target.read_text(encoding='utf-8')
        candidate = args.psf_overlay.read_text(encoding='utf-8')
        # Require the precise reviewed two-site change, not an unrestricted
        # source overlay: ignore only the detector scratch-growth capacity and
        # preserve each row's own configuration in its returned audit.
        guard = '        if configs and cfg != configs[0]:'
        assert text.count(guard) == 1
        replacement = ('        # Detection can automatically enlarge this per-frame transport/scratch\n'
            '        # capacity. It is not consumed by the PSF fitter; retain all actual\n'
            '        # scientific controls and each frame\'s capacity in its own audit.\n'
            '        if configs and any(cfg[k] != configs[0][k] for k in cfg if k != "max_candidate_pixels"):')
        expected = text.replace(guard, replacement)
        finish = ('    packet["results"] = [_finish_sa_result(dict(r), cfg, centroid_tolerance, device_input=True,\n'
                  '        shared_workspace=True) for r in packet["results"]]')
        assert expected.count(finish) == 1
        expected = expected.replace(finish,
            '    packet["results"] = [_finish_sa_result(dict(r), options, centroid_tolerance, device_input=True,\n'
            '        shared_workspace=True) for r, options in zip(packet["results"], configs, strict=True)]')
        assert candidate == expected, 'Unexpected changes beyond the reviewed PSF capacity guard'
        target.write_text(candidate, encoding='utf-8')
        psf_overlay = dict(original=original, overlay=item(args.psf_overlay),
            native_unchanged=True, reason='Per-frame detector scratch growth is not a PSF scientific control')
    plan = root / 'plan'
    shutil.copytree(old, plan, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    request = read(TEMPLATE)
    request['output_dir'] = str(root / 'output')
    # Freeze the accepted scheduler/persistence policy, not the old full200
    # all-checkpoint writer. Parameters, templates and frame population stay.
    request['options'] = {**read(old / 'request.json')['options'], 'timeout_seconds': 3600}
    write(plan / 'request.json', request)
    write(plan / 'input_data.json', dict(input_root=str(raw_root), files=manifest['files'],
          counts=manifest['counts'], source='260 original full200 raw files, no processed inputs',
          forced_outcomes=False, forced_references=False))
    (plan / 'prepare.py').write_text(
        'import hashlib,json\nfrom pathlib import Path\nP=Path(__file__).resolve().parent\n'
        f'R=Path({str(root)!r})\n'
        'def read(p): return json.loads(p.read_text(encoding="utf-8-sig"))\n'
        'def sha(p):\n h=hashlib.sha256()\n with p.open("rb") as f:\n'
        '  for b in iter(lambda:f.read(1024**2),b""): h.update(b)\n return h.hexdigest()\n'
        'def write(p,d): p.write_text(json.dumps(d,indent=2)+"\\n",encoding="utf-8")\n', encoding='utf-8')
    runner = (plan / 'run_normal.py').read_text(encoding='utf-8')
    runner = runner.replace(str(BASE / (LABEL + '_evidence')).replace('\\', '\\\\'),
                            str(root / 'evidence').replace('\\', '\\\\'))
    assert runner.count("contract['light_count']==20") == 1
    runner = runner.replace("contract['light_count']==20", "contract['light_count']==200")
    (plan / 'run_normal.py').write_text(runner, encoding='utf-8')
    probe = (plan / 'probe_worker.py').read_text(encoding='utf-8')
    probe = probe.replace(str(BASE / LABEL).replace('\\', '\\\\'),
                          str(root / 'output').replace('\\', '\\\\'))
    (plan / 'probe_worker.py').write_text(probe, encoding='utf-8')
    pin = copy.deepcopy(old_pin)
    pin.update(run_name=root.name, fixture_manifest_sha256=sha(root / 'input_manifest.json'),
               request_sha256=sha(plan / 'request.json'), input_data_sha256=sha(plan / 'input_data.json'),
               source_label='Accepted full20 S10 + IC implementation, newly authorized full200')
    identity = pin['identity']
    identity['source_root'] = str(source)
    for key in ('native', 'cuda_transport'):
        identity[key] = item(source / Path(identity[key]['path']).name)
    identity['python_modules'] = {p.relative_to(source / 'glass').as_posix(): item(p)
                                for p in sorted((source / 'glass').rglob('*.py'))}
    pin['helpers'] = {p.relative_to(plan).as_posix(): item(p) for p in plan.rglob('*.py')}
    pin['source_identity_sha256'] = hashlib.sha256(json.dumps(identity, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()
    pin['raw_population'] = manifest['counts']
    if psf_overlay:
        pin['psf_detector_capacity_fix'] = psf_overlay
    pin['scope'] = 'Independent raw-input execution; official200 accuracy/timing comparison remains pending'
    write(plan / 'pin.json', pin)
    write(plan / 'disk_plan.json', disk)
    preflight = subprocess.run([identity['python']['path'], '-B', str(plan / 'run_normal.py')],
                              capture_output=True, cwd=plan, timeout=120)
    (root / 'preflight.stdout').write_bytes(preflight.stdout)
    (root / 'preflight.stderr').write_bytes(preflight.stderr)
    assert preflight.returncode == 0, preflight.stderr.decode(errors='replace')
    assert not (root / 'output').exists() and not (root / 'evidence').exists()
    write(root / 'preparation.json', dict(status='CPU_preflight_passed_GPU_not_started',
          counts=manifest['counts'], raw_bytes=sum(r['bytes'] for r in manifest['files']),
          native_sha256=identity['native']['sha256'], request_sha256=pin['request_sha256'],
          command=[identity['python']['path'], '-B', str(plan / 'run_normal.py'), '--execute']))
    print(json.dumps(read(root / 'preparation.json')))


if __name__ == '__main__':
    main()
