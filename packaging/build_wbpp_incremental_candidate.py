"""Rebuild only changed objects in isolated, pinned SM89/SM120 candidates.

This tool compiles/links only. It never imports a CUDA module or runs the GPU.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import time

from build_sm89_psf_candidate import words
from wbpp_test_owned_process import OwnedProcess


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reuse-cuda-build', type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    args.out.mkdir(parents=True, exist_ok=False)
    previous = Path('C:/gpuwbpp_package_adaptation/20261013_sm89_v1')
    pin = json.loads((previous/'build.json').read_text())
    changed = {'cpp/cuda/wbpp_linear_pattern_kernels.cu', 'cpp/cuda/wbpp_measurement_kernels.cu',
               'cpp/src/wbpp_device_tensor.cpp'}
    # Only new declarations are added to the public header: existing class
    # layout, constructor, transfer-info structure and symbols keep their ABI.
    affected_headers = {'cpp/include/wbpp_device_tensor.hpp', 'cpp/include/wbpp_device_arena_layout.hpp'}
    for name, digest in pin['source_hashes'].items():
        if name.replace('\\', '/') not in changed | affected_headers:
            assert sha(repo/name) == digest, name
    sources = {name: sha(repo/name) for name in changed | affected_headers}
    environment = subprocess.run(['cmd.exe', '/d', '/c',
        'C:/gpuwbpp_package_adaptation/20261013_v1/compiler_environment.cmd'],
        capture_output=True, check=True)
    for row in environment.stdout.decode('utf8', errors='replace').splitlines():
        if '=' in row:
            key, value = row.split('=', 1)
            if key:
                os.environ[key] = value
    report = dict(status='building', GPU_executed=False, source_root=str(repo),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
        source_hashes=sources, commands={}, binaries={})
    started = time.perf_counter()

    def execute(label, argv, timeout):
        report['commands'][label] = argv
        print(json.dumps(dict(step=label, log=str(args.out/(label+'.log')))), flush=True)
        (args.out/'build.json').write_text(json.dumps(report, indent=2)+'\n')
        with (args.out/(label+'.log')).open('xb') as log:
            child = OwnedProcess(argv, str(args.out), log, log)
            try:
                assert child.process.wait(timeout=timeout) == 0, label
            except BaseException:
                child.terminate()
                raise
            finally:
                child.close()

    try:
        replacements = {}
        for name in sorted(changed):
            obj = args.out/(Path(name).name+'.obj')
            if args.reuse_cuda_build and name.endswith('.cu'):
                old = json.loads((args.reuse_cuda_build/'build.json').read_text())
                assert old['status'] == 'built_GPU_unvalidated'
                assert old['source_hashes'][name] == sources[name], name
                obj = args.reuse_cuda_build/(Path(name).name+'.obj')
                assert obj.is_file()
                report.setdefault('reused_cuda_objects', {})[str(obj)] = sha(obj)
                replacements[obj.name] = obj
                continue
            if name.endswith('.cu'):
                command = list(pin['psf_sm89_compile'])
                command[command.index('-c')+1] = str(repo/name)
                command[command.index('-o')+1] = str(obj)
                command = [v for v in command if not v.startswith('--generate-code=')]
                command += ['--generate-code=arch=compute_89,code=[sm_89]',
                            '--generate-code=arch=compute_120,code=[sm_120,compute_120]']
            else:
                ninja = Path('C:/gpuwbpp_package_adaptation/20261013_v1/build/build.ninja').read_text()
                target = 'build CMakeFiles\\_glass_wbpp_native.dir\\'+name.replace('/', '\\')+'.obj:'
                block = ninja.split(target, 1)[1].split('\n\n', 1)[0]
                fields = {row.strip().split(' = ', 1)[0]: row.strip().split(' = ', 1)[1]
                          for row in block.splitlines() if ' = ' in row}
                command = ['C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/cl.exe',
                           '/nologo', '/TP', *words(fields['DEFINES']), *words(fields['FLAGS']),
                           *words(fields['INCLUDES']), '/Fo'+str(obj), '/c', str(repo/name)]
            execute(Path(name).stem, command, 600)
            replacements[obj.name] = obj
        links = dict(sm89=list(pin['link']))
        pro = Path('C:/claude_fp_research/icsync/native_v3')
        response = [arg for row in (pro/'link.rsp').read_text().splitlines() for arg in words(row)]
        links['sm120'] = [pin['link'][0], *response]
        untouched = {}
        for arch, command in links.items():
            target = args.out/arch/'_glass_wbpp_native.cp312-win_amd64.pyd'
            target.parent.mkdir()
            patched = [command[0]]
            for arg in command[1:]:
                lower = arg.lower()
                if lower.startswith('/out:'):
                    arg = '/OUT:'+str(target)
                elif lower.startswith('/implib:'):
                    arg = '/IMPLIB:'+str(target.with_suffix('.lib'))
                elif lower.startswith('/pdb:'):
                    arg = '/PDB:'+str(target.with_suffix('.pdb'))
                elif lower.endswith('.obj'):
                    path = Path(arg)
                    if path.name in replacements:
                        arg = str(replacements[path.name])
                    else:
                        untouched[str(path)] = sha(path)
                patched.append(arg)
            execute('link_'+arch, patched, 120)
            report['binaries'][arch] = dict(path=str(target), sha256=sha(target), bytes=target.stat().st_size)
        for path, digest in untouched.items():
            assert sha(path) == digest, path
        for name, digest in sources.items():
            assert sha(repo/name) == digest, name
        report.update(status='built_GPU_unvalidated', unchanged_object_hashes=untouched)
    except BaseException as error:
        report.update(status='failed', error=dict(type=type(error).__name__, message=str(error)))
        raise
    finally:
        report['elapsed_s'] = time.perf_counter()-started
        (args.out/'build.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report['binaries']))


if __name__ == '__main__':
    main()
