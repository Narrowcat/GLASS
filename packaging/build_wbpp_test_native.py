"""Build isolated SM89/SM120 packaging candidates; never execute CUDA."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    args.out.mkdir(parents=True, exist_ok=False)
    original = Path('C:/Users/ljs/WORK/astro/gpuwbpp')
    baseline_path = Path('C:/wbpp195_benchmark_20261008/official20_algorithm_v1/operator_parity_v1/precision_combined_exp_s9_v2_build.json')
    baseline = json.loads(baseline_path.read_text(encoding='utf8'))
    for name, digest in baseline['source_hashes'].items():
        assert sha(repo/name) == digest, name
    installed = original/'src/_glass_wbpp_native.cp312-win_amd64.pyd'
    installed_sha = sha(installed)
    assert installed_sha == '3a8cc9796e8d67ab4de2d1140c713604c8abd71aba7cc13805810b5ba04b6135'
    assert sha(baseline['binary_path']) == baseline['binary_sha256']
    config = list(baseline['configure'])
    config[config.index('-S')+1] = str(repo)
    config[config.index('-B')+1] = str(args.out/'build')
    config = ['-DCMAKE_CUDA_ARCHITECTURES=89-real;120-real;120-virtual' if x.startswith('-DCMAKE_CUDA_ARCHITECTURES=')
              else '-DGLASS_BUILD_PYTHON_CUDA=ON' if x=='-DGLASS_BUILD_PYTHON_CUDA=OFF' else x for x in config]
    config.append('-DCMAKE_CUDA_FLAGS=--threads=1')
    vcvars = Path('C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat')
    command = args.out/'compiler_environment.cmd'
    command.write_text('@echo off\ncall "'+str(vcvars)+'" >nul\nif errorlevel 1 exit /b 1\nset\n', encoding='utf8')
    environment = subprocess.run(['cmd.exe','/d','/c',str(command)],capture_output=True,check=True)
    env = dict(os.environ)
    for line in environment.stdout.decode('utf8',errors='replace').splitlines():
        if '=' in line:
            key,value = line.split('=',1)
            if key:
                env[key] = value
    report = dict(status='building', GPU_executed=False,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
        source_root=str(repo),baseline_build_pin=str(baseline_path),
        architectures=['sm_89','sm_120','compute_120'],
        baseline_cpp_source_hashes=baseline['source_hashes'],
        original_installed_sha256=installed_sha,
        scope='Same validated arithmetic source, PTDS, strict FP64 flags; architecture/runtime packaging candidate, not numerical acceptance')
    started = time.perf_counter()
    try:
        for label,argv in [('configure',config),('compile',[config[0],'--build',str(args.out/'build'),
                               '--target','_glass_wbpp_native','_glass_cuda_native','--parallel','2'])]:
            report[label] = argv
            print(json.dumps(dict(step=label,log=str(args.out/(label+'.log')))),flush=True)
            (args.out/'build.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
            with (args.out/(label+'.log')).open('xb') as stream:
                result = subprocess.run(argv,env=env,cwd=args.out,stdout=stream,stderr=subprocess.STDOUT,timeout=2400)
            report[label+'_returncode'] = result.returncode
            assert result.returncode == 0, label+' failed; inspect log'
        binaries = args.out/'native';binaries.mkdir()
        import shutil
        report['binaries'] = {}
        for name in ('_glass_cuda_native','_glass_wbpp_native'):
            sources = list((repo/'src').glob(name+'.cp312-win_amd64.pyd'))
            assert len(sources)==1
            target = binaries/sources[0].name
            shutil.copy2(sources[0],target)
            report['binaries'][name] = dict(path=str(target),sha256=sha(target),bytes=target.stat().st_size)
        for name, digest in baseline['source_hashes'].items():
            assert sha(repo/name)==digest, name
        assert sha(installed)==installed_sha and sha(baseline['binary_path'])==baseline['binary_sha256']
        report['status']='built_GPU_unvalidated'
    except BaseException as error:
        report.update(status='failed',error=dict(type=type(error).__name__,message=str(error)))
        raise
    finally:
        report['elapsed_s']=time.perf_counter()-started
        (args.out/'build.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status=report['status'],out=str(args.out),elapsed_s=report['elapsed_s'])))


if __name__=='__main__':
    main()
