"""Assemble a fresh offline CPython runtime for local cross-card validation.

Candidate only: CUDA tests run on the designated remote GPUs, never in this
builder. A successful build does not promote a science or precision profile.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from assemble_agent_bundle import wheel_inventory


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--build-pin',type=Path,required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    build = json.loads(args.build_pin.read_text(encoding='utf8'))
    assert build['status']=='built_GPU_unvalidated'
    inventory = wheel_inventory(args.artifacts,'0.2.0a4',require_independent_cuda=True)
    core = next(r for r in inventory if r['name']=='glass-stack')
    native = next(r for r in inventory if r['name']=='glass-cuda-native')
    with zipfile.ZipFile(core['path']) as archive:
        for file in (repo/'src/glass').rglob('*'):
            if file.suffix in ('.py','.js') and '__pycache__' not in file.parts:
                assert archive.read(file.relative_to(repo/'src').as_posix())==file.read_bytes(),str(file)
        assert archive.read('glass_cuda.py')==(repo/'src/glass_cuda.py').read_bytes()
    with zipfile.ZipFile(native['path']) as archive:
        for item in build['binaries'].values():
            file = Path(item['path'])
            assert sha(file)==item['sha256']
            assert hashlib.sha256(archive.read(file.name)).hexdigest()==item['sha256']
    archive_path = Path(str(args.out)+'.zip')
    assert not args.out.exists() and not archive_path.exists()
    args.out.mkdir(parents=True)
    evidence = args.out.with_name(args.out.name + '_build_evidence')
    evidence.mkdir(exist_ok=False)
    shutil.copy2(args.build_pin,evidence/'native_build_original.json')
    runtime = args.out/'runtime';runtime.mkdir()
    base = Path(sys.base_prefix)
    assert sys.version_info[:2]==(3,12) and (base/'python.exe').is_file()
    # Copy only CPython itself. Site packages, user files and system toolkit
    # directories cannot enter the runtime through a recursive home copy.
    for name in ('python.exe','pythonw.exe','python312.dll','python3.dll',
                 'vcruntime140.dll','vcruntime140_1.dll','LICENSE.txt'):
        shutil.copy2(base/name,runtime/name)
    ignore = shutil.ignore_patterns('site-packages','__pycache__','*.pyc','test','tests')
    shutil.copytree(base/'Lib',runtime/'Lib',ignore=ignore)
    shutil.copytree(base/'DLLs',runtime/'DLLs',ignore=ignore)
    wheelhouse = args.out/'wheelhouse';wheelhouse.mkdir()
    requirements=[]
    for item in sorted(inventory,key=lambda r:r['name']):
        shutil.copy2(item['path'],wheelhouse/item['path'].name)
        requirements.append(f"{item['name']}=={item['version']} --hash=sha256:{item['sha256']}")
    lock = args.out/'requirements.lock'
    lock.write_text('\n'.join(requirements)+'\n',encoding='utf8')
    python = runtime/'python.exe'
    env=dict(os.environ)
    for key in list(env):
        if key.startswith(('PYTHON','GLASS_','CUDA_')):
            env.pop(key,None)
    # Ensure wheel installation cannot borrow the source checkout via PATH.
    env['PATH']=str(runtime)+';'+str(Path(os.environ['SystemRoot'])/'System32')
    env['TEMP']=env['TMP']=str(args.out/'temp');(args.out/'temp').mkdir()
    for label,argv in (
        ('ensurepip',[str(python),'-I','-B','-m','ensurepip','--default-pip']),
        ('offline_install',[str(python),'-I','-B','-m','pip','install','--no-index','--require-hashes',
                            '--find-links',str(wheelhouse),'-r',str(lock)]),
        ('dependency_check',[str(python),'-I','-B','-m','pip','check']),
        ('schema',[str(python),'-I','-B','-m','glass.agent_cli','wbpp-independent-schema'])):
        with (evidence/(label+'.log')).open('xb') as stream:
            result=subprocess.run(argv,cwd=args.out,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=180)
        assert result.returncode==0,label+' failed; preserve log'
    check = """import json,sys,sysconfig,importlib.metadata as m
from pathlib import Path
import glass,glass_cuda
root=Path(sys.argv[1]).resolve()
assert Path(sys.executable).resolve().is_relative_to(root)
assert Path(glass.__file__).resolve().is_relative_to(root)
assert Path(glass_cuda.__file__).resolve().is_relative_to(root)
assert m.version('glass-stack')==m.version('glass-cuda-native')=='0.2.0a4'
assert '_glass_cuda_native' not in sys.modules and '_glass_wbpp_native' not in sys.modules
print(json.dumps(dict(status='passed',python=sys.version,source_root=Path(glass.__file__).parent.relative_to(root).as_posix(),GPU_executed=False)))
"""
    isolated=subprocess.run([str(python),'-I','-B','-c',check,str(args.out)],cwd=args.out,env=env,
                            capture_output=True,text=True,check=True,timeout=30)
    (args.out/'cpu_install_validation.json').write_text(isolated.stdout,encoding='utf8')
    (args.out/'glass-agent.cmd').write_text('@echo off\r\nsetlocal\r\nset PYTHONNOUSERSITE=1\r\n'
        'set PYTHONHOME=\r\nset PYTHONPATH=\r\nset PYTHONUSERBASE=\r\n'
        'set TEMP=%~dp0temp\r\nset TMP=%~dp0temp\r\n'
        '"%~dp0runtime\\python.exe" -I -B -m glass.agent_cli %*\r\nexit /b %errorlevel%\r\n',encoding='ascii')
    shutil.copy2(repo/'packaging/portable_wbpp.py',args.out/'run-wbpp.py')
    shutil.copy2(repo/'packaging/wbpp_portable_request.example.json',args.out/'job.example.json')
    (args.out/'run-wbpp.cmd').write_text('@echo off\r\nsetlocal\r\n'
        'set PYTHONHOME=\r\nset PYTHONPATH=\r\nset PYTHONUSERBASE=\r\n'
        'set TEMP=%~dp0temp\r\nset TMP=%~dp0temp\r\n'
        '"%~dp0runtime\\python.exe" -I -B "%~dp0run-wbpp.py" %*\r\nexit /b %errorlevel%\r\n',encoding='ascii')
    portable_pin=dict(status=build['status'],source_commit=build['source_commit'],architectures=build['architectures'],
        binaries={name:dict(file=Path(item['path']).name,sha256=item['sha256'],bytes=item['bytes'])
                  for name,item in build['binaries'].items()})
    (args.out/'native_build.json').write_text(json.dumps(portable_pin,indent=2)+'\n',encoding='utf8')
    (args.out/'README.txt').write_text('GPUWBPP local Windows validation candidate\n'
        'Unpack onto an SSD. CPython 3.12 and locked dependencies are included.\n'
        'Run: run-wbpp.cmd --input "your raw directory" --output "your new output directory"\n'
        'The included job.example.json uses the validated full20+5 benchmark parameters. Edit it for your data,\n'
        'or pass --request "your-job.json" to choose your own parameter JSON.\n'
        'Paths inside the JSON may be relative to that JSON. CLI paths are relative to your current directory.\n'
        'The package, input and output may use different local SSD drives. No developer directory is required.\n'
        'Use --gpu 0 or --gpu 1 to select a GPU; omit it for the default device.\n'
        'Use glass-agent.cmd wbpp-independent-schema to inspect the request parameters.\n'
        'Native package architecture scope: '+', '.join(build['architectures'])+'. Remote validation is required.\n'
        'Native arithmetic defaults to FP64. Experimental precision tiers are not selected here.\n'
        'Input, output and cache directories must be on the selected SSD. Use a fresh output directory.\n'
        'This candidate is not an externally published release or a certified WBPP equivalent.\n',encoding='utf8')
    files={f.relative_to(args.out).as_posix():dict(bytes=f.stat().st_size,sha256=sha(f))
           for f in args.out.rglob('*') if f.is_file()}
    manifest=dict(status='CPU_installed_remote_GPU_validation_pending',GPU_executed=False,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
        native_build_source_commit=build['source_commit'],architectures=build['architectures'],
        validated_wheels={r['path'].name:r['sha256'] for r in inventory},files=files)
    (args.out/'candidate_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    with zipfile.ZipFile(archive_path,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        for f in args.out.rglob('*'):
            if f.is_file():
                archive.write(f,f.relative_to(args.out.parent).as_posix())
    print(json.dumps(dict(status=manifest['status'],archive=str(archive_path),
                         sha256=sha(archive_path),bytes=archive_path.stat().st_size,GPU_executed=False)))


if __name__=='__main__':
    main()
