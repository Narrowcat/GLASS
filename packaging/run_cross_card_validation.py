"""Run installed GPU validation on one explicitly selected remote card only."""
from pathlib import Path
import argparse
import hashlib
import json
import importlib.util
import os
import subprocess


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--package',type=Path,required=True)
    parser.add_argument('--fixture',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--gpu-uuid',required=True)
    parser.add_argument('--expected-name',required=True)
    args=parser.parse_args()
    assert args.gpu_uuid.startswith('GPU-')
    package=args.package.resolve();fixture=args.fixture.resolve();output=args.out.resolve()
    # All paths belong to the dedicated test root on the inventory-proven SSD.
    assert all(str(p).upper().startswith('P:\\GPUWBPP-TESTS\\20261013_V1\\') for p in (package,fixture,output))
    script="""$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue';
$disk=Get-Disk -Number (Get-Partition -DriveLetter P).DiskNumber;
$physical=Get-PhysicalDisk | Where-Object FriendlyName -eq $disk.FriendlyName;
if ($disk.BusType -ne 'NVMe' -or $physical.MediaType -ne 'SSD') {throw 'SSD test storage is not verified'};
[ordered]@{disk=$disk.FriendlyName;type=$physical.MediaType.ToString();free_bytes=(Get-Volume -DriveLetter P).SizeRemaining} | ConvertTo-Json"""
    import base64
    disk=subprocess.run(['powershell','-NoProfile','-EncodedCommand',base64.b64encode(script.encode('utf-16le')).decode()],
                        capture_output=True,text=True,check=True,timeout=30)
    disk_info=json.loads(disk.stdout)
    assert disk_info['free_bytes']>=16*1024**3+2*1024**3
    manifest=json.loads((package/'candidate_manifest.json').read_text())
    for relative,item in manifest['files'].items():
        file=package/relative
        assert file.is_relative_to(package) and file.stat().st_size==item['bytes'] and sha(file)==item['sha256'],relative
    input_manifest=json.loads((fixture/'manifest.json').read_text())
    for item in input_manifest['files']:
        file=fixture/item['crop_relative_path'];assert file.is_relative_to(fixture) and sha(file)==item['crop_sha256']
    output.mkdir(parents=True,exist_ok=False)
    request=json.loads((fixture/'request.template.json').read_text())
    request['input_root']=str(fixture/'input');request['output_dir']=str(output/'raw_job')
    request['options']['timeout_seconds']=180
    request_file=output/'request.json';request_file.write_text(json.dumps(request,indent=2)+'\n',encoding='utf8')
    env={k:v for k,v in os.environ.items()
         if not k.startswith(('GLASS_','PYTHONHOME','PYTHONPATH','CUDA_PATH','CUDA_HOME'))}
    env['CUDA_VISIBLE_DEVICES']=args.gpu_uuid
    env['TEMP']=env['TMP']=str(output/'temp');(output/'temp').mkdir()
    env['PYTHONUTF8']='1'
    python=package/'runtime/python.exe'
    identity="""import json,sys
import glass_cuda
import _glass_wbpp_native as wbpp
devices=glass_cuda.list_devices()
assert len(devices)==1,devices
assert devices[0]['name']==sys.argv[1],devices
assert wbpp.cuda_compute_stream_mode=='per_thread'
assert all(s.endswith('=fp64') for s in wbpp.precision_summary().split(','))
print(json.dumps(dict(devices=devices,precision=wbpp.precision_summary(),PTDS=True)))
"""
    probe=subprocess.run([str(python),'-I','-B','-c',identity,args.expected_name],env=env,cwd=output,
                         capture_output=True,text=True,check=True,timeout=30)
    (output/'device_identity.json').write_text(probe.stdout,encoding='utf8')
    helper=Path(__file__).with_name('validate_agent_release.py')
    wheels=[str(package/'wheelhouse'/name) for name in manifest['validated_wheels']
            if name.startswith(('glass_stack-','glass_cuda_native-'))]
    assert len(wheels)==2
    command=[str(python),'-I','-B',str(helper),'--python',str(python),'--out',str(output/'installed_validation'),
             '--expected-version','0.2.0a4','--require-wbpp-cuda','--require-independent-cuda',
             '--independent-request',str(request_file)]
    for wheel in wheels:command.extend(['--wheel',wheel])
    guard_file=Path(__file__).with_name('wbpp_test_owned_process.py')
    spec=importlib.util.spec_from_file_location('wbpp_test_owned_process',guard_file)
    guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
    for key in list(os.environ):
        if key.startswith(('GLASS_','PYTHONHOME','PYTHONPATH','CUDA_PATH','CUDA_HOME')):
            os.environ.pop(key,None)
    os.environ.update(env)
    returncode=None;failure=None;child=None
    with (output/'stdout.log').open('xb') as stdout,(output/'stderr.log').open('xb') as stderr:
        try:
            child=guard.OwnedProcess(command,str(output),stdout,stderr)
            returncode=child.process.wait(timeout=300)
        except BaseException as error:
            failure=dict(type=type(error).__name__,message=str(error))
            if child is not None:
                child.terminate()
        finally:
            if child is not None:
                child.close()
    closure=None
    if returncode==0 and failure is None:
        validation=json.loads((output/'installed_validation/validation.json').read_text(encoding='utf8'))
        cache=validation['wbpp_independent_job']['result']['scheduler']['cache']
        native=cache['native']
        cache_keys=('gpu_live_bytes','gpu_workspace_bytes','gpu_producer_bytes','gpu_pending_retirement_bytes',
                    'gpu_pending_workspace_bytes','gpu_failed_workspace_bytes','ram_live_bytes',
                    'transient_live_bytes','queued_write_bytes','pinned_bytes')
        native_keys=('live_tensors','live_device_bytes','live_events','leaked_device_bytes','pinned_bytes')
        closure=dict(cache={k:cache[k] for k in cache_keys},native={k:native[k] for k in native_keys},
                     cache_closed=cache['closed'],native_closed=native['closed'])
        if not all(v==0 for v in closure['cache'].values()) or not all(v==0 for v in closure['native'].values()) or not closure['cache_closed'] or not closure['native_closed']:
            failure=dict(type='ResourceClosureFailure',message='Successful job did not close all resource charges')
    report=dict(status='passed' if returncode==0 and failure is None else 'failed',returncode=returncode,error=failure,
        gpu_uuid=args.gpu_uuid,expected_name=args.expected_name,storage=disk_info,
        device_identity=json.loads(probe.stdout),package_manifest_sha256=sha(package/'candidate_manifest.json'),
        resource_closure=closure,
        fixture_manifest_sha256=sha(fixture/'manifest.json'),request_sha256=sha(request_file),
        scope='Installed offline CUDA/API smoke and complete center1024 original35raw crop. No full-resolution timing or official science accuracy claim.')
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report))
    assert report['status']=='passed','Validation failed; preserve all logs/arrays'


if __name__=='__main__':
    main()
