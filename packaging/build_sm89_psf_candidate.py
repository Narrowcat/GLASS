"""Finish an SM89 candidate using completed objects and an SM89-only PSF.

The combined build exceeded its deadline compiling the Blackwell PSF. Reuse
only completed, hash-pinned objects, compile the identical PSF source for SM89,
and label the whole WBPP binary SM89-only. Never execute CUDA here.
"""
from pathlib import Path
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
import subprocess
import time
from wbpp_test_owned_process import OwnedProcess


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def words(text):
    function=ctypes.windll.shell32.CommandLineToArgvW
    function.argtypes=[wintypes.LPCWSTR,ctypes.POINTER(ctypes.c_int)]
    function.restype=ctypes.POINTER(wintypes.LPWSTR)
    count=ctypes.c_int();values=function('dummy '+text,ctypes.byref(count))
    if not values:raise ctypes.WinError()
    try:return [values[i] for i in range(1,count.value)]
    finally:
        free=ctypes.windll.kernel32.LocalFree
        free.argtypes=[ctypes.c_void_p];free.restype=ctypes.c_void_p;free(values)


def main():
    repo=Path(__file__).resolve().parents[1]
    previous=Path('C:/gpuwbpp_package_adaptation/20261013_v1')
    out=Path('C:/gpuwbpp_package_adaptation/20261013_sm89_v1');out.mkdir(exist_ok=False)
    pin=json.loads((previous/'build.json').read_text())
    assert pin['status']=='failed' and pin['error']['type']=='TimeoutExpired'
    for name,digest in pin['baseline_cpp_source_hashes'].items():assert sha(repo/name)==digest,name
    ninja=(previous/'build/build.ninja').read_text()
    relative=r'CMakeFiles\_glass_wbpp_native.dir\cpp\cuda\wbpp_psf_kernels.cu.obj'
    block=ninja.split('build '+relative+':',1)[1].split('\n\n',1)[0]
    parameters={line.strip().split(' = ',1)[0]:line.strip().split(' = ',1)[1]
                for line in block.splitlines() if ' = ' in line}
    flags=[v for v in words(parameters['FLAGS']) if not v.startswith('--generate-code=')]
    flags.extend(['--generate-code=arch=compute_89,code=[sm_89]','--split-compile=2'])
    line=next(row for row in ninja.splitlines() if ': CXX_MODULE_LIBRARY_LINKER___glass_wbpp_native_Release ' in row)
    objects=[previous/'build'/v for v in line.split(' ',3)[3].split(' | ',1)[0].split()]
    unchanged=[p for p in objects if p.name!='wbpp_psf_kernels.cu.obj']
    assert all(p.is_file() for p in unchanged)
    original_hashes={str(p):sha(p) for p in unchanged}
    ready=subprocess.run(['cmd.exe','/d','/c',str(previous/'compiler_environment.cmd')],capture_output=True,check=True)
    for row in ready.stdout.decode('utf8',errors='replace').splitlines():
        if '=' in row:
            key,value=row.split('=',1)
            if key:os.environ[key]=value
    cl=Path('C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64')
    obj=out/'wbpp_psf_sm89.cu.obj'
    compile_command=[str(Path('C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/nvcc.exe')),
        *words(parameters['DEFINES']),*words(parameters['INCLUDES']),*flags,'-x','cu','-c',
        str(repo/'cpp/cuda/wbpp_psf_kernels.cu'),'-o',str(obj)]
    link_block=line+'\n'+ninja.split(line,1)[1].split('\n\n',1)[0]
    link_fields={r.strip().split(' = ',1)[0]:r.strip().split(' = ',1)[1] for r in link_block.splitlines() if ' = ' in r}
    native=out/'_glass_wbpp_native.cp312-win_amd64.pyd'
    link_command=[str(cl/'link.exe'),'/nologo','/DLL','/OUT:'+str(native),
                  '/IMPLIB:'+str(out/'wbpp_sm89.lib'),'/PDB:'+str(out/'wbpp_sm89.pdb'),
                  *words(link_fields['LINK_FLAGS']),
                  *[str(obj) if p.name=='wbpp_psf_kernels.cu.obj' else str(p) for p in objects],
                  *words(link_fields['LINK_LIBRARIES']),*words(link_fields['LINK_PATH'])]
    report=dict(status='building',GPU_executed=False,architectures=['sm_89'],
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
        scope='Same validated source and numeric flags; PSF SM89-only, other completed objects retain SM89/SM120. Whole binary support claim SM89 only.',
        unchanged_object_hashes=original_hashes,source_hashes=pin['baseline_cpp_source_hashes'])
    started=time.perf_counter()
    try:
        for label,argv,deadline in (('psf_sm89_compile',compile_command,900),('link',link_command,120)):
            report[label]=argv
            print(json.dumps(dict(step=label,log=str(out/(label+'.log')))),flush=True)
            (out/'build.json').write_text(json.dumps(report,indent=2)+'\n')
            child=None
            with (out/(label+'.log')).open('xb') as log:
                try:
                    child=OwnedProcess(argv,str(out),log,log)
                    result=child.process.wait(timeout=deadline)
                    assert result==0,label+' failed'
                except BaseException:
                    if child is not None:child.terminate()
                    raise
                finally:
                    if child is not None:child.close()
        for path,digest in original_hashes.items():assert sha(path)==digest
        for name,digest in report['source_hashes'].items():assert sha(repo/name)==digest,name
        transport=repo/'src/_glass_cuda_native.cp312-win_amd64.pyd'
        report['binaries']={name:dict(path=str(file),sha256=sha(file),bytes=file.stat().st_size)
             for name,file in (('_glass_wbpp_native',native),('_glass_cuda_native',transport))}
        report['status']='built_GPU_unvalidated'
    except BaseException as error:
        report.update(status='failed',error=dict(type=type(error).__name__,message=str(error)))
        raise
    finally:
        report['elapsed_s']=time.perf_counter()-started
        (out/'build.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],elapsed_s=report['elapsed_s'],native=str(native))))


if __name__=='__main__':
    main()
