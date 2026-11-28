"""Compile the isolated PSF CUDA translation unit; never launches a GPU."""
import argparse, json, os, subprocess
from pathlib import Path

root=Path(__file__).resolve().parents[2]
ap=argparse.ArgumentParser()
ap.add_argument('--output',type=Path,default=root/'build/precision_s3_cuda')
ap.add_argument('--ptx-only',action='store_true',help='Generate device PTX without running ptxas')
args=ap.parse_args();args.output.mkdir(exist_ok=True,parents=True)
vswhere=Path(os.environ.get('ProgramFiles(x86)','C:/Program Files (x86)'))/'Microsoft Visual Studio/Installer/vswhere.exe'
vs=Path(subprocess.check_output([str(vswhere),'-latest','-products','*','-property','installationPath'],text=True).strip())
vcvars=vs/'VC/Auxiliary/Build/vcvars64.bat'
env_script=args.output/'env.cmd'
env_script.write_text(f'@echo off\ncall "{vcvars}" >nul\nset\n')
env_text=subprocess.check_output(['cmd','/d','/c',str(env_script)],text=True,errors='replace')
env=dict(os.environ)
for line in env_text.splitlines():
    if '=' in line:
        k,v=line.split('=',1);env[k]=v
nvcc=Path('C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/nvcc.exe')
cmd=[str(nvcc),'-std=c++17','-arch=sm_120','--fmad=false','-Xcompiler=/O2,/MD,/Zc:preprocessor,/utf-8','-Xptxas=-v','-I',str(root/'cpp/include'),'--ptx' if args.ptx_only else '-c',str(root/'cpp/cuda/wbpp_psf_kernels.cu'),'-o',str(args.output/('wbpp_psf_kernels.ptx' if args.ptx_only else 'wbpp_psf_kernels.obj'))]
r=subprocess.run(cmd,env=env,capture_output=True,text=True,errors='replace')
(args.output/'compile.log').write_text(r.stdout+r.stderr,encoding='utf-8')
(args.output/'compile_command.json').write_text(json.dumps({'command':cmd,'returncode':r.returncode,'gpu_executed':False},indent=2))
print(r.stdout+r.stderr)
raise SystemExit(r.returncode)
