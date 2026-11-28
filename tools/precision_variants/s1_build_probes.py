"""Compile isolated probes. This script performs no GPU launch."""
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/'tools/precision_variants/s1_build'
REF=BUILD/'reference'
REF.mkdir(parents=True,exist_ok=True)
for path in ['cpp/cuda/wbpp_linear_pattern_kernels.cu','cpp/include/wbpp_lps_line_cooperative.cuh','cpp/cuda/wbpp_dark_optimization_kernels.cu']:
    (REF/Path(path).name).write_bytes(subprocess.check_output(['git','show','1abcee21:'+path],cwd=ROOT))

VC=r'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
NVCC=r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe'
PYTHON=r'C:\Users\ljs\AppData\Local\Programs\Python\Python312'
PYBIND=r'C:\Users\ljs\WORK\astro\gpuwbpp\.venv\Lib\site-packages\pybind11\include'
for component in ['lps','dark']:
    for variant in [False,True]:
        name=component+('_variant' if variant else '_reference')
        flags=['-std=c++17','-arch=sm_120','--fmad=false','-Xcompiler','"/O2,/Zc:preprocessor,/utf-8"',
               '-I','cpp/include','-I','"'+PYBIND+'"','-I','"'+PYTHON+'/include"','-L','"'+PYTHON+'/libs"','-l','python312']
        includes='-I cpp/cuda -DS1_VARIANT' if variant else '-I "'+str(REF)+'"'
        source=f'tools/precision_variants/s1_{component}_probe.cu'
        if component=='lps':source+=' cpp/src/wbpp_device_tensor.cpp'
        command=f'"{NVCC}" {includes} '+' '.join(flags)+f' {source} -o tools/precision_variants/s1_build/{name}.exe'
        script=BUILD/(name+'.cmd')
        script.write_text(f'@echo off\ncall "{VC}" >nul\n{command} > tools/precision_variants/s1_build/{name}_compile.log 2>&1\nexit /b %errorlevel%\n')
        print('Compiling',name,flush=True)
        subprocess.run(['cmd','/d','/c',str(script)],cwd=ROOT,check=True)
print('Four probe executables compiled; none executed.',flush=True)
