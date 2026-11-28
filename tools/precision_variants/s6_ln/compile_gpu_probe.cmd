@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
nvcc -std=c++17 --fmad=false -arch=sm_120 -Icpp/include -Icpp/cuda tools/precision_variants/s6_ln/gpu_probe.cu -o tools/precision_variants/s6_ln/gpu_probe.exe -Xptxas=-v -Xcompiler=/Zc:preprocessor,/utf-8 >tools/precision_variants/s6_ln/gpu_compile.log 2>&1
exit /b %errorlevel%
