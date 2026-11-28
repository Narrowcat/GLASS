@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
nvcc -std=c++17 --fmad=false -arch=sm_120 -Icpp/include -Icpp/cuda -c cpp/cuda/wbpp_ln_estimator_kernels.cu -o tools/precision_variants/s6_ln/ln.obj -Xptxas=-v -Xcompiler=/Zc:preprocessor,/utf-8 >tools/precision_variants/s6_ln/ln_compile.log 2>&1
if errorlevel 1 exit /b %errorlevel%
nvcc -std=c++17 --fmad=false -arch=sm_120 -Icpp/include -Icpp/cuda -c cpp/cuda/local_norm_kernels.cu -o tools/precision_variants/s6_ln/local_norm.obj -Xptxas=-v -Xcompiler=/Zc:preprocessor,/utf-8 >tools/precision_variants/s6_ln/local_norm_compile.log 2>&1
exit /b %errorlevel%
