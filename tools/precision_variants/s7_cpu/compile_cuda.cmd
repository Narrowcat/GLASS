@echo off
if not exist tools\precision_variants\s7_build mkdir tools\precision_variants\s7_build
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe" -std=c++17 -arch=sm_120 --fmad=false -Xptxas -v -Xcompiler "/O2,/Zc:preprocessor,/utf-8" -I cpp/include -c cpp/cuda/wbpp_final_integration_kernels.cu -o tools/precision_variants/s7_build/wbpp_final_integration_kernels.obj > tools/precision_variants/s7_build/wbpp_final_integration_kernels_compile.log 2>&1
if errorlevel 1 exit /b %errorlevel%
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe" -std=c++17 -arch=sm_120 --fmad=false -Xptxas -v -Xcompiler "/O2,/Zc:preprocessor,/utf-8" -I cpp/include -c cpp/cuda/wbpp_final_integration_expanded_kernels.cu -o tools/precision_variants/s7_build/wbpp_final_integration_expanded_kernels.obj > tools/precision_variants/s7_build/wbpp_final_integration_expanded_kernels_compile.log 2>&1
if errorlevel 1 exit /b %errorlevel%
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe" -std=c++17 -arch=sm_120 --fmad=false -Xptxas -v -Xcompiler "/O2,/Zc:preprocessor,/utf-8" -I cpp/include -c cpp/cuda/wbpp_masters_kernels.cu -o tools/precision_variants/s7_build/wbpp_masters_kernels.obj > tools/precision_variants/s7_build/wbpp_masters_kernels_compile.log 2>&1
if errorlevel 1 exit /b %errorlevel%
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe" -std=c++17 -arch=sm_120 --fmad=false -Xptxas -v -Xcompiler "/O2,/Zc:preprocessor,/utf-8" -I cpp/include -c cpp/cuda/wbpp_warp_kernels.cu -o tools/precision_variants/s7_build/wbpp_warp_kernels.obj > tools/precision_variants/s7_build/wbpp_warp_kernels_compile.log 2>&1
if errorlevel 1 exit /b %errorlevel%
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe" -std=c++17 -arch=sm_120 --fmad=false -Xptxas -v -Xcompiler "/O2,/Zc:preprocessor,/utf-8" -I cpp/include -c cpp/cuda/wbpp_parity_kernels.cu -o tools/precision_variants/s7_build/wbpp_parity_kernels.obj > tools/precision_variants/s7_build/wbpp_parity_kernels_compile.log 2>&1
if errorlevel 1 exit /b %errorlevel%
