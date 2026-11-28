@echo off
if not exist tools\precision_variants\s7_build mkdir tools\precision_variants\s7_build
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
node tools/precision_variants/s7_cpu/generate_helpers.js
if errorlevel 1 exit /b %errorlevel%
cl /nologo /std:c++17 /O2 /fp:strict /EHsc /I tools/precision_variants/s7_cpu/shim /I cpp/include tools/precision_variants/s7_cpu/precision_s7_cpu.cpp /Fo:tools/precision_variants/s7_build/precision_s7_cpu.obj /Fe:tools/precision_variants/s7_build/precision_s7_cpu.exe > tools/precision_variants/s7_build/precision_s7_cpu_compile.log 2>&1
if errorlevel 1 exit /b %errorlevel%
tools\precision_variants\s7_build\precision_s7_cpu.exe > tools/precision_variants/s7_build/precision_s7_cpu_result.json
