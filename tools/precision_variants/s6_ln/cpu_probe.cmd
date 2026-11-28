@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
cl /nologo /std:c++17 /O2 /fp:strict /utf-8 /EHsc tools/precision_variants/s6_ln/cpu_probe.cpp /Fotools/precision_variants/s6_ln/cpu_probe.obj /Fetools/precision_variants/s6_ln/cpu_probe.exe >tools/precision_variants/s6_ln/cpu_compile.log 2>&1
if errorlevel 1 exit /b %errorlevel%
tools\precision_variants\s6_ln\cpu_probe.exe >tools/precision_variants/s6_ln/cpu_probe.json
exit /b %errorlevel%
