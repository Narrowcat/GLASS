@echo off
setlocal
set PYTHONNOUSERSITE=1
set PYTHONHOME=
set PYTHONPATH=
set PYTHONUSERBASE=
set TEMP=%~dp0temp
set TMP=%~dp0temp
"%~dp0runtime\python.exe" -I -B -m glass.agent_cli %*
exit /b %errorlevel%
