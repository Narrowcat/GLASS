@echo off
setlocal
set PYTHONHOME=
set PYTHONPATH=
set PYTHONUSERBASE=
set TEMP=%~dp0temp
set TMP=%~dp0temp
"%~dp0runtime\python.exe" -I -B "%~dp0run-wbpp.py" %*
exit /b %errorlevel%
