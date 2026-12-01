@echo off
setlocal EnableExtensions
set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"

if exist "%SCRIPT_DIR%\runtime\python.exe" (
    set "ROOT=%SCRIPT_DIR%"
) else if exist "%SCRIPT_DIR%\..\runtime\python.exe" (
    for %%I in ("%SCRIPT_DIR%\..") do set "ROOT=%%~fI"
) else (
    set "ROOT=%SCRIPT_DIR%"
)

set "PY=%ROOT%\runtime\python.exe"
set "INSTALLER=%ROOT%\pixinsight\install_wbpp_panel.py"
set "OUTJS=%ROOT%\GLASS.js"

if not exist "%PY%" (
    echo [ERROR] Bundled Python runtime not found: "%PY%"
    echo Please keep runtime\, pixinsight\, and src\ together in the same folder.
    if "%~2" neq "--no-pause" pause
    exit /b 1
)

set "PI_DIR=%~1"
if "%PI_DIR%"=="" (
    if exist "C:\Program Files\PixInsight\src\scripts\BatchPreprocessing\BPP-Main.js" (
        set "PI_DIR=C:\Program Files\PixInsight"
    ) else if exist "D:\Program Files\PixInsight\src\scripts\BatchPreprocessing\BPP-Main.js" (
        set "PI_DIR=D:\Program Files\PixInsight"
    ) else if exist "D:\PixInsight\src\scripts\BatchPreprocessing\BPP-Main.js" (
        set "PI_DIR=D:\PixInsight"
    )
)

if "%PI_DIR%"=="" (
    echo PixInsight 1.9.5 was not found in the default installation folder.
    set /p "PI_DIR=Enter your PixInsight root directory ^(e.g. D:\Tools\PixInsight^): "
)

if not exist "%PI_DIR%\src\scripts\BatchPreprocessing\BPP-Main.js" (
    echo [ERROR] Cannot find WBPP 3.1.2 under "%PI_DIR%\src\scripts\BatchPreprocessing\BPP-Main.js"
    echo Please confirm PixInsight 1.9.5 is installed and re-run:
    echo   setup-pixinsight.cmd "C:\Path\To\PixInsight"
    if "%~2" neq "--no-pause" pause
    exit /b 1
)

echo [1/2] Generating "%OUTJS%" for PixInsight at "%PI_DIR%"...
if exist "%OUTJS%" del /f /q "%OUTJS%"
"%PY%" "%INSTALLER%" --pixinsight "%PI_DIR%" --python "%PY%" --output "%OUTJS%"
if errorlevel 1 (
    echo [ERROR] Failed to generate GLASS.js.
    if "%~2" neq "--no-pause" pause
    exit /b 1
)

echo.
echo [2/2] Checking local NVIDIA CUDA GPU availability...
set "PYTHONPATH=%ROOT%\src"
"%PY%" -c "from glass.engine import wbpp_gpu, wbpp_physical_memory as pm; from glass.engine.wbpp_frame_store import GPU_ARENA_GRANULARITY; from glass.engine.wbpp_job_runtime import RuntimeBudget; b = wbpp_gpu._backend(); b.prepare_job_cuda_context(device_id=0, required_stack_bytes=1024); m = dict(b.device_memory_info(device_id=0)); free, audit = pm.initial_physical_capacity(m); p = audit['physical']; cap = (pm.wddm_reservation_cap(audit) or {}).get('cap_bytes'); rb = RuntimeBudget.from_capacity(free, 16*1024**3, gpu_limit=cap, safety_bytes=pm.startup_safety_bytes(audit)); g = rb.gpu_bytes - rb.gpu_bytes %% GPU_ARENA_GRANULARITY; print(f'  CUDA OK: {p[\"uuid\"]} | {p[\"total_bytes\"]/1024**3:.1f} GiB total, {free/1024**3:.1f} GiB free, {g/1024**3:.2f} GiB arena ({p.get(\"driver_model\",\"unknown\").upper()})')"
if errorlevel 1 echo [WARN] GPU self-check reported an issue. Check NVIDIA CUDA 13 driver and GPU architecture ^(RTX 40 / RTX 50 / PRO Blackwell^).

echo.
echo ======================================================================
echo  GLASS for PixInsight R21 setup complete!
echo  Next steps inside PixInsight 1.9.5:
echo    1. Menu: Script ^> Feature Scripts...
echo    2. Click Add, select folder: "%ROOT%"
echo    3. Confirm "GLASS" appears in the list, then click Done.
echo    4. Launch via: Script ^> Preprocessing ^> GLASS
echo ======================================================================
echo.
if "%~2" neq "--no-pause" pause
exit /b 0
