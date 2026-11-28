$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Push-Location $taskRoot
try {
  python tools/precision_s2_measurement/prepare_probe.py
  if ($LASTEXITCODE -ne 0) { throw 'Probe preparation failed' }
  $taskNvcc = Join-Path $env:CUDA_PATH 'bin/nvcc.exe'
  if (-not (Test-Path -LiteralPath $taskNvcc)) { throw 'CUDA_PATH must identify CUDA 13.2' }
  # Run from an x64 Native Tools shell so MSVC include/lib paths are available.
  & $taskNvcc -O3 -std=c++17 --fmad=false -arch=sm_120 --allow-unsupported-compiler -Xcompiler=/utf-8 -Icpp/include tools/precision_s2_measurement/probe.cu -o tools/precision_s2_measurement/build/probe.exe
  if ($LASTEXITCODE -ne 0) { throw 'Probe compilation failed' }
  Write-Output 'Compiled. GPU execution is a separate root-scheduled action.'
} finally { Pop-Location }
