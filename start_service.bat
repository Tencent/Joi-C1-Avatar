@echo off
setlocal
cd /d "%~dp0"
rem Default 540p (sr528: 352p + QuickSRNet 1.5x) / 352p (h3only352) GPU policy:
rem   - RTX 4090 (SM89, 24 GB): original config unchanged.
rem   - RTX 50-series ONLY (SM120 / RTX 50xx, e.g. RTX 5080 16 GB): automatically activates
rem     the 352p P0 low-VRAM runtime profile (prevents WDDM SharedUsage paging on 16 GB cards).
rem   - Optional override: set JOI_H3_352_50SERIES_P0=0|1, JOI_H3_352_50SERIES_NVFP4=auto|0|1.
if not defined JOI_H3_352_50SERIES_P0 set "JOI_H3_352_50SERIES_P0=auto"
if not defined JOI_H3_352_50SERIES_NVFP4 set "JOI_H3_352_50SERIES_NVFP4=auto"
if defined GPU set "CUDA_VISIBLE_DEVICES=%GPU%"
if not defined CUDA_VISIBLE_DEVICES set "CUDA_VISIBLE_DEVICES=0"
if not defined OMP_NUM_THREADS set "OMP_NUM_THREADS=4"
if not defined MKL_NUM_THREADS set "MKL_NUM_THREADS=4"
set "PYTHONUTF8=1"
if not defined PYTHON if exist ".venv\Scripts\python.exe" set "PYTHON=%CD%\.venv\Scripts\python.exe"
if not defined PYTHON set "PYTHON=python"
"%PYTHON%" -B -u scripts\serve_turbo.py --open %*
if errorlevel 1 (
  echo Launch failed. See README.md for setup and troubleshooting.
  exit /b 1
)
