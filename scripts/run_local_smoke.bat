@echo off
cd /d "%~dp0\.."
python tests\test_preflight.py
if errorlevel 1 pause & exit /b 1
python scripts\run_experiments.py --mode smoke --out-dir results/v2_smoke
pause
