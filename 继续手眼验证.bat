@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 jaka_handeye.py --resume "runtime\handeye\20261216_154854_204366" %*
) else (
    python -X utf8 jaka_handeye.py --resume "runtime\handeye\20261216_154854_204366" %*
)
if errorlevel 1 pause
