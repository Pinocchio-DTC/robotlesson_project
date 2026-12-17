@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 tune_pick_offset.py
) else (
    python -X utf8 tune_pick_offset.py
)
if errorlevel 1 pause
