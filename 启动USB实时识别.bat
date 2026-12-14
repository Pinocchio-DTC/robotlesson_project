@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" usb_camera_detect.py %*
) else (
    python usb_camera_detect.py %*
)
if errorlevel 1 pause
