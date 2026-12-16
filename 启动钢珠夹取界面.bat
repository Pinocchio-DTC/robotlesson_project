@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 usb_camera_detect.py --pick-panel --imgsz 512 --handeye "runtime\handeye\20261216_154854_204366\handeye_calibration.json" %*
) else (
    python -X utf8 usb_camera_detect.py --pick-panel --imgsz 512 --handeye "runtime\handeye\20261216_154854_204366\handeye_calibration.json" %*
)
if errorlevel 1 pause
