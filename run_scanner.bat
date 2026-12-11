@echo off
cd /d "%~dp0"
set PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe
"%PY%" -m pip install --user -q opencv-python numpy Pillow matplotlib
"%PY%" main.py
pause
