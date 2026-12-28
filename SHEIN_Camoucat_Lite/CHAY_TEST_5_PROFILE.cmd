@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Vui long cai Python va tao .venv theo README.md truoc.
  pause
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -I -X utf8 "%~dp0start.py" run --profiles 5
pause
