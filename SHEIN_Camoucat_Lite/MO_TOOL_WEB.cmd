@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Vui long cai Python va tao .venv theo README.md truoc.
  pause
  exit /b 1
)

set "PORT=%~1"
if "%PORT%"=="" set "PORT=8787"

"%~dp0.venv\Scripts\python.exe" -I -X utf8 "%~dp0tool.py" web --port %PORT%
pause
