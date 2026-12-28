@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Vui long cai Python va tao .venv theo README.md truoc.
  pause
  exit /b 1
)

echo Doc cau hinh tu: %~dp0config\crawl_config.json
echo Moi lan chay se tao file CSV moi theo thoi gian trong runs\crawl_results\
echo.

"%~dp0.venv\Scripts\python.exe" -I -X utf8 "%~dp0app\tools\shein_category_links.py" --config "%~dp0config\crawl_config.json"
pause
