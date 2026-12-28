@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Vui long cai Python va tao .venv theo README.md truoc.
  pause
  exit /b 1
)

set "INPUT_FILE=%~1"
if "%INPUT_FILE%"=="" set "INPUT_FILE=%~dp0config\selection.json"

set "PROFILES=%~2"
if "%PROFILES%"=="" set "PROFILES=3"

echo Bat dau crawl du lieu tu: %INPUT_FILE%
echo So profile dong thoi: %PROFILES%
echo Ket qua luu tai: %~dp0runs\crawl_output\products.csv
echo.

"%~dp0.venv\Scripts\python.exe" -I -X utf8 "%~dp0app\tools\shein_product_crawler.py" --input "%INPUT_FILE%" --profiles %PROFILES% --output "%~dp0runs\crawl_output"
pause
