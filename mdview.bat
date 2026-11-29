@echo off
setlocal
if "%~1"=="" (
  echo Usage: drag a .md file onto this bat, or run: mdview.bat path\to\file.md
  exit /b 1
)
python -B "%~dp0tools\mdview.py" "%~1"
if errorlevel 1 pause
