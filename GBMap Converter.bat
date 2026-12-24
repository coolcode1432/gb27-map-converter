@echo off
title GBMap Converter
python -c "import sys; sys.exit(sys.version_info < (3, 9))" >nul 2>nul
if errorlevel 1 (
  echo Python 3.9 or newer was not found.
  echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
python -c "import numpy" >nul 2>nul
if errorlevel 1 (
  echo One part is missing. Open Command Prompt and run:
  echo   python -m pip install numpy pillow
  pause
  exit /b 1
)
python "%~dp0gbmap2gbproj.py" %*
if errorlevel 1 (
  pause
  exit /b 1
)
if not "%~1"=="" pause
