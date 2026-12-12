@echo off
rem SRTMaker GUI launcher — double-click to open.
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
set "PYW=.venv\Scripts\pythonw.exe"
if not exist "%PY%" (
  echo Creating local .venv with Python 3.12 ^(one time^)...
  py -3.12 -m venv .venv || (echo Python 3.12 not found. Install from https://www.python.org/downloads/ & pause & exit /b 1)
  "%PY%" -m pip install -r requirements.txt || (pause & exit /b 1)
)
"%PY%" -c "import faster_whisper, tkinterdnd2" >nul 2>&1 || (
  echo Installing dependencies ^(one time, needs internet^)...
  "%PY%" -m pip install -r requirements.txt || (pause & exit /b 1)
)
if exist "%PYW%" (
  start "" "%PYW%" srtmaker.py
) else (
  "%PY%" srtmaker.py
)
