@echo off
rem Drag an audio file onto run.bat, or run:  run.bat audio.m4a [more files...]
rem Extra args are passed to audio_to_srt.py, e.g.:  run.bat audio.m4a --model medium
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Creating local .venv with Python 3.12 ^(one time^)...
  py -3.12 -m venv .venv || (echo Python 3.12 not found. Install from https://www.python.org/downloads/ & pause & exit /b 1)
  "%PY%" -m pip install -r requirements.txt || (pause & exit /b 1)
)
"%PY%" -c "import faster_whisper" >nul 2>&1 || (
  echo Installing faster-whisper ^(one time, needs internet^)...
  "%PY%" -m pip install -r requirements.txt || (pause & exit /b 1)
)
if "%~1"=="" (
  echo Usage: drag an audio file onto run.bat, or: run.bat audio.m4a
  pause
  exit /b 1
)
"%PY%" audio_to_srt.py %*
echo.
pause
