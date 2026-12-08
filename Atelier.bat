@echo off
rem Starts Atelier in the background (if it isn't running) and opens its window.
setlocal
cd /d "%~dp0"
call "%~dp0scripts\find-python.cmd"
if not defined PY (
  echo Atelier needs Python, and ComfyUI isn't set up yet.
  echo Run "Setup Atelier.bat" first - it can install ComfyUI ^(which includes Python^) for you.
  pause
  exit /b 1
)
"%PY%" "%~dp0run_atelier.py" launch %*
if errorlevel 1 (
  echo.
  echo Atelier could not start. See the messages above, or logs\atelier.log.
  pause
)
