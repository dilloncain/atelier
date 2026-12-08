@echo off
rem Runs Atelier in this window with its log visible. Close the window or press Ctrl+C to stop it.
setlocal
cd /d "%~dp0"
call "%~dp0scripts\find-python.cmd"
if not defined PY (
  echo No Python found. Run "Setup Atelier.bat" first.
  pause
  exit /b 1
)
title Atelier
"%PY%" "%~dp0run_atelier.py" serve --open --wait-for-port %*
pause
