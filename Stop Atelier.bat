@echo off
setlocal
cd /d "%~dp0"
call "%~dp0scripts\find-python.cmd"
if defined PY "%PY%" "%~dp0run_atelier.py" stop
timeout /t 3 >nul
