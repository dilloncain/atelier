@echo off
rem Sets PY to the Python that runs Atelier. Called by the launchers.
set "PY="
set "ROOTDIR=%~dp0.."
if exist "%ROOTDIR%\data\python.txt" set /p PY=<"%ROOTDIR%\data\python.txt"
if defined PY if not exist "%PY%" set "PY="
if not defined PY if exist "%ROOTDIR%\ComfyUI_windows_portable\python_embeded\python.exe" set "PY=%ROOTDIR%\ComfyUI_windows_portable\python_embeded\python.exe"
if not defined PY if exist "%ROOTDIR%\..\ComfyUI\venv\Scripts\python.exe" set "PY=%ROOTDIR%\..\ComfyUI\venv\Scripts\python.exe"
if not defined PY if exist "%ROOTDIR%\..\ComfyUI_windows_portable\python_embeded\python.exe" set "PY=%ROOTDIR%\..\ComfyUI_windows_portable\python_embeded\python.exe"
if not defined PY (for /f "delims=" %%P in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do set "PY=%%P")
if not defined PY (for /f "delims=" %%P in ('python -c "import sys;print(sys.executable)" 2^>nul') do set "PY=%%P")
