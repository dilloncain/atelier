@echo off
rem First-time setup: point Atelier at your ComfyUI, or install ComfyUI for you.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1"
pause
