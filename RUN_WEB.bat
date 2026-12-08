@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_web.ps1" %*
if errorlevel 1 pause
