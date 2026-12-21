@echo off
rem Lanza o reanuda la fase 12 (ver fase12_lanzar.ps1).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0fase12_lanzar.ps1"
timeout /t 5 >nul
