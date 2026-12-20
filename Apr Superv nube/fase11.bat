@echo off
rem Lanza o reanuda la fase 11 (ver fase11_lanzar.ps1).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0fase11_lanzar.ps1"
timeout /t 5 >nul
