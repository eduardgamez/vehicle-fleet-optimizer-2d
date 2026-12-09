@echo off
rem Lanza o reanuda la fase 10 (ver fase10_lanzar.ps1).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0fase10_lanzar.ps1"
timeout /t 5 >nul
