@echo off
rem Doble clic: abre la interfaz. No hace falta escribir comandos.
cd /d "%~dp0"
start "" "..\.venv\Scripts\pythonw.exe" interfaz.py
