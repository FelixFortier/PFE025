@echo off
rem Starts the PFE025 app with the project's own Python (.venv made by install\setup.ps1).
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo The project Python was not found: %PY%
    echo Run the install first: powershell -ExecutionPolicy Bypass -File "%ROOT%install\setup.ps1"
    echo See INSTALL.md.
    pause
    exit /b 1
)
set PYTHONNOUSERSITE=1
cd /d "%ROOT%Synchronisation"
"%PY%" main.py %*
