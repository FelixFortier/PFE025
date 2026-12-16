@echo off
rem Builds TMIV v24 (cl-release preset) and its dependencies (HM, VVenC, VVdeC, kvazaar, fmt, Catch2) in
rem PFE025\external\tmiv. Called by setup.ps1; takes 20-40 min. Output: external\tmiv\out\install\cl-release\bin.
rem Needs Visual Studio 2022 with "Desktop development with C++", and the build venv setup.ps1 makes
rem (CMake 3.31.4 + Ninja 1.11.1.3, TMIV's pinned versions).
rem PATH is reset to a minimal set first: with Miniconda on PATH, CMake picks conda's fmt.lib instead of
rem the one TMIV builds, and the link fails (unresolved fmt::v11::vformat).
setlocal
set "PROJECT=%~dp0.."
set "VSWHERE=C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (echo Visual Studio 2022 is not installed: see INSTALL.md & exit /b 1)
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find VC\Auxiliary\Build\vcvars64.bat`) do set "VCVARS=%%i"
if not defined VCVARS (echo Visual Studio has no C++ compiler: add "Desktop development with C++" & exit /b 1)
set "PATH=C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem;C:\Windows\System32\WindowsPowerShell\v1.0;C:\Program Files\Git\cmd"
call "%VCVARS%" || exit /b 1
set "PATH=%PROJECT%\external\envs\tmiv_build\Scripts;%PATH%"
cd /d "%PROJECT%\external\tmiv" || exit /b 1
cl 2>&1 | findstr /C:"Version"
python scripts\install.py --remove-cmake-cache %* cl-release > "%PROJECT%\external\build_tmiv.log" 2>&1
if errorlevel 1 (echo TMIV build failed: see external\build_tmiv.log & exit /b 1)
echo TMIV built: external\tmiv\out\install\cl-release\bin
