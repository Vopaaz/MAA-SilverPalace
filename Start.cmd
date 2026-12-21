@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto failed
if not exist "runtime\MAA-SilverPalace.exe" goto failed
if not exist "runtime\maafw\MaaFramework.dll" goto failed
".venv\Scripts\python.exe" -I scripts\sync_project.py || goto failed
start "" /d "%~dp0runtime" "%~dp0runtime\MAA-SilverPalace.exe"
exit /b 0

:failed
echo Run setup.cmd to install MAA-SilverPalace.
pause
exit /b 1
