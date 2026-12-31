@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title Silver Palace - Hotel Capture
if not exist ".venv\Scripts\python.exe" goto missing
".venv\Scripts\python.exe" -I -B -X utf8 -u scripts\collect_hotel.py
set "result=%errorlevel%"
pause
exit /b %result%

:missing
echo Please run setup.cmd first.
pause
exit /b 1
