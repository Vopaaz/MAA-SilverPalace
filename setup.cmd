@echo off
setlocal
cd /d "%~dp0"
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 11) or sys.maxsize < 2**32)" || goto failed
python -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --only-binary=:all: -r requirements.txt || goto failed
".venv\Scripts\python.exe" scripts\install_runtime.py || goto failed
".venv\Scripts\python.exe" scripts\install_models.py || goto failed
".venv\Scripts\python.exe" -I scripts\sync_project.py || goto failed
echo Ready. Open Start.cmd to run MAA-SilverPalace.
exit /b 0

:failed
echo Setup failed. Check Python 3.11 x64 and the network connection.
pause
exit /b 1
