@echo off
setlocal
cd /d "%~dp0"
set "PROJECT_PY=%USERPROFILE%\venvs\meeting-analyzer\Scripts\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "PROJECT_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PROJECT_PY%" (
    echo Project Python environment not found.
    exit /b 1
)
if "%~1"=="" (
    echo Usage: start_bot.bat https://meet.google.com/abc-defg-hij --duration 180 --analyze
    exit /b 1
)
"%PROJECT_PY%" -u bot\track_capture.py %*
exit /b %errorlevel%
