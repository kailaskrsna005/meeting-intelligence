@echo off
REM Launch the Meeting Intelligence app. Double-click this file.
setlocal
cd /d "%~dp0"
set "VENV_PY=%USERPROFILE%\venvs\meeting-analyzer\Scripts\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo   Could not find the project's Python at: %VENV_PY%
    pause
    exit /b 1
)
echo Starting Meeting Intelligence... ^(close this window to quit^)
"%VENV_PY%" app\server.py %*
if errorlevel 1 (
    echo.
    echo   Exited with an error -- the message above is the useful part.
    pause
)
endlocal
