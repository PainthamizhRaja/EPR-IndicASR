@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   EPR-IndicASR Software - Windows Environment Setup
echo ============================================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found in PATH.
    echo Please install Python 3.10 or 3.11 and check "Add Python to PATH".
    pause
    exit /b 1
)

if not exist "%~dp0venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment in venv\ ...
    python -m venv "%~dp0venv"
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Existing virtual environment found in venv\ .
)

echo [2/3] Upgrading pip and installing dependencies from requirements.txt ...
"%~dp0venv\Scripts\python.exe" -m pip install --upgrade pip
"%~dp0venv\Scripts\pip.exe" install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo [ERROR] Dependency installation encountered an error.
    pause
    exit /b 1
)

echo.
echo [3/3] Setup complete!
if not exist "%~dp0ffmpeg.exe" (
    echo [NOTE] ffmpeg.exe was not found in "%~dp0".
    echo        Place ffmpeg.exe in this folder or ensure FFmpeg is in your Windows PATH.
)
echo.
echo Next step: Run "venv\Scripts\python.exe download_models.py" once while online
echo            to cache the offline AI models, then launch with launch.bat.
echo.
pause
