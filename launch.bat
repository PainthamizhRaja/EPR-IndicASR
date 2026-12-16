@echo off
cd /d "%~dp0"
if exist "%~dp0venv\Scripts\pythonw.exe" (
    start "" "%~dp0venv\Scripts\pythonw.exe" "%~dp0EPR_IndicASR_v1.py"
) else (
    start "" pythonw "%~dp0EPR_IndicASR_v1.py"
)
