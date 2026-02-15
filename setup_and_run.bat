@echo off
REM ============================================================
REM  Eye Tracker - One-Click Setup & Launch
REM  Creates a virtual environment, installs deps, runs the app
REM ============================================================

cd /d "%~dp0"

echo.
echo ========================================
echo   Eye Tracker - Setup ^& Launch
echo ========================================
echo.

REM --- Create virtual environment if it doesn't exist ---
if not exist ".venv" (
    echo [1/3] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment.
        echo Make sure Python 3.8+ is installed and on your PATH.
        pause
        exit /b 1
    )
    echo       Done.
) else (
    echo [1/3] Virtual environment already exists. Skipping.
)

REM --- Activate and install dependencies ---
echo [2/3] Installing dependencies...
call .venv\Scripts\activate.bat
pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo ERROR: Failed to install dependencies.
    pause
    exit /b 1
)
echo       Done.

REM --- Launch the application ---
echo [3/3] Launching Eye Tracker...
echo.
echo ----------------------------------------
echo   Press 'q' in the webcam window to quit
echo   Move mouse to any corner to emergency stop
echo ----------------------------------------
echo.
python eye_tracker.py

pause
