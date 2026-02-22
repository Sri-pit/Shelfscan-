@echo off
REM Advanced Book Recognition System - Quick Start Script (Windows)

echo ==========================================
echo   Advanced Book Recognition System
echo ==========================================
echo.

REM Check if virtual environment exists
if not exist "venv\" (
    echo [ERROR] Virtual environment not found!
    echo Please run setup first:
    echo   python -m venv venv
    echo   venv\Scripts\activate
    echo   pip install -r requirements.txt
    pause
    exit /b 1
)

REM Activate virtual environment
echo [INFO] Activating virtual environment...
call venv\Scripts\activate

REM Check if dependencies are installed
echo [INFO] Checking dependencies...
python -c "import streamlit" 2>nul
if errorlevel 1 (
    echo [ERROR] Dependencies not installed!
    echo Installing requirements...
    pip install -r requirements.txt
)

echo [OK] Dependencies OK
echo.

REM Launch Streamlit app
echo [LAUNCH] Starting Book Recognition System...
echo.
echo [INFO] Opening browser at http://localhost:8501
echo.
echo [WARNING] Press Ctrl+C to stop the application
echo.

streamlit run frontend/streamlit_app.py

pause
