@echo off
cd /d "%~dp0"

if exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\streamlit.exe" run app.py
) else (
    streamlit run app.py
)

if errorlevel 1 (
    echo.
    echo Failed to start the app. Make sure dependencies are installed: pip install -r requirements.txt
    pause
)
