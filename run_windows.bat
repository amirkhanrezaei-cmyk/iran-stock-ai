@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python Launcher (py) not found. Install Python 3.10+ and enable Add Python to PATH.
  pause
  exit /b 1
)
py -3 -m pip install --upgrade pip
py -3 -m pip install -r requirements.txt
if errorlevel 1 (
  echo Dependency installation failed. Check internet access and Python version.
  pause
  exit /b 1
)
py -3 -m streamlit run app.py
pause
