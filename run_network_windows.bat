@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Runs Iran Stock AI so phones and laptops on the same Wi-Fi can open it.
where py >nul 2>nul
if errorlevel 1 (
  echo Python Launcher ^(py^) not found. Install Python 3.10+ and enable Add Python to PATH.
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
echo.
echo Anyone on this Wi-Fi network can open the app. Set a password to protect it.
set "APP_PASSWORD="
set /p "APP_PASSWORD=Password (leave empty for no password): "
echo.
echo ============================================================
echo  Open one of these addresses on your phone or other devices:
powershell -NoProfile -Command "Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' } | ForEach-Object { '   http://' + $_.IPAddress + ':8501' }"
echo.
echo  If Windows Firewall asks, allow access on PRIVATE networks.
echo  Keep this window open; closing it stops the app.
echo ============================================================
echo.
py -3 -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --browser.gatherUsageStats false
pause
