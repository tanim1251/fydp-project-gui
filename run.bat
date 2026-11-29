@echo off
echo ================================
echo   BeanGuard AI - Starting Server
echo ================================
cd /d "%~dp0"
pip install flask >nul 2>&1
python app.py
pause
