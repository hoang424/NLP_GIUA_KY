@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Dang khoi dong Tro ly NLP...
if not exist ".venv\Scripts\python.exe" (
    echo Khong tim thay moi truong Python (.venv).
    pause
    exit /b 1
)
".venv\Scripts\python.exe" main.py
if errorlevel 1 (
    echo.
    echo Chuong trinh gap loi khi chay.
    pause
)
