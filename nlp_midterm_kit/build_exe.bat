@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === DANG DONG GOI TRO LY NLP THANH FILE .EXE ===
echo Qua trinh nay mat khoang 2 - 4 phut, vui long doi...
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean --onedir --windowed ^
    --name "Tro_Ly_NLP" ^
    --paths "." ^
    --hidden-import app.ui_app ^
    --hidden-import app.nlp_engine ^
    --hidden-import app.notebook_builder ^
    --hidden-import sklearn_crfsuite ^
    --hidden-import pycrfsuite ^
    --hidden-import openpyxl ^
    --collect-all customtkinter ^
    --collect-all pyvi ^
    --collect-all wordcloud ^
    --collect-all spacy ^
    --collect-all spacy_legacy ^
    --collect-all spacy_loggers ^
    --collect-all srsly ^
    --collect-all thinc ^
    --collect-all blis ^
    --collect-all cymem ^
    --collect-all preshed ^
    --collect-all murmurhash ^
    --collect-all catalogue ^
    --collect-all confection ^
    --collect-all weasel ^
    --collect-submodules sklearn ^
    --collect-data sklearn ^
    --exclude-module pytest ^
    --exclude-module IPython ^
    --exclude-module notebook ^
    --exclude-module jedi ^
    main.py
if errorlevel 1 (
    echo.
    echo [LOI] Dong goi that bai!
    if not "%~1"=="--no-pause" pause
    exit /b 1
)
echo.
echo [THANH CONG] File chay da duoc tao tai: dist\Tro_Ly_NLP\Tro_Ly_NLP.exe
if not "%~1"=="--no-pause" pause
