@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_CMD=python"
%PYTHON_CMD% --version >nul 2>&1
if errorlevel 1 (
    set "PYTHON_CMD=py -3"
    py -3 --version >nul 2>&1
    if errorlevel 1 (
        echo Python 3 bulunamadi. Lutfen Python'u kurup PATH'e ekleyin.
        pause
        exit /b 1
    )
)

echo [1/3] Bagimliliklar kuruluyor...
%PYTHON_CMD% -m pip install -r requirements.txt
if errorlevel 1 (
    echo Bagimlilik kurulumu basarisiz oldu.
    pause
    exit /b 1
)

echo [2/3] Veritabani hazirlaniyor...
%PYTHON_CMD% database_setup.py
if errorlevel 1 (
    echo Veritabani olusturma basarisiz oldu.
    pause
    exit /b 1
)

echo Not: LM Studio acik degilse uygulama model yaniti alamaz.
echo Gerekirse web arayuzundeki Model Sunucusu alanindan endpoint'i degistirin.

echo [3/3] Web arayuzu aciliyor...
%PYTHON_CMD% -m streamlit run web_app.py

pause
