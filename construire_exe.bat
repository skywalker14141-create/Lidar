@echo off
setlocal
cd /d "%~dp0"
set "PYCMD="
call :essai py
call :essai python
call :essai python3
if defined PYCMD goto :trouve
echo.
echo  Python 3.9 ou plus recent est introuvable.
echo  Installez-le depuis https://www.python.org/downloads/
echo  en cochant "Add python.exe to PATH", puis relancez ce fichier.
echo.
pause
exit /b 1

:essai
rem Retient la premiere commande qui repond vraiment avec Python 3.9 ou plus
if defined PYCMD goto :eof
for /f "delims=" %%V in ('%1 -c "import sys; print('OK' if sys.version_info[:2] >= (3, 9) else 'NON')" 2^>nul') do if "%%V"=="OK" set "PYCMD=%1"
goto :eof

:trouve
echo ============================================================
echo  Construction de LidarSurf.exe  (quelques minutes)
echo ============================================================
%PYCMD% -m pip install --upgrade pyinstaller
if errorlevel 1 (
    pause
    exit /b 1
)
%PYCMD% -m PyInstaller --noconfirm --clean --onefile --name LidarSurf ^
  --exclude-module cupy --exclude-module cupyx --exclude-module scipy --exclude-module matplotlib ^
  "%~dp0lidar_surf.py"
if errorlevel 1 (
    echo.
    echo  *** La construction a echoue : lisez le message ci-dessus. ***
    pause
    exit /b 1
)
echo.
echo  Termine : dist\LidarSurf.exe
echo  Ce seul fichier suffit sur un autre PC Windows 64 bits.
pause
