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
%PYCMD% "%~dp0lidar_surf.py" --diagnostic
echo.
pause
