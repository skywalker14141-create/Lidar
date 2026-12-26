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
echo  LidarSurf - installation des bibliotheques
echo ============================================================
%PYCMD% -c "import sys; print('Python', sys.version.split()[0], '-', sys.executable)"
echo.
%PYCMD% -m pip install numpy "laspy[lazrs]" pyproj moderngl moderngl-window pyglet Pillow
if errorlevel 1 (
    echo.
    echo  *** L'installation a echoue : lisez le message ci-dessus. ***
    pause
    exit /b 1
)
echo.
nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo  Pas de carte NVIDIA detectee : LidarSurf calculera sur le processeur.
) else (
    echo  Carte NVIDIA detectee : installation de CUDA pour LidarSurf ^(environ 200 Mo^)...
    %PYCMD% -m pip install cupy-cuda12x "nvidia-cuda-nvrtc-cu12==12.9.*" "nvidia-cuda-runtime-cu12==12.9.*"
)
%PYCMD% "%~dp0lidar_surf.py" --diagnostic
echo.
echo  Pour demarrer : double-cliquez sur lancer.bat
pause
