@echo off
rem FlyBrain installer for Windows - double-click this file.
rem
rem If Windows says "Windows protected your PC", click "More info", then "Run anyway".
rem It installs uv - Astral's Python manager - into your user folder if it is missing, then runs
rem install\install.py with Python 3.12, which uv downloads by itself: no Python needed beforehand.
rem Options are passed through: --cpu  --dry-run  --yes  --data-dir PATH   (see install\README-install.md)
setlocal
title FlyBrain installer
pushd "%~dp0"
if not exist "install\install.py" goto nozip

set "UV="
for /f "delims=" %%i in ('where uv 2^>nul') do if not defined UV set "UV=%%i"
if not defined UV if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV=%USERPROFILE%\.cargo\bin\uv.exe"
if defined UV goto run
echo Installing uv, Astral's Python installer, into your user folder...
powershell -NoProfile -ExecutionPolicy ByPass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072; irm https://astral.sh/uv/install.ps1 | iex"
if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV echo uv could not be installed. Read the messages above.
if not defined UV goto fail

:run
"%UV%" run --no-project --python 3.12 install\install.py %*
if errorlevel 1 goto fail
echo.
echo Done.
goto end

:nozip
echo This file has to be run from the unzipped FlyBrain folder.
echo Right-click the downloaded ZIP file, choose "Extract All...", open the extracted folder
echo and double-click "Install FlyBrain (Windows).bat" again.
goto end

:fail
echo.
echo The installation did NOT finish. Read the messages above; details are in install\install.log
:end
popd
echo.
pause
