@echo off
cd /d "%~dp0"
if not exist target\release\quant-convert-gui.exe (
    echo Not built yet - run install.bat first.
    pause
    exit /b 1
)
target\release\quant-convert-gui.exe %*
pause
