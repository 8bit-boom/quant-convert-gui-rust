@echo off
rem Pull, rebuild, and upgrade what is already set up. Close the app first.
cd /d "%~dp0"
if exist .git git pull
cargo build --release || (pause & exit /b 1)
target\release\quant-convert-gui.exe update
pause
