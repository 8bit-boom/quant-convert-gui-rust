@echo off
rem Build the app, set up ctq (needs Python 3.10+), then start it.
cd /d "%~dp0"
where cargo >nul 2>nul || (
    echo Rust is not installed. Get it from https://rustup.rs and re-run this script.
    pause
    exit /b 1
)
cargo build --release || (pause & exit /b 1)
target\release\quant-convert-gui.exe setup || echo ctq setup did not finish. GGUF and INT4 still work; re-run this script to retry.
call run.bat
