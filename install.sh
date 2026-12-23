#!/usr/bin/env bash
# Build the app, set up ctq (needs Python 3.10+), then start it.
set -e
cd "$(dirname "$0")"

if ! command -v cargo >/dev/null 2>&1; then
  echo "Rust is not installed. Get it from https://rustup.rs and re-run this script."
  exit 1
fi
cargo build --release
./target/release/quant-convert-gui setup ||
  echo "ctq setup did not finish. GGUF and INT4 still work; re-run this script to retry."
exec ./run.sh
