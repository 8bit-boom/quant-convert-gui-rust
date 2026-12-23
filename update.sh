#!/usr/bin/env bash
# Pull, rebuild, and upgrade what is already set up. Close the app first.
set -e
cd "$(dirname "$0")"

if [ -d .git ] && command -v git >/dev/null 2>&1; then
  git pull
fi
cargo build --release
./target/release/quant-convert-gui update
