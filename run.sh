#!/usr/bin/env bash
cd "$(dirname "$0")"

if [ ! -x target/release/quant-convert-gui ]; then
  echo "Not built yet - run install.sh first."
  exit 1
fi
exec ./target/release/quant-convert-gui "$@"
