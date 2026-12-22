#!/bin/bash
# Freeze mlx_server.py into dist/mlx-server and pack it, on an Apple silicon Mac
# whose `python3` holds requirements.txt.
set -euo pipefail
cd "$(dirname "$0")"
python3 -m PyInstaller --noconfirm --clean --log-level WARN --onedir --name mlx-server \
  --collect-all mlx --collect-all mlx_lm --collect-submodules transformers.models \
  --copy-metadata mlx-lm --copy-metadata transformers mlx_server.py
# An interpreter in an engine would be a program an agent could run any code with.
if find dist/mlx-server -type f -perm +111 -name 'python*' | grep .; then
  echo "an interpreter was packed" >&2
  exit 1
fi
tar -czf dist/mlx-server-macos-arm64.tar.gz -C dist mlx-server
shasum -a 256 dist/mlx-server-macos-arm64.tar.gz
stat -f '%z bytes' dist/mlx-server-macos-arm64.tar.gz
