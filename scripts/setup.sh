#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> Erteash Stem Extractor Setup"

# Ensure Homebrew paths are visible on macOS
export PATH="/opt/homebrew/bin:/opt/homebrew/opt/python@3.12/bin:/usr/local/bin:$HOME/.local/bin:$PATH"

# 1. Check ffmpeg / ffprobe
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "ERROR: ffmpeg and ffprobe are required."
  echo "Install on macOS:   brew install ffmpeg"
  echo "Install on Ubuntu:  sudo apt-get install -y ffmpeg"
  exit 1
fi

# 2. Locate Python 3.12 (or 3.11 / 3.10)
PYTHON_BIN=""
for candidate in python3.12 python3.11 python3.10 /opt/homebrew/opt/python@3.12/bin/python3.12; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v "$candidate")"
    break
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "ERROR: Python 3.10-3.12 is required (PyTorch/audio-separator wheels do not support 3.14+)."
  echo "Install on macOS: brew install python@3.12"
  exit 1
fi

echo "==> Using Python: $PYTHON_BIN ($("$PYTHON_BIN" --version))"

# 3. Create isolated virtual environment
if [ ! -d ".venv" ]; then
  "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade --no-cache-dir pip setuptools wheel

# 4. Install package + dev dependencies without keeping pip cache (saves ~500MB)
pip install --no-cache-dir -e ".[dev]"

echo ""
echo "==> Verifying installation..."
erteash-stems doctor

echo ""
echo "Setup complete! Activate the environment with:"
echo "  source .venv/bin/activate"
echo "Then run:"
echo "  erteash-stems extract ./songs -o ./output"
echo "  erteash-stems ui"
