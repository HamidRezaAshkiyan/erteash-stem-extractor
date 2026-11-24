#!/usr/bin/env bash
set -euo pipefail

# Native macOS .app launcher for Erteash Stem Extractor (zero terminal knowledge required)
APP_CONTENTS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_SOURCE="$APP_CONTENTS/Resources/app"
APP_SUPPORT="$HOME/Library/Application Support/ErteashStemExtractor"
BIN_DIR="$APP_SUPPORT/bin"
VENV_DIR="$APP_SUPPORT/.venv"
MODELS_DIR="$APP_SUPPORT/models"
JOBS_DIR="$APP_SUPPORT/jobs"
LOG_FILE="$APP_SUPPORT/launcher.log"
PORT=8765
URL="http://127.0.0.1:${PORT}"

mkdir -p "$APP_SUPPORT" "$BIN_DIR" "$MODELS_DIR" "$JOBS_DIR"
export PATH="$BIN_DIR:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

notify() {
  osascript -e "display notification \"$1\" with title \"Erteash Stem Extractor\"" 2>/dev/null || true
}

alert_error() {
  osascript -e "display alert \"Erteash Stem Extractor\" message \"$1\n\nSee log: $LOG_FILE\" as critical" 2>/dev/null || true
  exit 1
}

# 1. If already running, just open the browser immediately
if curl -fsS "${URL}/api/info" >/dev/null 2>&1; then
  open "$URL"
  exit 0
fi

# 2. First-time setup (runs automatically without needing Terminal, Homebrew, or Python)
if [ ! -x "$VENV_DIR/bin/erteash-stems" ]; then
  notify "First-time setup started (~2-4 minutes). You'll be notified when ready."
  {
    echo "=== First-time setup started at $(date) ==="

    # Install portable uv if missing
    if ! command -v uv >/dev/null 2>&1; then
      echo "Installing portable uv..."
      curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$BIN_DIR" sh
    fi

    # Install portable ffmpeg/ffprobe if missing
    if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
      echo "Downloading portable ffmpeg & ffprobe for macOS..."
      TMP_FF="$(mktemp -d)"
      curl -fsSL "https://evermeet.cx/ffmpeg/getrelease/ffmpeg/zip" -o "$TMP_FF/ffmpeg.zip"
      curl -fsSL "https://evermeet.cx/ffmpeg/getrelease/ffprobe/zip" -o "$TMP_FF/ffprobe.zip"
      unzip -qo "$TMP_FF/ffmpeg.zip" -d "$BIN_DIR"
      unzip -qo "$TMP_FF/ffprobe.zip" -d "$BIN_DIR"
      chmod +x "$BIN_DIR/ffmpeg" "$BIN_DIR/ffprobe"
      rm -rf "$TMP_FF"
    fi

    # Provision Python 3.12 + isolated .venv + install app
    echo "Provisioning Python 3.12 and installing AI dependencies..."
    uv venv --python 3.12 "$VENV_DIR"
    uv pip install --python "$VENV_DIR/bin/python" --no-cache "$APP_SOURCE"
    echo "=== Setup finished at $(date) ==="
  } >>"$LOG_FILE" 2>&1 || alert_error "First-time setup failed. Please check your internet connection and try again."
  notify "Setup complete! Launching Studio Web UI..."
fi

# 3. Start local Studio Web UI server in background
cd "$APP_SUPPORT"
nohup "$VENV_DIR/bin/erteash-stems" ui --host 127.0.0.1 --port "$PORT" --no-open >>"$LOG_FILE" 2>&1 &

# 4. Wait up to 30 seconds for server readiness, then open browser
for _ in $(seq 1 60); do
  if curl -fsS "${URL}/api/info" >/dev/null 2>&1; then
    open "$URL"
    exit 0
  fi
  sleep 0.5
done

alert_error "Server did not start in time."
