#!/usr/bin/env bash
set -euo pipefail

# Native macOS .app launcher for Erteash Stem Extractor V2
# - Zero terminal knowledge required
# - Visible live first-time setup progress page (never a silent 3-minute wait)
# - Duplicate-launch lockfile protection
# - Full Offline Bundle support (uses bundled ffmpeg + AI models when present)
# - Native desktop window via pywebview (with seamless browser fallback)

APP_CONTENTS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_SOURCE="$APP_CONTENTS/Resources/app"
OFFLINE_RES="$APP_CONTENTS/Resources/offline"
APP_SUPPORT="$HOME/Library/Application Support/ErteashStemExtractor"
BIN_DIR="$APP_SUPPORT/bin"
VENV_DIR="$APP_SUPPORT/.venv"
MODELS_DIR="$APP_SUPPORT/models"
JOBS_DIR="$APP_SUPPORT/jobs"
LOG_FILE="$APP_SUPPORT/launcher.log"
LOCK_DIR="$APP_SUPPORT/setup.lock"
PORT=8765
SETUP_PORT=8766
URL="http://127.0.0.1:${PORT}"

mkdir -p "$APP_SUPPORT" "$BIN_DIR" "$MODELS_DIR" "$JOBS_DIR"
export PATH="$BIN_DIR:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export ERTEASH_MODEL_DIR="$MODELS_DIR"

# Copy bundled offline ffmpeg / models if shipped inside the .app bundle
if [ -d "$OFFLINE_RES/bin" ]; then
  cp -n "$OFFLINE_RES/bin/"* "$BIN_DIR/" 2>/dev/null || true
  chmod +x "$BIN_DIR/ffmpeg" "$BIN_DIR/ffprobe" 2>/dev/null || true
fi
if [ -d "$OFFLINE_RES/models" ]; then
  cp -n "$OFFLINE_RES/models/"* "$MODELS_DIR/" 2>/dev/null || true
fi

notify() {
  osascript -e "display notification \"$1\" with title \"Erteash Stem Extractor\"" 2>/dev/null || true
}

alert_error() {
  osascript -e "display alert \"Erteash Stem Extractor\" message \"$1\n\nSee log: $LOG_FILE\" as critical" 2>/dev/null || true
  exit 1
}

# 1. If already running, bring up the UI immediately
if curl -fsS "${URL}/api/info" >/dev/null 2>&1; then
  open "$URL"
  exit 0
fi

# 2. Prevent overlapping first-time setup launches
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  if curl -fsS "http://127.0.0.1:${SETUP_PORT}/" >/dev/null 2>&1; then
    open "http://127.0.0.1:${SETUP_PORT}/"
    exit 0
  fi
  rm -rf "$LOCK_DIR"
  mkdir "$LOCK_DIR" 2>/dev/null || true
fi

SETUP_SERVER_PID=""
cleanup() {
  if [ -n "$SETUP_SERVER_PID" ]; then
    kill "$SETUP_SERVER_PID" 2>/dev/null || true
  fi
  rm -rf "$LOCK_DIR" 2>/dev/null || true
}
trap cleanup EXIT

start_setup_status_page() {
  if command -v python3 >/dev/null 2>&1; then
    python3 - "$LOG_FILE" "$SETUP_PORT" "$PORT" <<'PY' >/dev/null 2>&1 &
import html, http.server, pathlib, sys
log_path = pathlib.Path(sys.argv[1])
setup_port = int(sys.argv[2])
app_port = int(sys.argv[3])

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        tail = ""
        if log_path.exists():
            lines = log_path.read_text(errors="replace").splitlines()[-25:]
            tail = html.escape("\n".join(lines))
        body = f"""<!doctype html><html><head><meta charset="utf-8">
        <meta http-equiv="refresh" content="2">
        <title>Erteash Stem Extractor — First-Time Setup</title>
        <style>body{{margin:0;font-family:-apple-system,sans-serif;background:#0c0d14;color:#eef0f8;display:flex;align-items:center;justify-content:center;min-height:100vh;padding:24px}}
        .box{{max-width:680px;width:100%;background:#151724;border:1px solid #2a2e45;border-radius:14px;padding:24px}}
        pre{{background:#0a0b10;border:1px solid #2a2e45;border-radius:10px;padding:12px;font-size:12px;max-height:240px;overflow:auto;color:#b7c0de}}
        .bar{{height:8px;border-radius:999px;background:linear-gradient(90deg,#e07a5f,#7c6df0,#3ddc97);animation:p 2s infinite}}
        @keyframes p{{0%{{opacity:.5}}50%{{opacity:1}}100%{{opacity:.5}}}}</style>
        <script>fetch('http://127.0.0.1:{app_port}/api/info').then(r=>{{if(r.ok)location.href='http://127.0.0.1:{app_port}'}}).catch(()=>{{}});</script>
        </head><body><div class="box">
        <h2>Setting up Erteash Stem Extractor V2…</h2>
        <p style="color:#98a0be">First-time setup installs Python 3.12, FFmpeg, and the AI engine (~2–4 minutes). This page will open the app automatically when ready.</p>
        <div class="bar"></div><pre>{tail or "Starting setup..."}</pre></div></body></html>"""
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

http.server.HTTPServer(("127.0.0.1", setup_port), Handler).serve_forever()
PY
    SETUP_SERVER_PID=$!
    sleep 0.4
    open "http://127.0.0.1:${SETUP_PORT}/" || true
  fi
}

# 3. First-time setup (runs automatically without needing Terminal, Homebrew, or Python)
if [ ! -x "$VENV_DIR/bin/erteash-stems" ]; then
  notify "First-time setup started (~2-4 minutes). Opening progress window..."
  start_setup_status_page
  {
    echo "=== First-time setup started at $(date) ==="

    if ! command -v uv >/dev/null 2>&1; then
      echo "Installing portable uv..."
      curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$BIN_DIR" sh
    fi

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

    echo "Provisioning Python 3.12 and installing AI dependencies..."
    uv venv --python 3.12 "$VENV_DIR"
    uv pip install --python "$VENV_DIR/bin/python" --no-cache "${APP_SOURCE}[desktop]" \
      || uv pip install --python "$VENV_DIR/bin/python" --no-cache "$APP_SOURCE"
    echo "=== Setup finished at $(date) ==="
  } >>"$LOG_FILE" 2>&1 || alert_error "First-time setup failed. Please check your internet connection and try again."
  notify "Setup complete! Launching Studio UI..."
fi

# 4. Launch native window if pywebview is available, else background server + browser
cd "$APP_SUPPORT"
if "$VENV_DIR/bin/python" -c "import webview" >/dev/null 2>&1; then
  cleanup
  exec "$VENV_DIR/bin/erteash-stems" ui --host 127.0.0.1 --port "$PORT" --native >>"$LOG_FILE" 2>&1
fi

nohup "$VENV_DIR/bin/erteash-stems" ui --host 127.0.0.1 --port "$PORT" --no-open >>"$LOG_FILE" 2>&1 &

for _ in $(seq 1 60); do
  if curl -fsS "${URL}/api/info" >/dev/null 2>&1; then
    open "$URL"
    exit 0
  fi
  sleep 0.5
done

alert_error "Server did not start in time."
