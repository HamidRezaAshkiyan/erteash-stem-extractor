#!/usr/bin/env bash
set -euo pipefail

# Builds `dist/Erteash Stem Extractor.app` and `dist/Erteash-Stem-Extractor-macOS.dmg`
# Pass `--offline` to bundle local ffmpeg/ffprobe and cached AI models inside the .app for Full Offline Mode.

OFFLINE_BUNDLE=0
for arg in "$@"; do
  if [ "$arg" = "--offline" ]; then
    OFFLINE_BUNDLE=1
  fi
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
APP_NAME="Erteash Stem Extractor"
APP_BUNDLE="$DIST_DIR/${APP_NAME}.app"
DMG_STAGING="$DIST_DIR/dmg_staging"
if [ "$OFFLINE_BUNDLE" -eq 1 ]; then
  DMG_PATH="$DIST_DIR/Erteash-Stem-Extractor-macOS-Offline.dmg"
else
  DMG_PATH="$DIST_DIR/Erteash-Stem-Extractor-macOS.dmg"
fi

echo "==> Building macOS App Bundle & DMG (offline=${OFFLINE_BUNDLE})..."
rm -rf "$APP_BUNDLE" "$DMG_STAGING" "$DMG_PATH"
mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources/app"

# 1. Copy application source (lightweight, excludes .venv / models / git)
cp "$ROOT_DIR/pyproject.toml" "$ROOT_DIR/README.md" "$APP_BUNDLE/Contents/Resources/app/"
cp -R "$ROOT_DIR/src" "$APP_BUNDLE/Contents/Resources/app/src"
find "$APP_BUNDLE/Contents/Resources/app" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

# 1b. Optional Full Offline Bundle: embed ffmpeg, ffprobe, and cached AI models
if [ "$OFFLINE_BUNDLE" -eq 1 ]; then
  echo "==> Embedding offline assets (ffmpeg/ffprobe + cached AI models)..."
  mkdir -p "$APP_BUNDLE/Contents/Resources/offline/bin" "$APP_BUNDLE/Contents/Resources/offline/models"
  for bin_name in ffmpeg ffprobe; do
    BIN_PATH="$(command -v "$bin_name" || true)"
    if [ -n "$BIN_PATH" ]; then
      cp -L "$BIN_PATH" "$APP_BUNDLE/Contents/Resources/offline/bin/$bin_name"
      chmod +x "$APP_BUNDLE/Contents/Resources/offline/bin/$bin_name"
    fi
  done
  if [ -d "$ROOT_DIR/models" ]; then
    cp "$ROOT_DIR/models/"*.ckpt "$APP_BUNDLE/Contents/Resources/offline/models/" 2>/dev/null || true
    cp "$ROOT_DIR/models/"*.onnx "$APP_BUNDLE/Contents/Resources/offline/models/" 2>/dev/null || true
    cp "$ROOT_DIR/models/"*.yaml "$APP_BUNDLE/Contents/Resources/offline/models/" 2>/dev/null || true
  fi
fi

# 2. Install launcher binary
cp "$ROOT_DIR/installers/macos/launcher.sh" "$APP_BUNDLE/Contents/MacOS/launch"
chmod +x "$APP_BUNDLE/Contents/MacOS/launch"

# 3. Generate macOS .icns app icon (if Pillow + iconutil available)
ICON_PYTHON="${ROOT_DIR}/.venv/bin/python"
if [ ! -x "$ICON_PYTHON" ]; then
  ICON_PYTHON="$(command -v python3 || true)"
fi

if [ -n "$ICON_PYTHON" ] && command -v iconutil >/dev/null 2>&1; then
  ICONSET="$DIST_DIR/AppIcon.iconset"
  mkdir -p "$ICONSET"
  "$ICON_PYTHON" - "$ICONSET" <<'PY' || true
import sys
from pathlib import Path
from PIL import Image, ImageDraw

iconset = Path(sys.argv[1])
base = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
draw = ImageDraw.Draw(base)

draw.rounded_rectangle([40, 40, 984, 984], radius=220, fill=(18, 20, 34, 255), outline=(124, 109, 240, 255), width=24)

bars = [
    (220, 420, 290, 604, (224, 122, 95, 255)),
    (340, 280, 410, 744, (224, 122, 95, 255)),
    (460, 190, 564, 834, (124, 109, 240, 255)),
    (614, 300, 684, 724, (61, 220, 151, 255)),
    (734, 410, 804, 614, (61, 220, 151, 255)),
]
for x1, y1, x2, y2, color in bars:
    draw.rounded_rectangle([x1, y1, x2, y2], radius=36, fill=color)

for size in (16, 32, 64, 128, 256, 512):
    base.resize((size, size), Image.Resampling.LANCZOS).save(iconset / f"icon_{size}x{size}.png")
    base.resize((size * 2, size * 2), Image.Resampling.LANCZOS).save(iconset / f"icon_{size}x{size}@2x.png")
PY
  if [ -f "$ICONSET/icon_512x512@2x.png" ]; then
    iconutil -c icns "$ICONSET" -o "$APP_BUNDLE/Contents/Resources/AppIcon.icns" || true
  fi
  rm -rf "$ICONSET"
fi

# 4. Write Info.plist
cat > "$APP_BUNDLE/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>Erteash Stem Extractor</string>
  <key>CFBundleDisplayName</key>
  <string>Erteash Stem Extractor</string>
  <key>CFBundleIdentifier</key>
  <string>studio.erteash.stem-extractor</string>
  <key>CFBundleVersion</key>
  <string>2.1.0</string>
  <key>CFBundleShortVersionString</key>
  <string>2.1.0</string>
  <key>CFBundleExecutable</key>
  <string>launch</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>LSMinimumSystemVersion</key>
  <string>12.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
PLIST

# 5. Package into drag-to-Applications DMG
mkdir -p "$DMG_STAGING"
cp -R "$APP_BUNDLE" "$DMG_STAGING/"
ln -s /Applications "$DMG_STAGING/Applications"

hdiutil create \
  -volname "$APP_NAME" \
  -srcfolder "$DMG_STAGING" \
  -ov \
  -format UDZO \
  "$DMG_PATH"

rm -rf "$DMG_STAGING"

echo ""
echo "==> Done!"
echo "  App Bundle: $APP_BUNDLE"
echo "  Installer:  $DMG_PATH"
