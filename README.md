# Erteash Stem Extractor

Studio-grade, offline **vocal & instrumental stem extractor** built for **Erteash Studio V2**. Designed to run locally on your own machines (Apple Silicon M1/M2/M3/M4 via MPS, NVIDIA CUDA GPUs, or CPU) and batch-produce ready-to-upload stems, chorus demo clips, cover art, and Erteash Studio V2 bulk import manifests.

---

## Features

- **SOTA Studio Separation Quality**:
  - `high` *(default)*: **BS-RoFormer 1297** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`, ~12.98 dB SDR) — clean, artifact-free vocals and instrumentals.
  - `ultra`: **2-Model RoFormer Ensemble** (`BS-RoFormer 1297` + `Mel-Band RoFormer Kim FT`) blended in float32 for maximum offline quality (~2× slower; ideal for overnight runs).
  - `fast`: **MDX-NET Inst HQ 3** (ONNX) — rapid previews and drafts.
- **24-Bit Studio Audio Export**:
  - Outputs 44.1 kHz / 24-bit PCM WAV (`-full.wav`, `-inst.wav`, `-vocal.wav`) with `-1.0 dBFS` peak safety ceiling to prevent clipping.
  - Also supports `--format flac` (24-bit lossless, ~50% smaller) and `--format mp3` (320 kbps CBR).
- **Smart 30s Chorus Demo Clips**:
  - Automatically scans track energy to pick the loudest 30-second chorus section and exports frame-aligned `-demo-full`, `-demo-inst`, and `-demo-vocal` clips with smooth fade-in/fade-out.
- **Metadata & Cover Art Extraction**:
  - Reads ID3/MP4/FLAC tags (`title`, `artist` → `singer`, `album`, `year`, `bpm`, `durationSec`) with `Artist - Title` filename fallback.
  - Extracts embedded artwork to `<slug>-cover.jpg` (normalized RGB JPEG).
- **Direct Erteash Studio V2 Integration**:
  - Generates `bulk-manifest.csv` (UTF-8 BOM for Persian Excel) and `bulk-manifest.json` matching `erteash-studio-v2/src/lib/bulk-import.ts` and `npm run import:bulk`.
- **Scriptable Batch CLI + Local Web UI**:
  - Resume interrupted batches automatically (`--skip-existing`), isolate per-track errors, emit machine-readable `--json` reports, and inspect stems with a synchronized **Full / Instrumental / Vocal A/B player** in the local Web UI.

---

## Requirements

- **Python 3.10 – 3.12** *(Note: PyTorch / `audio-separator` wheels do not yet support Python 3.14+)*
- **FFmpeg & FFprobe** (`brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Ubuntu/Debian)
- **Hardware**: Apple Silicon Mac (MPS acceleration), NVIDIA GPU (CUDA), or multi-core CPU.
- **Disk Space**: ~2.2–2.6 GB one-time for `.venv` + default BS-RoFormer model (~3.5 GB if also using `ultra`).

---

## Easy Desktop Installers (No Terminal Required)

If you want to give this app to someone without terminal knowledge, use the **one-click macOS or Windows installers**:

### macOS (`Erteash-Stem-Extractor-macOS.dmg`)
1. Open `Erteash-Stem-Extractor-macOS.dmg` and drag **Erteash Stem Extractor** into **Applications**.
2. Double-click **Erteash Stem Extractor** *(on first launch, right-click → **Open** if macOS Gatekeeper asks)*.
3. On first launch only, it automatically downloads portable Python 3.12, FFmpeg, and the AI engine (~2–4 minutes) and then opens the Studio Web UI in your browser.
4. Click **Browse…** to pick a music folder (or drag-and-drop songs), choose quality, and click **Start Batch Extraction**. Click **Quit App** when done.

> **Build the `.dmg` locally on macOS**:
> ```bash
> bash installers/macos/build_dmg.sh
> # Output: dist/Erteash-Stem-Extractor-macOS.dmg
> ```

### Windows (`Erteash-Stem-Extractor-Windows-Setup.exe`)
1. Double-click `Erteash-Stem-Extractor-Windows-Setup.exe` and follow the standard Next → Install wizard (adds Start Menu & Desktop shortcuts, no admin privileges required).
2. Double-click **Erteash Stem Extractor** on the Desktop.
3. On first launch only, a status window automatically installs portable Python 3.12, FFmpeg, and PyTorch (automatically enabling **NVIDIA CUDA** if an NVIDIA GPU is detected!) and opens the Studio Web UI in your browser.

> **Build BOTH macOS `.dmg` and Windows `Setup.exe` automatically**:
> Go to **Actions → Build macOS & Windows Installers → Run workflow** on GitHub (or push a tag like `git tag v1.0.0 && git push origin v1.0.0`) to download both installers directly from GitHub Actions / Releases.

---

## Installation (Developer / CLI)

### macOS / Linux (One-Command Setup)

```bash
git clone https://github.com/HamidRezaAshkiyan/erteash-stem-extractor.git
cd erteash-stem-extractor
bash scripts/setup.sh
source .venv/bin/activate
```

### Manual Setup (macOS / Linux / Windows)

```bash
# 1. Create a Python 3.12 virtual environment
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install package (without keeping pip wheel cache to save disk space)
pip install --no-cache-dir -e ".[dev]"

# 3. Verify Python, FFmpeg, and GPU/MPS acceleration
erteash-stems doctor
```

> **NVIDIA GPU (Windows/Linux CUDA)**: If you have an NVIDIA GPU, install the CUDA build of PyTorch inside `.venv` first (e.g., `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124`) before `pip install -e .`.

---

## How to Use

### 1. Extract a Single Song

```bash
erteash-stems extract "./my-song.mp3" -o ./output
```

Produces inside `./output`:
- `<slug>-full.wav` (24-bit / 44.1 kHz master)
- `<slug>-inst.wav` (24-bit / 44.1 kHz instrumental)
- `<slug>-vocal.wav` (24-bit / 44.1 kHz vocal stem)
- `<slug>-demo-full.wav`, `<slug>-demo-inst.wav`, `<slug>-demo-vocal.wav` (30s chorus clips with fades)
- `<slug>-cover.jpg` (if embedded artwork exists)
- `bulk-manifest.csv` & `bulk-manifest.json` (ready for Erteash Studio V2)
- `batch-report.json` (timings & status per track)

### 2. Batch Process a Folder of Music (Scriptable)

```bash
# Process all tracks in a folder (including subfolders) with BS-RoFormer 1297
erteash-stems extract ./raw-music-folder -o ./erteash-export --recursive

# Maximum studio quality (2-model BS-RoFormer + Mel-Band RoFormer ensemble)
erteash-stems extract ./raw-music-folder -o ./erteash-export --quality ultra

# Save ~50% disk space while keeping 100% lossless 24-bit quality
erteash-stems extract ./raw-music-folder -o ./erteash-export --format flac

# Machine-readable JSON output for shell scripting / automation
erteash-stems extract ./raw-music-folder -o ./erteash-export --json > run.json
```

**Resuming Interrupted Runs**: `--skip-existing` is enabled by default. If a 100-song batch stops halfway, just run the exact same command again — already-processed tracks are skipped automatically. Use `--force` to overwrite existing outputs.

**Exit Codes (for scripting)**:
- `0`: All tracks succeeded (or were skipped because outputs already existed)
- `1`: One or more tracks failed (see `batch-report.json` for details; other tracks still completed)
- `2`: No supported audio files found in inputs

### 3. Launch the Local Studio Web UI

```bash
erteash-stems ui
# Opens http://127.0.0.1:8765
```

In the Web UI you can:
- Drag and drop audio files **or** enter a local folder path (avoids copying large libraries).
- Choose `High` / `Ultra` / `Fast` quality and `WAV` / `FLAC` / `MP3` format.
- Monitor real-time per-track progress via Server-Sent Events (SSE).
- Use the **synchronized 3-stem A/B player** to switch between **Full / Instrumental / Vocal** at the exact same timestamp before uploading to the website.
- Download `bulk-manifest.csv` and `bulk-manifest.json` directly.

### 4. Other Useful Commands

```bash
# Check environment, FFmpeg, PyTorch MPS/CUDA, and free disk space
erteash-stems doctor

# List presets, model filenames, and cache status
erteash-stems models
```

---

## Uploading Outputs to Erteash Studio V2

### Option A: CLI Bulk Import (`npm run import:bulk`)

```bash
# 1. Copy exported audio & cover files into erteash-studio-v2/public/audio/
cp ./erteash-export/*.wav ./erteash-export/*.jpg /path/to/erteash-studio-v2/public/audio/

# 2. Import the generated manifest directly into Erteash Studio V2 database
cd /path/to/erteash-studio-v2
npm run import:bulk -- /path/to/erteash-export/bulk-manifest.json
# Or use the Excel-editable CSV:
npm run import:bulk -- /path/to/erteash-export/bulk-manifest.csv
```

### Option B: Admin Panel Upload (`/panel`)

1. Open `/panel` in **Erteash Studio V2**.
2. Upload the generated `<slug>-full.wav`, `<slug>-inst.wav`, `<slug>-vocal.wav`, and `<slug>-cover.jpg` files — Erteash Studio V2's smart stem grouper automatically pairs them by `<slug>`.
3. Or upload `bulk-manifest.csv` / `bulk-manifest.json` to populate titles, singers, albums, durations, and prices in one click.

---

## Running Tests

```bash
source .venv/bin/activate
pytest -v
```
