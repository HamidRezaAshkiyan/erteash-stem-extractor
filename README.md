# Erteash Stem Extractor v2.0

Studio-grade, offline **vocal, instrumental, karaoke & 4-stem extractor** built for **Erteash Studio V2**. Designed for both **non-technical desktop users** (Persian RTL + English UI, native desktop window, one-click macOS/Windows & Full Offline installers) and **studio power users** (batch CLI, Watch Folder, inline metadata/cover editor, waveform 30s demo picker).

---

## Features (V2)

- **Extra Studio Separation Modes**:
  - **Vocals & Instrumental** *(default)*:
    - **Standard Studio** (`BS-RoFormer 1297`, ~12.98 dB SDR)
    - **Maximum Quality** (`2-Model Ensemble: BS-RoFormer 1297 + Mel-Band RoFormer Kim FT`)
    - **Fast Preview** (`UVR-MDX-NET Inst HQ 3` ONNX)
  - **Karaoke Mode** (`Mel-Band RoFormer Karaoke`, removes lead vocals while keeping backing vocals/harmonies).
  - **4-Stem Mode** (`Demucs v4 Fine-Tuned / htdemucs_ft.yaml`, exports Vocals, Drums, Bass, Other + combined Instrumental).
  - **Optional Vocal De-Reverb** (`Mel-Band RoFormer De-Reverb`, 19.17 dB SDR dry vocal cleanup).
- **Non-Technical Desktop UX**:
  - **Persian (FA / RTL) & English (EN / LTR)** toggle, Simple Mode by default with collapsible Advanced Settings, and **Pro Model Names** always visible on hover/hints.
  - **Native Desktop Window** (`pywebview`, `--native`) with clean shutdown on close + browser fallback.
  - Visible **Desktop/Erteash-Exports** default output folder, **Open Output Folder** button, **Download All (.zip)**, **Cancel Batch**, **Recent Batches** history, and **Copy Diagnostics**.
  - **Full Offline Mode** (`--offline` / `ERTEASH_OFFLINE=1`, `erteash-stems prefetch`, `build_dmg.sh --offline`) + optional **Proxy URL** for restricted networks.
- **Studio Audio Guardrails & Analysis**:
  - **Auto BPM & Musical Key Detection** (pure NumPy/SciPy DSP) whenever ID3 tags are missing.
  - **Source Quality Guardrails**: flags low-bitrate (<192 kbps) or low-sample-rate (<44.1 kHz) source files.
  - **-14 LUFS Loudness Normalization** for demo clips + `-1.0 dBFS` peak safety ceiling + optional silence trimming.
- **Inline Metadata, Pricing, Cover Editor & Waveform 30s Demo Re-cutter**:
  - Edit Title, Singer, Album, Category, Emotion, Producer, BPM, Musical Key, Stem/Bundle Prices, and upload/replace Cover Art right in the UI to regenerate `bulk-manifest.csv` & `bulk-manifest.json`.
  - Drag the **30-second window** on the track waveform and click **Re-cut 30s Demo** to regenerate demo clips in <1 second without re-running AI separation.
- **Watch Folder ("Drop & Forget") Mode**:
  - Point `Inbox` → `Outbox` in the Web UI or via `erteash-stems watch ./inbox -o ./outbox` to automatically extract newly dropped songs.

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

### Windows — Offline Installer (No Models) + 3 Modular Model Packs *(Recommended for Offline PCs)*
1. Download **`Erteash-Stem-Extractor-Windows-Offline-Setup.exe`** from GitHub Releases and install it (includes portable Python 3.12, CPU PyTorch, FFmpeg, and the Desktop UI — **no internet required on first launch**).
2. Download whichever AI model pack `.zip`(s) you need from the same GitHub Release:
   - **`erteash-models-pack1-standard-fast.zip`** (~675 MB): Standard Studio (`BS-RoFormer 1297`) + Fast Preview (`UVR-MDX-NET Inst HQ 3`).
   - **`erteash-models-pack2-ultra-dereverb.zip`** (~1.74 GB): Ultra Ensemble add-on (`Mel-Band RoFormer Kim FT`, pairs with Pack 1) + Vocal De-Reverb (`Mel-Band RoFormer De-Reverb`).
   - **`erteash-models-pack3-karaoke-4stem.zip`** (~1.18 GB): Karaoke (`Mel-Band RoFormer Karaoke`) + 4-Stem (`Demucs v4 htdemucs_ft`).
3. Open **Erteash Stem Extractor**, click **Import Model Pack (.zip)** (`وارد کردن بسته مدل`), and select the downloaded `.zip` — or manually extract it into `%LOCALAPPDATA%\ErteashStemExtractor\models\`.

### Windows — Lightweight Online Installer (`Erteash-Stem-Extractor-Windows-Setup.exe`)
1. Double-click `Erteash-Stem-Extractor-Windows-Setup.exe` and follow the standard Next → Install wizard (adds Start Menu & Desktop shortcuts, no admin privileges required).
2. Double-click **Erteash Stem Extractor** on the Desktop.
3. On first launch only, a status window automatically installs portable Python 3.12, FFmpeg, and PyTorch (automatically enabling **NVIDIA CUDA** if an NVIDIA GPU is detected!) and opens the Studio Web UI in your browser.

> **Build all installers & model packs automatically**:
> Go to **Actions → Build macOS & Windows Installers → Run workflow** on GitHub (or push a tag like `git tag v2.1.0 && git push origin v2.1.0`) to build and publish the macOS DMG, Windows Online/Offline installers, and all 3 modular model pack ZIPs on GitHub Releases.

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
