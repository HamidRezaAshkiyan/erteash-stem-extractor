# AGENTS.md — Erteash Stem Extractor v2.0

## Overview
Offline studio-grade audio stem extractor (`BS-RoFormer`, `Mel-Band RoFormer`, `UVR-MDX-NET`, `Demucs v4`) built to feed **Erteash Studio V2**. Provides a scriptable Typer CLI (`erteash-stems`), a bilingual Persian RTL / English FastAPI Web UI with real-time SSE progress and synchronized 3-stem A/B playback, an optional native `pywebview` desktop window, Watch Folder automation, and one-click macOS `.dmg` / Windows `Setup.exe` installers.

## Tech Stack & Requirements
- **Language / Runtime:** Python `>=3.10,<3.13` (PyTorch / `audio-separator` wheels do not support Python 3.14+)
- **System Dependencies:** `ffmpeg` and `ffprobe` on `PATH`
- **Build System:** `hatchling>=1.25.0` (`pyproject.toml`, `src/` layout)
- **Core Packages:** `audio-separator[cpu]`, `torch`, `torchaudio`, `numpy<2.3`, `scipy`, `soundfile`, `mutagen`, `pillow`, `typer`, `rich`, `fastapi`, `uvicorn[standard]`, `python-multipart`
- **Optional Extras:** `desktop` (`pywebview>=5.0`), `dev` (`pytest>=8.0.0`, `httpx>=0.27.0`)
- **Acceleration:** Auto-detects CUDA → Apple Silicon MPS → CPU

## Repository Structure
```text
erteash-stem-extractor/
├── pyproject.toml                   # Hatchling config & `erteash-stems` CLI entry point
├── src/erteash_stems/
│   ├── cli.py                       # Typer CLI (extract, ui, watch, doctor, models, prefetch)
│   ├── config.py                    # Presets (high/ultra/fast), modes (vocal_inst/karaoke/four_stem), ExtractOptions
│   ├── pipeline.py                  # Batch orchestration, resume (--skip-existing), error isolation, batch-report.json
│   ├── separator.py                 # audio-separator wrapper, 2-model ensemble blending, optional vocal de-reverb
│   ├── audio_io.py                  # Float32 I/O, -14 LUFS demo normalization, -1.0 dBFS ceiling, chorus demo window
│   ├── audio_analysis.py            # Pure NumPy/SciPy BPM & musical key estimation + source quality guardrails
│   ├── metadata.py                  # Mutagen ID3 tag parsing & embedded cover extraction
│   ├── manifest.py                  # Generates Erteash Studio V2 bulk-manifest.csv & bulk-manifest.json
│   ├── slugify.py                   # Persian/Unicode & ASCII track slug generation
│   ├── watcher.py                   # Inbox -> Outbox watch folder loop
│   ├── desktop.py                   # Native pywebview launcher with clean server shutdown
│   └── web/
│       ├── server.py                # FastAPI app, SSE progress stream, demo re-cutter, metadata/cover editor
│       └── static/index.html        # Bilingual FA (RTL) / EN (LTR) single-page Studio UI
├── scripts/
│   ├── setup.sh                     # macOS/Linux one-command venv setup
│   └── prepare_offline_bundle.py    # Prefetches checkpoints for offline installers
├── installers/
│   ├── macos/                       # launcher.sh (and dmg packaging)
│   └── windows/                     # Inno Setup (.iss), bootstrap.ps1, VBScript launcher
├── models/                          # Local model checkpoints & download_checks.json
└── tests/                           # pytest suite (9 test modules covering DSP, CLI, web, desktop, offline, watcher)
```

## Architecture & Key Flows
1. **Separation Engine (`separator.py` + `config.py`):**
   - `vocal_inst`: `high` (`BS-RoFormer 1297`), `ultra` (float32 2-model ensemble: `BS-RoFormer 1297` + `Mel-Band RoFormer Kim FT`), or `fast` (`UVR-MDX-NET-Inst_HQ_3.onnx`).
   - `karaoke`: `Mel-Band RoFormer Karaoke` (removes lead vocal, keeps backing harmonies).
   - `four_stem`: `Demucs v4 Fine-Tuned` (`htdemucs_ft.yaml`) exporting Vocals, Drums, Bass, Other + combined Instrumental.
   - Optional `--dereverb` pass uses `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt`.
2. **Batch Pipeline (`pipeline.py`):** Discovers supported audio files, extracts ID3 tags/covers, runs BPM/key DSP if tags are missing, separates stems, exports 24-bit WAV/FLAC or 320kbps MP3 (`<slug>-full`, `-inst`, `-vocal`), cuts frame-aligned 30s chorus demos (`-demo-*` normalized to `-14 LUFS`), and writes `bulk-manifest.{csv,json}` + `batch-report.json`.
3. **Web UI & Desktop (`web/server.py`, `desktop.py`):** Serves `http://127.0.0.1:8765`, streams per-track progress via SSE, supports inline metadata/pricing/cover editing, and sub-second 30s demo re-cutting without re-running AI separation.

## Development & Commands
```bash
# Setup (Python 3.10–3.12 required)
bash scripts/setup.sh && source .venv/bin/activate
# Or manual:
python3.12 -m venv .venv && source .venv/bin/activate
pip install --no-cache-dir -e ".[dev]"

# Diagnostics & models
erteash-stems doctor
erteash-stems models

# CLI extraction & UI
erteash-stems extract "./my-song.mp3" -o ./output
erteash-stems extract ./raw-music -o ./export --recursive --quality ultra --format flac
erteash-stems watch ./inbox -o ./outbox
erteash-stems ui

# Tests
pytest -v
```

## Configuration & Environment
- `ERTEASH_MODEL_DIR` — Override model checkpoint cache directory (defaults to repo-local `models/` when `pyproject.toml` is present, else `~/.cache/erteash-stems/models`).
- `ERTEASH_EXPORT_DIR` — Override default desktop export directory (defaults to `~/Desktop/Erteash-Exports`).
- `ERTEASH_OFFLINE` — Set to `1`/`true` to forbid network downloads and require pre-cached models.

## Conventions & Gotchas
- **Strict Python version ceiling:** Keep `requires-python = ">=3.10,<3.13"` and `numpy<2.3.0`; newer Python/NumPy breaks PyTorch/`audio-separator` wheels.
- **Scriptable exit codes:** `extract` returns `0` (all ok/skipped), `1` (partial/total track failures — still completes other tracks), `2` (no supported audio files found). Preserve this contract.
- **Erteash Studio V2 compatibility:** Output filenames (`<slug>-full`, `<slug>-inst`, `<slug>-vocal`, `<slug>-demo-*`, `<slug>-cover.jpg`) and `bulk-manifest.{csv,json}` columns must stay aligned with `erteash-studio-v2`'s `scripts/bulk-import.ts` and `/panel` stem grouper.
- **Never commit large checkpoints or `jobs/` uploads:** `models/*.ckpt` and `jobs/` contain local artifacts/uploads.
