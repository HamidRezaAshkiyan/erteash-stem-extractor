#!/usr/bin/env python3
"""Build modular offline AI model pack ZIPs for Erteash Stem Extractor releases.

Packs all 6 studio AI models into 3 independent ZIP files (each < 2 GiB for GitHub Releases):
  - pack1: erteash-models-pack1-standard-fast.zip   (Standard Studio BS-RoFormer 1297 + Fast MDX-NET)
  - pack2: erteash-models-pack2-ultra-dereverb.zip  (Ultra Ensemble Mel-Band Kim FT + Vocal De-Reverb)
  - pack3: erteash-models-pack3-karaoke-4stem.zip   (Karaoke Mel-Band RoFormer + 4-Stem Demucs v4)
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

from erteash_stems.config import (
    DEREVERB_MODEL_FILENAME,
    MODE_SPECS,
    PRESET_SPECS,
    QualityPreset,
    SeparationMode,
)

GITHUB_ASSET_LIMIT_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB hard limit on GitHub Releases
BINARY_STORE_EXTENSIONS = frozenset({".ckpt", ".onnx", ".th", ".pth", ".safetensors", ".bin"})
ALLOWED_PACK_EXTENSIONS = frozenset({".ckpt", ".onnx", ".th", ".pth", ".safetensors", ".yaml", ".yml", ".json"})


@dataclass(frozen=True)
class ModelPackSpec:
    pack_id: str
    zip_filename: str
    title: str
    title_fa: str
    description: str
    models: tuple[str, ...]


MODEL_PACKS: dict[str, ModelPackSpec] = {
    "pack1": ModelPackSpec(
        pack_id="pack1",
        zip_filename="erteash-models-pack1-standard-fast.zip",
        title="Pack 1 — Standard Studio & Fast Preview",
        title_fa="بسته ۱ — کیفیت استودیویی استاندارد و حالت سریع",
        description=(
            "Includes BS-RoFormer 1297 (Standard Studio vocal/instrumental separation) "
            "and UVR-MDX-NET Inst HQ 3 (Fast Preview)."
        ),
        models=(
            PRESET_SPECS[QualityPreset.HIGH].models[0],
            PRESET_SPECS[QualityPreset.FAST].models[0],
        ),
    ),
    "pack2": ModelPackSpec(
        pack_id="pack2",
        zip_filename="erteash-models-pack2-ultra-dereverb.zip",
        title="Pack 2 — Ultra Ensemble Add-on & Vocal De-Reverb",
        title_fa="بسته ۲ — بالاترین کیفیت (آنسمبل) و حذف ریورب وکال",
        description=(
            "Includes Mel-Band RoFormer Kim FT (combines with Pack 1's BS-RoFormer 1297 for Ultra mode) "
            "and Mel-Band RoFormer De-Reverb (19.17 dB SDR dry vocal cleanup)."
        ),
        models=(
            "mel_band_roformer_kim_ft_unwa.ckpt",
            DEREVERB_MODEL_FILENAME,
        ),
    ),
    "pack3": ModelPackSpec(
        pack_id="pack3",
        zip_filename="erteash-models-pack3-karaoke-4stem.zip",
        title="Pack 3 — Karaoke & 4-Stem (Demucs v4)",
        title_fa="بسته ۳ — حالت کارائوکه و تفکیک ۴ لاین (درامز، بیس، سازها، وکال)",
        description=(
            "Includes Mel-Band RoFormer Karaoke (keeps backing vocals/harmonies) "
            "and Demucs v4 Fine-Tuned (htdemucs_ft.yaml + 4 weight checkpoints for 4-stem separation)."
        ),
        models=(
            MODE_SPECS[SeparationMode.KARAOKE].models[0],
            MODE_SPECS[SeparationMode.FOUR_STEM].models[0],
        ),
    ),
}


def build_pack_readme(spec: ModelPackSpec, filenames: list[str]) -> str:
    file_lines = "\n".join(f"  - {name}" for name in filenames)
    return (
        f"Erteash Stem Extractor — {spec.title}\n"
        f"{spec.title_fa}\n"
        f"{'=' * 68}\n\n"
        f"{spec.description}\n\n"
        f"Included files:\n{file_lines}\n\n"
        "HOW TO INSTALL (Option 1 — Recommended, 1-Click in App):\n"
        "  1. Open Erteash Stem Extractor.\n"
        "  2. Click 'Import Model Pack (.zip)' (وارد کردن بسته مدل).\n"
        "  3. Select this .zip file — models become ready offline immediately.\n\n"
        "HOW TO INSTALL (Option 2 — Manual Extract):\n"
        "  Windows: Extract all files inside this .zip into:\n"
        "           %LOCALAPPDATA%\\ErteashStemExtractor\\models\\\n"
        "  macOS:   Extract all files inside this .zip into:\n"
        "           ~/Library/Application Support/ErteashStemExtractor/models/\n"
    )


def download_pack_models(spec: ModelPackSpec, staging_dir: Path) -> None:
    """Use audio-separator's official downloader so all paired .yaml/.th/metadata files are staged."""
    from audio_separator.separator import Separator

    staging_dir.mkdir(parents=True, exist_ok=True)
    sep = Separator(
        log_level=logging.INFO,
        model_file_dir=str(staging_dir),
        output_dir=str(staging_dir),
    )
    for model_filename in spec.models:
        print(f"[{spec.pack_id}] Downloading model files for: {model_filename}", flush=True)
        sep.download_model_files(model_filename)


def create_pack_zip(spec: ModelPackSpec, source_dir: Path, output_dir: Path) -> Path:
    """Package staged model files in `source_dir` into `output_dir / spec.zip_filename`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / spec.zip_filename

    files = sorted(
        p
        for p in source_dir.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_PACK_EXTENSIONS
    )
    if not files:
        raise RuntimeError(f"No model files found in {source_dir} for {spec.pack_id}")

    readme_text = build_pack_readme(spec, [f.name for f in files])

    with zipfile.ZipFile(zip_path, mode="w", allowZip64=True) as zf:
        zf.writestr("PACK_README.txt", readme_text, compress_type=zipfile.ZIP_DEFLATED)
        for file_path in files:
            compress = (
                zipfile.ZIP_STORED
                if file_path.suffix.lower() in BINARY_STORE_EXTENSIONS
                else zipfile.ZIP_DEFLATED
            )
            zf.write(file_path, arcname=file_path.name, compress_type=compress)

    size_bytes = zip_path.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    print(f"[{spec.pack_id}] Created {zip_path.name} ({size_mb:.1f} MB, {len(files)} files)", flush=True)

    if size_bytes >= GITHUB_ASSET_LIMIT_BYTES:
        raise RuntimeError(
            f"{zip_path.name} is {size_bytes} bytes, exceeding GitHub Releases 2 GiB limit!"
        )
    return zip_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and package the 3 modular offline model pack ZIPs for Erteash Stem Extractor."
    )
    parser.add_argument(
        "--pack",
        choices=["pack1", "pack2", "pack3", "all"],
        default="all",
        help="Which model pack to build (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dist/model-packs"),
        help="Directory where ZIP files will be written (default: dist/model-packs).",
    )
    parser.add_argument(
        "--keep-staging",
        type=Path,
        default=None,
        help="Optional persistent directory for staging downloaded models.",
    )
    args = parser.parse_args(argv)

    pack_ids = ["pack1", "pack2", "pack3"] if args.pack == "all" else [args.pack]

    for pack_id in pack_ids:
        spec = MODEL_PACKS[pack_id]
        if args.keep_staging:
            staging_dir = args.keep_staging / pack_id
            download_pack_models(spec, staging_dir)
            create_pack_zip(spec, staging_dir, args.output_dir)
        else:
            with tempfile.TemporaryDirectory(prefix=f"erteash_{pack_id}_") as tmp:
                staging_dir = Path(tmp)
                download_pack_models(spec, staging_dir)
                create_pack_zip(spec, staging_dir, args.output_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())
