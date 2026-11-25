#!/usr/bin/env python3
"""Pre-download AI models into ./models for building a Full Offline Installer bundle."""

from __future__ import annotations

import argparse
from pathlib import Path

from erteash_stems.config import QualityPreset, SeparationMode, default_model_cache_dir
from erteash_stems.separator import StemSeparatorEngine


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage AI separation models locally for 100% offline usage or offline installer builds."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=default_model_cache_dir(),
        help="Destination model directory (default: ./models).",
    )
    parser.add_argument(
        "--include-ultra",
        action="store_true",
        help="Also download the Mel-Band RoFormer Kim FT model for Ultra ensemble mode.",
    )
    parser.add_argument(
        "--include-karaoke",
        action="store_true",
        help="Also download the Mel-Band RoFormer Karaoke model.",
    )
    parser.add_argument(
        "--include-four-stem",
        action="store_true",
        help="Also download Demucs v4 Fine-Tuned (htdemucs_ft.yaml).",
    )
    parser.add_argument(
        "--include-dereverb",
        action="store_true",
        help="Also download Mel-Band RoFormer De-Reverb.",
    )
    parser.add_argument("--proxy", type=str, default=None, help="Optional HTTP/HTTPS proxy URL.")
    args = parser.parse_args()

    import tempfile

    targets: list[tuple[QualityPreset, SeparationMode, bool]] = [
        (QualityPreset.HIGH, SeparationMode.VOCAL_INST, args.include_dereverb),
    ]
    if args.include_ultra:
        targets.append((QualityPreset.ULTRA, SeparationMode.VOCAL_INST, False))
    if args.include_karaoke:
        targets.append((QualityPreset.HIGH, SeparationMode.KARAOKE, False))
    if args.include_four_stem:
        targets.append((QualityPreset.HIGH, SeparationMode.FOUR_STEM, False))

    args.model_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="erteash_offline_prep_") as tmpdir:
        for quality, mode, derev in targets:
            eng = StemSeparatorEngine(
                quality=quality,
                mode=mode,
                dereverb_vocals=derev,
                model_dir=args.model_dir,
                offline_mode=False,
                proxy_url=args.proxy,
            )
            for model_name in eng.all_required_models:
                if eng.is_model_cached(model_name):
                    print(f"[OK] Already cached: {model_name}")
                else:
                    print(f"[DL] Downloading {model_name} ...")
                    eng._get_separator(model_name, Path(tmpdir))
                    print(f"[OK] Cached: {model_name}")
            eng.close()

    print(f"\nOffline models staged in: {args.model_dir}")
    print("Build a Full Offline macOS DMG with: bash installers/macos/build_dmg.sh --offline")


if __name__ == "__main__":
    main()
