"""Tests for extra separation modes (Karaoke, 4-Stem, De-Reverb), offline mode, and cancellation."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from erteash_stems.config import (
    DEREVERB_MODEL_FILENAME,
    MODE_SPECS,
    PRESET_SPECS,
    ExtractOptions,
    OutputFormat,
    QualityPreset,
    SeparationMode,
)
from erteash_stems.pipeline import run_batch_extraction
from erteash_stems.separator import (
    OfflineModelMissingError,
    SeparatedStems,
    StemSeparatorEngine,
)


class _FakeFourStemEngine:
    resolved_device = "cpu"

    def separate(self, audio_path: Path, on_status=None) -> SeparatedStems:
        sr = 44100
        n = sr * 2
        z = np.zeros((n, 2), dtype=np.float32)
        return SeparatedStems(
            vocals=z + 0.1,
            instrumental=z + 0.3,
            sample_rate=sr,
            models_used=("htdemucs_ft.yaml",),
            extra_stems={
                "drums": z + 0.1,
                "bass": z + 0.1,
                "other": z + 0.1,
            },
        )

    def close(self) -> None:
        pass


def test_preset_and_mode_specs_have_friendly_and_pro_names() -> None:
    for spec in PRESET_SPECS.values():
        assert spec.friendly_label
        assert spec.friendly_label_fa
        assert spec.pro_name
    for mspec in MODE_SPECS.values():
        assert mspec.friendly_label
        assert mspec.friendly_label_fa
        assert mspec.pro_name


def test_engine_target_models_for_modes_and_dereverb(tmp_path: Path) -> None:
    karaoke = StemSeparatorEngine(
        mode=SeparationMode.KARAOKE, model_dir=tmp_path
    )
    assert "karaoke" in karaoke.target_models[0].lower()

    four = StemSeparatorEngine(
        mode=SeparationMode.FOUR_STEM, model_dir=tmp_path, dereverb_vocals=True
    )
    assert four.target_models == ("htdemucs_ft.yaml",)
    assert DEREVERB_MODEL_FILENAME in four.all_required_models


def test_offline_mode_raises_when_model_not_cached(tmp_path: Path) -> None:
    eng = StemSeparatorEngine(
        quality=QualityPreset.FAST, model_dir=tmp_path, offline_mode=True
    )
    with pytest.raises(OfflineModelMissingError, match="Offline mode is enabled"):
        eng.ensure_offline_models_ready()

    # Once cached on disk, check passes
    (tmp_path / eng.target_models[0]).write_bytes(b"cached-model")
    eng.ensure_offline_models_ready()


def test_four_stem_pipeline_exports_extra_stems(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    sr = 44100
    t = np.linspace(0, 2, sr * 2, endpoint=False, dtype=np.float32)
    stereo = np.stack([0.3 * np.sin(2 * np.pi * 220 * t)] * 2, axis=-1)
    sf.write(str(in_dir / "Artist - Four Stem Track.wav"), stereo, sr)

    opts = ExtractOptions(
        output_dir=out_dir,
        mode=SeparationMode.FOUR_STEM,
        output_format=OutputFormat.WAV,
        generate_demos=False,
    )
    report = run_batch_extraction([in_dir], opts, engine=_FakeFourStemEngine())  # type: ignore[arg-type]
    assert report.succeeded == 1
    assert report.mode == "four_stem"
    track = report.tracks[0]
    assert set(track.extra_stem_paths.keys()) == {"drums", "bass", "other"}
    for p in track.extra_stem_paths.values():
        assert Path(p).exists()


def test_cooperative_cancellation_stops_batch(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    sr = 44100
    stereo = np.zeros((sr * 2, 2), dtype=np.float32)
    sf.write(str(in_dir / "01 - Track One.wav"), stereo, sr)
    sf.write(str(in_dir / "02 - Track Two.wav"), stereo, sr)

    cancel = threading.Event()
    cancel.set()

    opts = ExtractOptions(output_dir=out_dir, generate_demos=False)
    report = run_batch_extraction(
        [in_dir], opts, engine=_FakeFourStemEngine(), cancel_event=cancel  # type: ignore[arg-type]
    )
    assert report.cancelled is True
    assert report.succeeded == 0
