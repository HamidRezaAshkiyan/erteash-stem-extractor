"""Tests for metadata extraction, 24-bit WAV export, peak safety, and smart 30s demos."""

from pathlib import Path

import numpy as np
import soundfile as sf

from erteash_stems.audio_io import (
    apply_peak_safety,
    export_audio_file,
    export_demo_clip,
    find_best_demo_window,
)
from erteash_stems.config import OutputFormat
from erteash_stems.metadata import extract_metadata


def test_peak_safety_limits_clipping() -> None:
    hot = np.array([[1.5, -1.5], [0.5, -0.5]], dtype=np.float32)
    safe = apply_peak_safety(hot, ceiling_db=-1.0)
    expected_ceiling = 10.0 ** (-1.0 / 20.0)
    assert float(np.max(np.abs(safe))) <= expected_ceiling + 1e-5


def test_chorus_peak_detection_and_24bit_demo_export(tmp_path: Path) -> None:
    sr = 44100
    duration = 60
    t = np.linspace(0, duration, sr * duration, endpoint=False, dtype=np.float32)

    # Quiet intro/outro (0.05 amplitude), loud chorus between 22s and 45s (0.7 amplitude)
    env = np.full_like(t, 0.05)
    env[22 * sr : 45 * sr] = 0.70
    mono = env * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([mono, mono], axis=-1)

    start_sec, actual_dur = find_best_demo_window(stereo, sr, demo_duration_sec=15.0)
    assert 18.0 <= start_sec <= 32.0
    assert actual_dur == 15.0

    wav_out = tmp_path / "test-full.wav"
    export_audio_file(stereo, sr, wav_out, OutputFormat.WAV)
    info = sf.info(str(wav_out))
    assert info.subtype == "PCM_24"
    assert info.samplerate == sr
    assert info.channels == 2

    demo_out = tmp_path / "test-demo-full.wav"
    export_demo_clip(
        stereo, sr, demo_out, OutputFormat.WAV, start_sec=start_sec, duration_sec=actual_dur
    )
    demo_info = sf.info(str(demo_out))
    assert demo_info.subtype == "PCM_24"
    assert abs(demo_info.duration - 15.0) < 0.05


def test_filename_metadata_fallback(tmp_path: Path) -> None:
    sr = 44100
    wav_path = tmp_path / "Amir Rad - Mah o Mahtab.wav"
    sf.write(str(wav_path), np.zeros((sr * 2, 2), dtype=np.float32), sr)

    meta = extract_metadata(wav_path)
    assert meta.singer == "Amir Rad"
    assert meta.title == "Mah o Mahtab"
    assert meta.duration_sec == 2
