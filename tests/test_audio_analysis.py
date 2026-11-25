"""Tests for auto BPM/Key detection, source quality guardrails, loudness normalization, and peaks."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from erteash_stems.audio_analysis import (
    compute_waveform_peaks,
    estimate_bpm,
    estimate_musical_key,
    inspect_source_quality,
)
from erteash_stems.audio_io import measure_lufs, normalize_loudness, trim_silence


def test_estimate_bpm_on_synthetic_120_bpm_pulse() -> None:
    sr = 44100
    dur = 8.0
    n = int(sr * dur)
    audio = np.zeros(n, dtype=np.float32)
    # Place short percussive bursts every 0.5 seconds (120 BPM)
    t_burst = np.arange(int(0.05 * sr)) / sr
    burst = (0.8 * np.exp(-t_burst * 45.0) * np.sin(2 * np.pi * 180.0 * t_burst)).astype(np.float32)
    for beat in range(16):
        start = int(beat * 0.5 * sr)
        end = min(n, start + burst.size)
        audio[start:end] += burst[: end - start]

    bpm = estimate_bpm(np.stack([audio, audio], axis=-1), sr)
    assert 115 <= bpm <= 125


def test_estimate_musical_key_major_and_minor() -> None:
    sr = 44100
    t = np.linspace(0, 4.0, sr * 4, endpoint=False, dtype=np.float32)

    # C major chord: C4 (261.63), E4 (329.63), G4 (392.00), C5 (523.25)
    c_maj = (
        0.35 * np.sin(2 * np.pi * 261.63 * t)
        + 0.25 * np.sin(2 * np.pi * 329.63 * t)
        + 0.25 * np.sin(2 * np.pi * 392.00 * t)
        + 0.15 * np.sin(2 * np.pi * 523.25 * t)
    ).astype(np.float32)
    assert estimate_musical_key(c_maj, sr) == "C"

    # A minor chord: A3 (220.0), C4 (261.63), E4 (329.63), A4 (440.0)
    a_min = (
        0.35 * np.sin(2 * np.pi * 220.0 * t)
        + 0.25 * np.sin(2 * np.pi * 261.63 * t)
        + 0.25 * np.sin(2 * np.pi * 329.63 * t)
        + 0.15 * np.sin(2 * np.pi * 440.0 * t)
    ).astype(np.float32)
    assert estimate_musical_key(a_min, sr) == "Am"


def test_source_quality_guardrails_lossless_vs_low_bitrate_mp3(tmp_path: Path) -> None:
    sr = 44100
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    stereo = np.stack([0.3 * np.sin(2 * np.pi * 440 * t)] * 2, axis=-1)

    wav_path = tmp_path / "studio.wav"
    sf.write(str(wav_path), stereo, sr, subtype="PCM_24")
    wav_q = inspect_source_quality(wav_path)
    assert wav_q.is_lossless is True
    assert wav_q.warnings == []

    mp3_path = tmp_path / "low_quality.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), "-b:a", "96k", str(mp3_path)],
        check=True,
    )
    mp3_q = inspect_source_quality(mp3_path)
    assert mp3_q.is_lossless is False
    assert mp3_q.bitrate_kbps is not None and mp3_q.bitrate_kbps < 192
    assert any("Low-bitrate" in w for w in mp3_q.warnings)


def test_loudness_normalization_and_trim_silence() -> None:
    sr = 44100
    t = np.linspace(0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
    # Quiet sine at ~ -26 dB
    quiet = np.stack([0.04 * np.sin(2 * np.pi * 440.0 * t)] * 2, axis=-1)
    before = measure_lufs(quiet, sr)
    normed = normalize_loudness(quiet, sr, target_lufs=-14.0, peak_ceiling_db=-1.0)
    after = measure_lufs(normed, sr)

    assert before < -20.0
    assert -15.5 <= after <= -12.5
    assert float(np.max(np.abs(normed))) <= 10 ** (-1.0 / 20.0) + 1e-4

    # Silence trimming
    pad = np.zeros((sr, 2), dtype=np.float32)
    padded = np.concatenate([pad, quiet, pad], axis=0)
    trimmed = trim_silence(padded, sr, threshold_db=-45.0, pad_sec=0.05)
    assert trimmed.shape[0] < padded.shape[0]
    assert trimmed.shape[0] >= quiet.shape[0]


def test_compute_waveform_peaks() -> None:
    sr = 44100
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    audio = np.sin(2 * np.pi * 220.0 * t) * np.linspace(0.1, 1.0, sr * 2)
    peaks = compute_waveform_peaks(audio, num_bins=100)
    assert len(peaks) == 100
    assert max(peaks) == 1.0
    assert peaks[-1] > peaks[0]
