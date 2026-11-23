"""Studio-grade audio I/O, peak-safe export, and smart 30s chorus demo slicing."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from erteash_stems.config import OutputFormat


def apply_peak_safety(
    audio: np.ndarray, ceiling_db: float = -1.0
) -> np.ndarray:
    """
    Scale down audio only if peak exceeds `ceiling_db` (e.g., -1.0 dBFS).
    Preserves full dynamic range when already below ceiling and prevents clipping.
    """
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 0.0:
        return audio
    ceiling_linear = 10.0 ** (ceiling_db / 20.0)
    if peak > ceiling_linear:
        return (audio * (ceiling_linear / peak)).astype(np.float32)
    return audio.astype(np.float32, copy=False)


def ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Ensure shape is (num_samples, 2) float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > 2:
        # Channels-first (2, N) -> (N, 2)
        arr = arr.T
    if arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    return arr


def load_audio_float32(audio_path: Path, target_sr: int = 44100) -> tuple[np.ndarray, int]:
    """
    Decode any audio file (MP3, M4A, FLAC, WAV, etc.) to stereo float32 at `target_sr`
    via ffmpeg -> float32 PCM pipe, guaranteeing consistent sample rate and format.
    """
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-ac",
        "2",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    raw = np.frombuffer(res.stdout, dtype=np.float32)
    if raw.size % 2 != 0:
        raw = raw[: raw.size - 1]
    stereo = raw.reshape(-1, 2).copy()
    return stereo, target_sr


def export_audio_file(
    audio: np.ndarray,
    sample_rate: int,
    dest_path: Path,
    fmt: OutputFormat,
    peak_ceiling_db: float = -1.0,
) -> Path:
    """
    Write stereo float32 audio to disk in studio quality:
      - WAV:  24-bit PCM (pcm_s24le)
      - FLAC: 24-bit lossless
      - MP3:  320 kbps CBR via ffmpeg libmp3lame
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    safe = apply_peak_safety(ensure_stereo(audio), ceiling_db=peak_ceiling_db)

    if fmt == OutputFormat.WAV:
        sf.write(str(dest_path), safe, sample_rate, subtype="PCM_24", format="WAV")
        return dest_path

    if fmt == OutputFormat.FLAC:
        sf.write(str(dest_path), safe, sample_rate, subtype="PCM_24", format="FLAC")
        return dest_path

    # MP3 320kbps via ffmpeg stdin
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        "-i",
        "pipe:0",
        "-codec:a",
        "libmp3lame",
        "-b:a",
        "320k",
        str(dest_path),
    ]
    subprocess.run(cmd, input=safe.astype("<f4").tobytes(), check=True)
    return dest_path


def find_best_demo_window(
    audio: np.ndarray,
    sample_rate: int,
    demo_duration_sec: float = 30.0,
) -> tuple[float, float]:
    """
    Find the highest-RMS-energy window of length `demo_duration_sec` (typically the chorus),
    avoiding the first/last 10% when the track is long enough.
    Returns (start_sec, actual_duration_sec).
    """
    stereo = ensure_stereo(audio)
    total_samples = stereo.shape[0]
    total_sec = total_samples / float(sample_rate)

    if total_sec <= demo_duration_sec or total_sec <= 0.1:
        return 0.0, total_sec

    # Compute 1-second RMS energy profile
    mono = np.mean(stereo, axis=1)
    hop = sample_rate  # 1 second frames
    num_frames = total_samples // hop
    if num_frames <= int(demo_duration_sec):
        return 0.0, min(demo_duration_sec, total_sec)

    trimmed = mono[: num_frames * hop].reshape(num_frames, hop)
    frame_energy = np.mean(trimmed * trimmed, axis=1)

    win_frames = max(1, int(round(demo_duration_sec)))
    # Rolling sum over window
    csum = np.concatenate([[0.0], np.cumsum(frame_energy)])
    window_energies = csum[win_frames:] - csum[:-win_frames]

    # Prefer interior chorus region (skip first 10% and last 10% if possible)
    margin = int(num_frames * 0.10)
    search_start = min(margin, max(0, len(window_energies) - 1))
    search_end = max(search_start + 1, len(window_energies) - margin)
    best_rel = int(np.argmax(window_energies[search_start:search_end]))
    best_start_sec = float(search_start + best_rel)

    actual_dur = min(demo_duration_sec, total_sec - best_start_sec)
    return best_start_sec, actual_dur


def slice_with_fades(
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    duration_sec: float,
    fade_in_sec: float = 1.5,
    fade_out_sec: float = 2.0,
) -> np.ndarray:
    """Slice `[start_sec, start_sec + duration_sec]` and apply smooth cosine fades."""
    stereo = ensure_stereo(audio)
    start_idx = max(0, int(round(start_sec * sample_rate)))
    end_idx = min(stereo.shape[0], int(round((start_sec + duration_sec) * sample_rate)))
    if end_idx <= start_idx:
        return stereo[:0].copy()

    clip = stereo[start_idx:end_idx].copy()
    n = clip.shape[0]

    fi_samples = min(int(round(fade_in_sec * sample_rate)), n // 3)
    fo_samples = min(int(round(fade_out_sec * sample_rate)), n // 3)

    if fi_samples > 1:
        t = np.linspace(0.0, np.pi * 0.5, fi_samples, dtype=np.float32)
        env = np.sin(t)[:, None]
        clip[:fi_samples] *= env

    if fo_samples > 1:
        t = np.linspace(0.0, np.pi * 0.5, fo_samples, dtype=np.float32)
        env = np.cos(t)[:, None]
        clip[n - fo_samples :] *= env

    return clip


def export_demo_clip(
    audio: np.ndarray,
    sample_rate: int,
    dest_path: Path,
    fmt: OutputFormat,
    start_sec: float,
    duration_sec: float,
    fade_in_sec: float = 1.5,
    fade_out_sec: float = 2.0,
    peak_ceiling_db: float = -1.0,
) -> Path:
    """Slice and export a frame-aligned demo preview clip."""
    clip = slice_with_fades(
        audio=audio,
        sample_rate=sample_rate,
        start_sec=start_sec,
        duration_sec=duration_sec,
        fade_in_sec=fade_in_sec,
        fade_out_sec=fade_out_sec,
    )
    return export_audio_file(
        audio=clip,
        sample_rate=sample_rate,
        dest_path=dest_path,
        fmt=fmt,
        peak_ceiling_db=peak_ceiling_db,
    )
