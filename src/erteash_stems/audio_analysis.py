"""Audio analysis: source quality inspection, auto BPM/Key detection, and waveform peaks."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from mutagen import File as MutagenFile
from scipy.signal import stft

LOSSLESS_CODECS: frozenset[str] = frozenset(
    {"flac", "alac", "wav", "aiff", "pcm_s16le", "pcm_s24le", "pcm_s32le", "pcm_f32le", "pcm_s16be", "pcm_s24be"}
)

# Krumhansl-Schmuckler tonal key profiles (C through B)
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)
_PITCH_CLASSES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "Eb",
    "E",
    "F",
    "F#",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)


@dataclass
class SourceQualityInfo:
    """Source audio technical profile and studio quality warnings."""

    codec: str = "unknown"
    bitrate_kbps: Optional[int] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    is_lossless: bool = False
    warnings: list[str] = field(default_factory=list)


def inspect_source_quality(audio_path: Path) -> SourceQualityInfo:
    """
    Inspect source audio codec, bitrate, sample rate, and channels via ffprobe
    (with mutagen fallback) and produce studio quality warnings when inputs are
    low-bitrate lossy files or low sample rate.
    """
    info = SourceQualityInfo()

    # 1. Try ffprobe first for exact stream info
    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,bit_rate,sample_rate,channels:format=bit_rate",
            "-of",
            "json",
            str(audio_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=15)
        data = json.loads(res.stdout)
        streams = data.get("streams") or []
        stream = streams[0] if streams else {}
        fmt = data.get("format") or {}

        codec = str(stream.get("codec_name") or "").lower()
        if codec:
            info.codec = codec

        sr_raw = stream.get("sample_rate")
        if sr_raw:
            info.sample_rate = int(sr_raw)

        ch_raw = stream.get("channels")
        if ch_raw:
            info.channels = int(ch_raw)

        br_raw = stream.get("bit_rate") or fmt.get("bit_rate")
        if br_raw:
            info.bitrate_kbps = int(round(int(br_raw) / 1000.0))
    except Exception:
        pass

    # 2. Fallback / supplement via mutagen
    if info.bitrate_kbps is None or info.sample_rate is None:
        try:
            mf = MutagenFile(str(audio_path))
            if mf is not None and getattr(mf, "info", None) is not None:
                minfo = mf.info
                if info.sample_rate is None and getattr(minfo, "sample_rate", None):
                    info.sample_rate = int(minfo.sample_rate)
                if info.channels is None and getattr(minfo, "channels", None):
                    info.channels = int(minfo.channels)
                if info.bitrate_kbps is None and getattr(minfo, "bitrate", None):
                    br = int(minfo.bitrate)
                    if br > 0:
                        info.bitrate_kbps = int(round(br / 1000.0))
        except Exception:
            pass

    ext = audio_path.suffix.lower().lstrip(".")
    if info.codec == "unknown" and ext:
        info.codec = ext

    info.is_lossless = (
        info.codec in LOSSLESS_CODECS
        or info.codec.startswith("pcm_")
        or ext in {"wav", "flac", "aiff", "aif"}
    )

    # Generate actionable quality warnings
    if not info.is_lossless and info.bitrate_kbps is not None and info.bitrate_kbps < 192:
        info.warnings.append(
            f"Low-bitrate source ({info.bitrate_kbps} kbps {info.codec.upper()}) — studio separation works best with 320 kbps MP3, FLAC, or WAV."
        )
    if info.sample_rate is not None and info.sample_rate < 44100:
        info.warnings.append(
            f"Low sample rate ({info.sample_rate} Hz) — recommended 44.1 kHz or higher."
        )
    if info.channels is not None and info.channels == 1:
        info.warnings.append("Mono source detected — output will be duplicated to stereo.")

    return info


def _to_mono_excerpt(
    audio: np.ndarray, sample_rate: int, max_seconds: float = 90.0
) -> np.ndarray:
    """Extract a centered mono excerpt up to `max_seconds` for fast DSP analysis."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        mono = np.mean(arr, axis=1)
    else:
        mono = arr

    max_samples = int(round(max_seconds * sample_rate))
    if mono.shape[0] > max_samples:
        start = (mono.shape[0] - max_samples) // 2
        mono = mono[start : start + max_samples]
    return mono


def estimate_bpm(
    audio: np.ndarray,
    sample_rate: int,
    min_bpm: int = 60,
    max_bpm: int = 180,
) -> int:
    """
    Estimate track tempo (BPM) using spectral-flux onset strength + autocorrelation.
    Returns an integer BPM clamped to [min_bpm, max_bpm] (fallback 100 if silent).
    """
    mono = _to_mono_excerpt(audio, sample_rate, max_seconds=60.0)
    if mono.size < sample_rate * 2 or float(np.max(np.abs(mono))) < 1e-5:
        return 100

    # Downsample by integer factor toward ~11025 Hz for fast STFT
    decim = max(1, int(round(sample_rate / 11025)))
    y = mono[::decim]
    sr = sample_rate / decim

    nperseg = 512
    noverlap = 256
    hop = nperseg - noverlap
    _, _, zxx = stft(y, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary=None)
    mag = np.abs(zxx)
    if mag.shape[1] < 16:
        return 100

    # Log-compressed spectral flux (positive half-wave rectified diff)
    log_mag = np.log1p(10.0 * mag)
    flux = np.maximum(0.0, np.diff(log_mag, axis=1)).mean(axis=0)
    flux = flux - np.mean(flux)
    if float(np.std(flux)) < 1e-7:
        return 100

    # Autocorrelation of onset envelope via FFT
    n = flux.shape[0]
    fft_len = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(flux, n=fft_len)
    acf = np.fft.irfft(spec * np.conj(spec), n=fft_len)[:n]

    fps = sr / hop
    min_lag = max(1, int(np.floor(fps * 60.0 / max_bpm)))
    max_lag = min(n - 1, int(np.ceil(fps * 60.0 / min_bpm)))
    if max_lag <= min_lag:
        return 100

    # Apply gentle perceptual prior centered around ~115 BPM to avoid octave errors
    lags = np.arange(min_lag, max_lag + 1)
    bpms = (60.0 * fps) / lags
    prior = np.exp(-0.5 * ((np.log2(bpms / 115.0)) / 0.85) ** 2)
    scored = acf[lags] * prior

    best_idx = int(np.argmax(scored))
    best_bpm = float(bpms[best_idx])
    return int(round(max(min_bpm, min(max_bpm, best_bpm))))


def estimate_musical_key(audio: np.ndarray, sample_rate: int) -> str:
    """
    Estimate musical key (e.g., 'Am', 'C', 'F#m') using STFT chromagram
    correlated against Krumhansl-Schmuckler major and minor tonal profiles.
    """
    mono = _to_mono_excerpt(audio, sample_rate, max_seconds=60.0)
    if mono.size < sample_rate or float(np.max(np.abs(mono))) < 1e-5:
        return "Am"

    # Downsample to ~11025 Hz for clean low/mid harmonic resolution
    decim = max(1, int(round(sample_rate / 11025)))
    y = mono[::decim]
    sr = sample_rate / decim

    nperseg = 4096
    if y.shape[0] < nperseg:
        return "Am"

    freqs, _, zxx = stft(y, fs=sr, nperseg=nperseg, noverlap=nperseg // 2, boundary=None)
    power = np.mean(np.abs(zxx) ** 2, axis=1)

    # Restrict to musical pitch range ~65 Hz (C2) .. 2100 Hz (C7)
    mask = (freqs >= 65.0) & (freqs <= 2100.0)
    valid_freqs = freqs[mask]
    valid_power = power[mask]
    if valid_freqs.size == 0 or float(np.sum(valid_power)) <= 0.0:
        return "Am"

    # Map FFT bins to 12 pitch classes (C=0 .. B=11)
    midi = 69.0 + 12.0 * np.log2(valid_freqs / 440.0)
    pitch_classes = np.mod(np.round(midi).astype(int), 12)
    chroma = np.zeros(12, dtype=np.float64)
    for pc in range(12):
        chroma[pc] = float(np.sum(valid_power[pitch_classes == pc]))

    if float(np.std(chroma)) < 1e-12:
        return "Am"

    best_score = -1e9
    best_key = "Am"

    for tonic in range(12):
        maj_prof = np.roll(_MAJOR_PROFILE, tonic)
        min_prof = np.roll(_MINOR_PROFILE, tonic)

        maj_corr = float(np.corrcoef(chroma, maj_prof)[0, 1])
        min_corr = float(np.corrcoef(chroma, min_prof)[0, 1])

        if maj_corr > best_score:
            best_score = maj_corr
            best_key = _PITCH_CLASSES[tonic]
        if min_corr > best_score:
            best_score = min_corr
            best_key = f"{_PITCH_CLASSES[tonic]}m"

    return best_key


def compute_waveform_peaks(audio: np.ndarray, num_bins: int = 240) -> list[float]:
    """
    Compute `num_bins` normalized [0.0, 1.0] peak amplitudes across the track
    for rendering a lightweight interactive waveform bar in the Web UI.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0 or num_bins <= 0:
        return []
    mono = np.mean(np.abs(arr), axis=1) if arr.ndim == 2 else np.abs(arr)
    total = mono.shape[0]
    if total < num_bins:
        peak = float(np.max(mono)) or 1.0
        return [round(float(v / peak), 4) for v in mono]

    edges = np.linspace(0, total, num_bins + 1, dtype=int)
    peaks = np.array(
        [float(np.max(mono[edges[i] : max(edges[i] + 1, edges[i + 1])])) for i in range(num_bins)],
        dtype=np.float32,
    )
    max_val = float(np.max(peaks))
    if max_val > 0.0:
        peaks = peaks / max_val
    return [round(float(v), 4) for v in peaks]
