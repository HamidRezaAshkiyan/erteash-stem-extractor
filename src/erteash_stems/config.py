"""Configuration models, quality presets, and hardware device selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class QualityPreset(str, Enum):
    """Separation quality presets tailored for offline studio workflows."""

    HIGH = "high"
    ULTRA = "ultra"
    FAST = "fast"


class OutputFormat(str, Enum):
    """Supported audio export formats."""

    WAV = "wav"
    FLAC = "flac"
    MP3 = "mp3"


class DeviceChoice(str, Enum):
    """Compute backend selection."""

    AUTO = "auto"
    MPS = "mps"
    CUDA = "cuda"
    CPU = "cpu"


SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".aiff", ".aif", ".wma"}
)


@dataclass(frozen=True)
class ModelPresetSpec:
    """Describes one quality preset and the underlying audio-separator model(s)."""

    preset: QualityPreset
    label: str
    description: str
    models: tuple[str, ...]
    approx_download_mb: int


PRESET_SPECS: dict[QualityPreset, ModelPresetSpec] = {
    QualityPreset.HIGH: ModelPresetSpec(
        preset=QualityPreset.HIGH,
        label="High (BS-RoFormer 1297 — Recommended)",
        description="Studio-grade SOTA vocal/instrumental separation (SDR ~12.98 dB). Best balance of clarity and speed.",
        models=("model_bs_roformer_ep_317_sdr_12.9755.ckpt",),
        approx_download_mb=640,
    ),
    QualityPreset.ULTRA: ModelPresetSpec(
        preset=QualityPreset.ULTRA,
        label="Ultra (2-Model RoFormer Ensemble)",
        description="Maximum offline quality: blends BS-RoFormer 1297 + Mel-Band RoFormer Kim FT in float32 (~2x slower).",
        models=(
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            "mel_band_roformer_kim_ft_unwa.ckpt",
        ),
        approx_download_mb=1540,
    ),
    QualityPreset.FAST: ModelPresetSpec(
        preset=QualityPreset.FAST,
        label="Fast (MDX-NET Inst HQ 3)",
        description="Fast ONNX separation for quick previews and drafts.",
        models=("UVR-MDX-NET-Inst_HQ_3.onnx",),
        approx_download_mb=65,
    ),
}


def default_model_cache_dir() -> Path:
    """Return project-local or home model cache directory."""
    # Prefer repo-local models/ if running from source tree, else ~/.cache/erteash-stems/models
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "pyproject.toml").exists():
        return repo_root / "models"
    return Path.home() / ".cache" / "erteash-stems" / "models"


def detect_best_device(choice: DeviceChoice = DeviceChoice.AUTO) -> str:
    """Detect best available PyTorch compute device."""
    if choice != DeviceChoice.AUTO:
        return choice.value
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


@dataclass
class ExtractOptions:
    """Full configuration for a single-track or batch extraction run."""

    output_dir: Path
    quality: QualityPreset = QualityPreset.HIGH
    custom_model: Optional[str] = None
    output_format: OutputFormat = OutputFormat.WAV
    sample_rate: int = 44100
    generate_demos: bool = True
    demo_duration_sec: float = 30.0
    demo_start_sec: Optional[float] = None  # None = auto chorus peak detection
    demo_fade_in_sec: float = 1.5
    demo_fade_out_sec: float = 2.0
    extract_cover: bool = True
    generate_manifest: bool = True
    url_prefix: str = "/audio"
    cover_url_prefix: str = "/audio"
    skip_existing: bool = True
    recursive: bool = False
    device: DeviceChoice = DeviceChoice.AUTO
    model_dir: Path = field(default_factory=default_model_cache_dir)
    peak_ceiling_db: float = -1.0  # Peak safety ceiling (prevents clipping)
    normalize_demo_lufs: Optional[float] = -14.0  # Target LUFS for demo clips (None to disable)
    trim_silence: bool = False  # Trim leading/trailing silence on exported stems
    auto_detect_bpm_key: bool = True  # Auto-estimate BPM & Musical Key when tags are missing
    ascii_slugs: bool = False
    default_price_stem: int = 99000
    default_price_bundle: int = 239000
    default_category: str = "پاپ"
    default_emotion: str = "احساسی"
    default_producer: str = "تیم استودیو ارتعاش"
