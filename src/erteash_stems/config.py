"""Configuration models, quality presets, separation modes, and hardware device selection."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class QualityPreset(str, Enum):
    """Separation quality presets tailored for offline studio workflows."""

    HIGH = "high"
    ULTRA = "ultra"
    FAST = "fast"


class SeparationMode(str, Enum):
    """Studio separation modes."""

    VOCAL_INST = "vocal_inst"
    KARAOKE = "karaoke"
    FOUR_STEM = "four_stem"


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

DEREVERB_MODEL_FILENAME = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"
DEREVERB_PRO_NAME = "Mel-Band RoFormer De-Reverb (anvuew, 19.17 dB SDR)"


@dataclass(frozen=True)
class ModelPresetSpec:
    """Describes one quality preset and the underlying audio-separator model(s)."""

    preset: QualityPreset
    label: str
    friendly_label: str
    friendly_label_fa: str
    pro_name: str
    description: str
    models: tuple[str, ...]
    approx_download_mb: int


@dataclass(frozen=True)
class ModeSpec:
    """Describes one separation mode (Vocal/Inst, Karaoke, 4-Stem)."""

    mode: SeparationMode
    friendly_label: str
    friendly_label_fa: str
    pro_name: str
    description: str
    description_fa: str
    models: tuple[str, ...]
    approx_download_mb: int


PRESET_SPECS: dict[QualityPreset, ModelPresetSpec] = {
    QualityPreset.HIGH: ModelPresetSpec(
        preset=QualityPreset.HIGH,
        label="High (BS-RoFormer 1297 — Recommended)",
        friendly_label="Standard Studio (Recommended)",
        friendly_label_fa="کیفیت استودیویی (پیشنهادی)",
        pro_name="BS-RoFormer 1297 (SDR ~12.98 dB)",
        description="Studio-grade SOTA vocal/instrumental separation (SDR ~12.98 dB). Best balance of clarity and speed.",
        models=("model_bs_roformer_ep_317_sdr_12.9755.ckpt",),
        approx_download_mb=640,
    ),
    QualityPreset.ULTRA: ModelPresetSpec(
        preset=QualityPreset.ULTRA,
        label="Ultra (2-Model RoFormer Ensemble)",
        friendly_label="Maximum Quality (Slower)",
        friendly_label_fa="بالاترین کیفیت (آهسته‌تر)",
        pro_name="2-Model Ensemble: BS-RoFormer 1297 + Mel-Band RoFormer Kim FT",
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
        friendly_label="Fast Preview",
        friendly_label_fa="سریع (پیش‌نمایش)",
        pro_name="UVR-MDX-NET Inst HQ 3 (ONNX)",
        description="Fast ONNX separation for quick previews and drafts.",
        models=("UVR-MDX-NET-Inst_HQ_3.onnx",),
        approx_download_mb=65,
    ),
}

MODE_SPECS: dict[SeparationMode, ModeSpec] = {
    SeparationMode.VOCAL_INST: ModeSpec(
        mode=SeparationMode.VOCAL_INST,
        friendly_label="Vocals & Instrumental",
        friendly_label_fa="وکال و بی‌کلام (استاندارد)",
        pro_name="2-Stem Vocal / Instrumental (uses Quality Preset model)",
        description="Cleanly separates all vocals from the instrumental backing track.",
        description_fa="جداسازی کامل صدای خواننده از موسیقی بی‌کلام.",
        models=(),
        approx_download_mb=0,
    ),
    SeparationMode.KARAOKE: ModeSpec(
        mode=SeparationMode.KARAOKE,
        friendly_label="Karaoke (Keep Backing Vocals)",
        friendly_label_fa="کارائوکه (حفظ همخوانی‌ها)",
        pro_name="Mel-Band RoFormer Karaoke (Aufr33-Viperx, SDR 10.20 dB)",
        description="Removes lead vocals while preserving backing vocals and harmonies — ideal for live singing.",
        description_fa="حذف صدای اصلی خواننده با حفظ همخوانی‌ها و بک‌وکال.",
        models=("mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",),
        approx_download_mb=870,
    ),
    SeparationMode.FOUR_STEM: ModeSpec(
        mode=SeparationMode.FOUR_STEM,
        friendly_label="4-Stem (Vocals, Drums, Bass, Other)",
        friendly_label_fa="۴ لاین مجزا (وکال، درام، بیس، سازها)",
        pro_name="Demucs v4 Fine-Tuned (htdemucs_ft.yaml)",
        description="Splits track into Vocals, Drums, Bass, and Other stems plus combined Instrumental.",
        description_fa="تفکیک آهنگ به ۴ لاین مجزا: وکال، درامز، بیس و سایر سازها.",
        models=("htdemucs_ft.yaml",),
        approx_download_mb=320,
    ),
}


def default_model_cache_dir() -> Path:
    """Return configured, bundled, repo-local, or home model cache directory."""
    env_dir = os.environ.get("ERTEASH_MODEL_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "pyproject.toml").exists():
        return repo_root / "models"
    return Path.home() / ".cache" / "erteash-stems" / "models"


def default_export_dir() -> Path:
    """Return a visible, easy-to-find default export directory for desktop users."""
    env_out = os.environ.get("ERTEASH_EXPORT_DIR", "").strip()
    if env_out:
        return Path(env_out).expanduser().resolve()
    desktop = Path.home() / "Desktop"
    if desktop.exists() and desktop.is_dir():
        return desktop / "Erteash-Exports"
    return Path.home() / "Erteash-Exports"


def env_offline_mode() -> bool:
    """Check whether ERTEASH_OFFLINE=1/true is set in the environment."""
    return os.environ.get("ERTEASH_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}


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
    mode: SeparationMode = SeparationMode.VOCAL_INST
    dereverb_vocals: bool = False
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
    offline_mode: bool = field(default_factory=env_offline_mode)
    proxy_url: Optional[str] = None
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
