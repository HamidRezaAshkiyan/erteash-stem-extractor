"""High-quality vocal/instrumental, karaoke, 4-stem, and de-reverb separation engine."""

from __future__ import annotations

import gc
import logging
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np
import soundfile as sf

from erteash_stems.audio_io import ensure_stereo
from erteash_stems.config import (
    DEREVERB_MODEL_FILENAME,
    MODE_SPECS,
    PRESET_SPECS,
    DeviceChoice,
    QualityPreset,
    SeparationMode,
    detect_best_device,
)


class OfflineModelMissingError(RuntimeError):
    """Raised when offline_mode is enabled and a required model checkpoint is not cached locally."""


@dataclass
class SeparatedStems:
    """In-memory separated vocal, instrumental, and optional multi-stem stereo float32 arrays."""

    vocals: np.ndarray
    instrumental: np.ndarray
    sample_rate: int
    models_used: tuple[str, ...]
    extra_stems: dict[str, np.ndarray] = field(default_factory=dict)


def _clear_accelerator_cache() -> None:
    """Free MPS / CUDA allocator memory between tracks (critical on 8 GB Apple M1)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def _align_arrays(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trim two stereo arrays to identical sample length."""
    n = min(a.shape[0], b.shape[0])
    return a[:n], b[:n]


def _classify_stem_paths(paths: list[Path]) -> tuple[Path, Path]:
    """Identify (vocals_path, instrumental_path) from 2-stem audio-separator outputs."""
    vocals: Optional[Path] = None
    instrumental: Optional[Path] = None

    for p in paths:
        lower = p.name.lower()
        if "(vocals)" in lower or "vocal" in lower or "(lead" in lower:
            vocals = p
        elif (
            "(instrumental)" in lower
            or "(no_vocals)" in lower
            or "(karaoke)" in lower
            or "(backing" in lower
            or "instrumental" in lower
            or "inst" in lower
        ):
            instrumental = p

    if vocals is None or instrumental is None:
        if len(paths) == 2:
            instrumental = instrumental or paths[0]
            vocals = vocals or paths[1]
        else:
            raise RuntimeError(
                f"Could not identify vocal/instrumental stems from outputs: {[p.name for p in paths]}"
            )
    return vocals, instrumental


def _classify_four_stem_paths(paths: list[Path]) -> dict[str, Path]:
    """Identify vocals, drums, bass, and other stems from Demucs 4-stem outputs."""
    found: dict[str, Path] = {}
    for p in paths:
        lower = p.name.lower()
        if "(vocals)" in lower or "vocal" in lower:
            found["vocals"] = p
        elif "(drums)" in lower or "drum" in lower:
            found["drums"] = p
        elif "(bass)" in lower or "bass" in lower:
            found["bass"] = p
        elif "(other)" in lower or "other" in lower:
            found["other"] = p

    missing = [k for k in ("vocals", "drums", "bass", "other") if k not in found]
    if missing:
        raise RuntimeError(
            f"4-stem separation missing {missing} from outputs: {[p.name for p in paths]}"
        )
    return found


def _classify_dereverb_dry_path(paths: list[Path]) -> Path:
    """Pick the dry (no reverb / no echo) stem from a de-reverb separation pass."""
    for p in paths:
        lower = p.name.lower()
        if "noreverb" in lower or "no_reverb" in lower or "no reverb" in lower or "dry" in lower:
            return p
    for p in paths:
        lower = p.name.lower()
        if "reverb" not in lower and "echo" not in lower:
            return p
    return paths[0]


@contextmanager
def _network_env(offline_mode: bool, proxy_url: Optional[str]) -> Iterator[None]:
    """Temporarily apply offline or proxy environment variables during model loading."""
    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
    saved = {k: os.environ.get(k) for k in keys}
    try:
        if offline_mode:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        if proxy_url and proxy_url.strip():
            proxy = proxy_url.strip()
            os.environ["HTTP_PROXY"] = proxy
            os.environ["HTTPS_PROXY"] = proxy
            os.environ["http_proxy"] = proxy
            os.environ["https_proxy"] = proxy
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class StemSeparatorEngine:
    """
    Reusable separator supporting Vocal/Instrumental, Karaoke, 4-Stem (Demucs v4),
    and optional Vocal De-Reverb post-pass, with offline-mode & proxy support.
    """

    def __init__(
        self,
        quality: QualityPreset = QualityPreset.HIGH,
        mode: SeparationMode = SeparationMode.VOCAL_INST,
        dereverb_vocals: bool = False,
        custom_model: Optional[str] = None,
        model_dir: Optional[Path] = None,
        device: DeviceChoice = DeviceChoice.AUTO,
        sample_rate: int = 44100,
        offline_mode: bool = False,
        proxy_url: Optional[str] = None,
    ) -> None:
        self.quality = quality
        self.mode = mode
        self.dereverb_vocals = dereverb_vocals
        self.custom_model = custom_model
        self.model_dir = Path(model_dir) if model_dir else Path("models")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.device_choice = device
        self.resolved_device = detect_best_device(device)
        self.sample_rate = sample_rate
        self.offline_mode = offline_mode
        self.proxy_url = proxy_url
        self._cached_model_name: Optional[str] = None
        self._separator: object = None

    @property
    def target_models(self) -> tuple[str, ...]:
        if self.custom_model:
            return (self.custom_model,)
        if self.mode == SeparationMode.KARAOKE:
            return MODE_SPECS[SeparationMode.KARAOKE].models
        if self.mode == SeparationMode.FOUR_STEM:
            return MODE_SPECS[SeparationMode.FOUR_STEM].models
        return PRESET_SPECS[self.quality].models

    @property
    def all_required_models(self) -> tuple[str, ...]:
        models = list(self.target_models)
        if self.dereverb_vocals and DEREVERB_MODEL_FILENAME not in models:
            models.append(DEREVERB_MODEL_FILENAME)
        return tuple(models)

    def is_model_cached(self, model_filename: str) -> bool:
        return (self.model_dir / model_filename).exists()

    def ensure_offline_models_ready(self) -> None:
        """Raise OfflineModelMissingError if offline_mode is on and any model is missing."""
        if not self.offline_mode:
            return
        missing = [m for m in self.all_required_models if not self.is_model_cached(m)]
        if missing:
            raise OfflineModelMissingError(
                f"Offline mode is enabled, but required AI model(s) are not cached in {self.model_dir}: "
                f"{', '.join(missing)}. Disable Offline Mode once (or use the Offline Installer) to cache them."
            )

    def _get_separator(
        self,
        model_filename: str,
        output_dir: Path,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> object:
        """Load or reuse an `audio_separator.separator.Separator` for `model_filename`."""
        from audio_separator.separator import Separator

        use_autocast = self.resolved_device == "cuda"

        if self._separator is not None and self._cached_model_name == model_filename:
            self._separator.output_dir = str(output_dir)  # type: ignore[attr-defined]
            return self._separator

        if self.offline_mode and not self.is_model_cached(model_filename):
            raise OfflineModelMissingError(
                f"Offline mode is enabled, but model '{model_filename}' is not found in {self.model_dir}."
            )

        if not self.is_model_cached(model_filename) and on_status:
            on_status(f"Downloading AI model (one-time): {model_filename}...")

        # Release previous model before loading a new one (important on 8 GB M1)
        if self._separator is not None:
            self._separator = None
            self._cached_model_name = None
            _clear_accelerator_cache()

        with _network_env(self.offline_mode, self.proxy_url):
            sep = Separator(
                log_level=logging.WARNING,
                model_file_dir=str(self.model_dir),
                output_dir=str(output_dir),
                output_format="WAV",
                normalization_threshold=0.9,
                amplification_threshold=0.0,
                sample_rate=self.sample_rate,
                use_autocast=use_autocast,
                mdxc_params={
                    "segment_size": 256,
                    "override_model_segment_size": False,
                    "batch_size": 1,
                    "overlap": 8,
                    "pitch_shift": 0,
                },
            )
            sep.load_model(model_filename=model_filename)
        self._separator = sep
        self._cached_model_name = model_filename
        return sep

    def _run_single_model(
        self,
        audio_path: Path,
        model_filename: str,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        with tempfile.TemporaryDirectory(prefix="erteash_sep_") as tmpdir:
            tmp_path = Path(tmpdir)
            sep = self._get_separator(model_filename, tmp_path, on_status=on_status)
            raw_outputs = sep.separate(str(audio_path))  # type: ignore[attr-defined]
            out_paths = [
                Path(p) if Path(p).is_absolute() else (tmp_path / p)
                for p in raw_outputs
            ]
            vocal_path, inst_path = _classify_stem_paths(out_paths)

            vocals, sr_v = sf.read(str(vocal_path), dtype="float32", always_2d=True)
            inst, sr_i = sf.read(str(inst_path), dtype="float32", always_2d=True)
            sr = sr_v or sr_i or self.sample_rate
            vocals, inst = _align_arrays(ensure_stereo(vocals), ensure_stereo(inst))
            return vocals, inst, sr

    def _run_four_stem_model(
        self,
        audio_path: Path,
        model_filename: str,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> SeparatedStems:
        with tempfile.TemporaryDirectory(prefix="erteash_sep4_") as tmpdir:
            tmp_path = Path(tmpdir)
            sep = self._get_separator(model_filename, tmp_path, on_status=on_status)
            raw_outputs = sep.separate(str(audio_path))  # type: ignore[attr-defined]
            out_paths = [
                Path(p) if Path(p).is_absolute() else (tmp_path / p)
                for p in raw_outputs
            ]
            stem_paths = _classify_four_stem_paths(out_paths)

            loaded: dict[str, np.ndarray] = {}
            sr = self.sample_rate
            for name, spath in stem_paths.items():
                arr, s = sf.read(str(spath), dtype="float32", always_2d=True)
                sr = s or sr
                loaded[name] = ensure_stereo(arr)

            min_len = min(arr.shape[0] for arr in loaded.values())
            for name in loaded:
                loaded[name] = loaded[name][:min_len]

            vocals = loaded["vocals"]
            drums = loaded["drums"]
            bass = loaded["bass"]
            other = loaded["other"]
            instrumental = (drums + bass + other).astype(np.float32)

            return SeparatedStems(
                vocals=vocals,
                instrumental=instrumental,
                sample_rate=sr,
                models_used=(model_filename,),
                extra_stems={"drums": drums, "bass": bass, "other": other},
            )

    def _apply_dereverb(
        self,
        vocals: np.ndarray,
        sample_rate: int,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> np.ndarray:
        if on_status:
            on_status(f"Applying vocal de-reverb ({DEREVERB_MODEL_FILENAME})...")
        with tempfile.TemporaryDirectory(prefix="erteash_derev_") as tmpdir:
            tmp_path = Path(tmpdir)
            vocal_in = tmp_path / "vocals_input.wav"
            sf.write(str(vocal_in), vocals, sample_rate, subtype="PCM_24")
            sep = self._get_separator(DEREVERB_MODEL_FILENAME, tmp_path, on_status=on_status)
            raw_outputs = sep.separate(str(vocal_in))  # type: ignore[attr-defined]
            out_paths = [
                Path(p) if Path(p).is_absolute() else (tmp_path / p)
                for p in raw_outputs
            ]
            dry_path = _classify_dereverb_dry_path(out_paths)
            dry, _ = sf.read(str(dry_path), dtype="float32", always_2d=True)
            dry_stereo = ensure_stereo(dry)
            min_len = min(dry_stereo.shape[0], vocals.shape[0])
            return dry_stereo[:min_len]

    def separate(
        self,
        audio_path: Path,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> SeparatedStems:
        """
        Separate `audio_path` according to `self.mode` and `self.quality`,
        with optional vocal de-reverb post-pass.
        """
        self.ensure_offline_models_ready()
        models = self.target_models

        if self.mode == SeparationMode.FOUR_STEM and not self.custom_model:
            if on_status:
                on_status(f"4-Stem separating with {models[0]} on {self.resolved_device}...")
            result = self._run_four_stem_model(audio_path, models[0], on_status=on_status)
            _clear_accelerator_cache()
        elif len(models) == 1:
            if on_status:
                on_status(f"Separating with {models[0]} on {self.resolved_device}...")
            vocals, inst, sr = self._run_single_model(audio_path, models[0], on_status=on_status)
            _clear_accelerator_cache()
            result = SeparatedStems(
                vocals=vocals,
                instrumental=inst,
                sample_rate=sr,
                models_used=models,
            )
        else:
            # Multi-model float32 ensemble (Ultra preset)
            vocal_runs: list[np.ndarray] = []
            inst_runs: list[np.ndarray] = []
            sr = self.sample_rate

            for idx, model_name in enumerate(models, start=1):
                if on_status:
                    on_status(
                        f"Ensemble pass {idx}/{len(models)}: {model_name} on {self.resolved_device}..."
                    )
                v, ins, run_sr = self._run_single_model(audio_path, model_name, on_status=on_status)
                sr = run_sr
                vocal_runs.append(v)
                inst_runs.append(ins)
                _clear_accelerator_cache()

            min_len = min(min(v.shape[0] for v in vocal_runs), min(i.shape[0] for i in inst_runs))
            vocals_ens = np.mean([v[:min_len] for v in vocal_runs], axis=0).astype(np.float32)
            inst_ens = np.mean([i[:min_len] for i in inst_runs], axis=0).astype(np.float32)
            result = SeparatedStems(
                vocals=vocals_ens,
                instrumental=inst_ens,
                sample_rate=sr,
                models_used=models,
            )

        if self.dereverb_vocals:
            dry_vocals = self._apply_dereverb(result.vocals, result.sample_rate, on_status=on_status)
            _clear_accelerator_cache()
            result = SeparatedStems(
                vocals=dry_vocals,
                instrumental=result.instrumental[: dry_vocals.shape[0]],
                sample_rate=result.sample_rate,
                models_used=result.models_used + (DEREVERB_MODEL_FILENAME,),
                extra_stems={
                    k: v[: dry_vocals.shape[0]] for k, v in result.extra_stems.items()
                },
            )

        return result

    def close(self) -> None:
        """Release cached model weights and accelerator memory."""
        self._separator = None
        self._cached_model_name = None
        _clear_accelerator_cache()
