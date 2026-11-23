"""High-quality vocal/instrumental separation engine built on audio-separator."""

from __future__ import annotations

import gc
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import soundfile as sf

from erteash_stems.audio_io import ensure_stereo
from erteash_stems.config import (
    PRESET_SPECS,
    DeviceChoice,
    QualityPreset,
    detect_best_device,
)


@dataclass
class SeparatedStems:
    """In-memory separated vocal & instrumental stereo float32 arrays."""

    vocals: np.ndarray
    instrumental: np.ndarray
    sample_rate: int
    models_used: tuple[str, ...]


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
    """Identify (vocals_path, instrumental_path) from audio-separator outputs."""
    vocals: Optional[Path] = None
    instrumental: Optional[Path] = None

    for p in paths:
        lower = p.name.lower()
        if "(vocals)" in lower or "vocal" in lower:
            vocals = p
        elif (
            "(instrumental)" in lower
            or "(no_vocals)" in lower
            or "instrumental" in lower
            or "inst" in lower
        ):
            instrumental = p

    if vocals is None or instrumental is None:
        if len(paths) == 2:
            # Fallback order
            instrumental = instrumental or paths[0]
            vocals = vocals or paths[1]
        else:
            raise RuntimeError(
                f"Could not identify vocal/instrumental stems from outputs: {[p.name for p in paths]}"
            )
    return vocals, instrumental


class StemSeparatorEngine:
    """
    Reusable vocal/instrumental separator that caches loaded model weights across
    tracks in a batch for high throughput and low memory churn.
    """

    def __init__(
        self,
        quality: QualityPreset = QualityPreset.HIGH,
        custom_model: Optional[str] = None,
        model_dir: Optional[Path] = None,
        device: DeviceChoice = DeviceChoice.AUTO,
        sample_rate: int = 44100,
    ) -> None:
        self.quality = quality
        self.custom_model = custom_model
        self.model_dir = Path(model_dir) if model_dir else Path("models")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.device_choice = device
        self.resolved_device = detect_best_device(device)
        self.sample_rate = sample_rate
        self._cached_model_name: Optional[str] = None
        self._separator: object = None

    @property
    def target_models(self) -> tuple[str, ...]:
        if self.custom_model:
            return (self.custom_model,)
        return PRESET_SPECS[self.quality].models

    def _get_separator(self, model_filename: str, output_dir: Path) -> object:
        """Load or reuse an `audio_separator.separator.Separator` for `model_filename`."""
        from audio_separator.separator import Separator

        use_autocast = self.resolved_device == "cuda"

        if self._separator is not None and self._cached_model_name == model_filename:
            self._separator.output_dir = str(output_dir)  # type: ignore[attr-defined]
            return self._separator

        # Release previous model before loading a new one (important on 8 GB M1)
        if self._separator is not None:
            self._separator = None
            self._cached_model_name = None
            _clear_accelerator_cache()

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
        self, audio_path: Path, model_filename: str
    ) -> tuple[np.ndarray, np.ndarray, int]:
        with tempfile.TemporaryDirectory(prefix="erteash_sep_") as tmpdir:
            tmp_path = Path(tmpdir)
            sep = self._get_separator(model_filename, tmp_path)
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

    def separate(
        self,
        audio_path: Path,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> SeparatedStems:
        """
        Separate `audio_path` into studio-grade vocals and instrumental float32 arrays.
        For `QualityPreset.ULTRA`, blends BS-RoFormer + Mel-Band RoFormer in float32.
        """
        models = self.target_models

        if len(models) == 1:
            if on_status:
                on_status(f"Separating with {models[0]} on {self.resolved_device}...")
            vocals, inst, sr = self._run_single_model(audio_path, models[0])
            _clear_accelerator_cache()
            return SeparatedStems(
                vocals=vocals,
                instrumental=inst,
                sample_rate=sr,
                models_used=models,
            )

        # Multi-model float32 ensemble (Ultra preset)
        vocal_runs: list[np.ndarray] = []
        inst_runs: list[np.ndarray] = []
        sr = self.sample_rate

        for idx, model_name in enumerate(models, start=1):
            if on_status:
                on_status(
                    f"Ensemble pass {idx}/{len(models)}: {model_name} on {self.resolved_device}..."
                )
            v, ins, run_sr = self._run_single_model(audio_path, model_name)
            sr = run_sr
            vocal_runs.append(v)
            inst_runs.append(ins)
            _clear_accelerator_cache()

        min_len = min(min(v.shape[0] for v in vocal_runs), min(i.shape[0] for i in inst_runs))
        vocals_ens = np.mean([v[:min_len] for v in vocal_runs], axis=0).astype(np.float32)
        inst_ens = np.mean([i[:min_len] for i in inst_runs], axis=0).astype(np.float32)

        return SeparatedStems(
            vocals=vocals_ens,
            instrumental=inst_ens,
            sample_rate=sr,
            models_used=models,
        )

    def close(self) -> None:
        """Release cached model weights and accelerator memory."""
        self._separator = None
        self._cached_model_name = None
        _clear_accelerator_cache()
