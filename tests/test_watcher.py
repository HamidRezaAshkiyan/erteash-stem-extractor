"""Tests for WatchFolderService ('Drop & Forget' mode)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from erteash_stems.config import ExtractOptions, OutputFormat
from erteash_stems.separator import SeparatedStems
from erteash_stems.watcher import STATE_FILENAME, WatchFolderService


class _FakeWatchEngine:
    resolved_device = "cpu"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def separate(self, audio_path: Path, on_status=None) -> SeparatedStems:
        self.calls.append(audio_path.name)
        sr = 44100
        n = sr * 2
        t = np.linspace(0, 2, n, endpoint=False, dtype=np.float32)
        wave = np.stack([0.2 * np.sin(2 * np.pi * 220 * t)] * 2, axis=-1)
        return SeparatedStems(
            vocals=wave,
            instrumental=wave,
            sample_rate=sr,
            models_used=("fake.ckpt",),
        )

    def close(self) -> None:
        pass


def test_watch_folder_stability_and_deduplication(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    outbox = tmp_path / "outbox"
    inbox.mkdir()

    sr = 44100
    stereo = np.zeros((sr * 2, 2), dtype=np.float32)
    track1 = inbox / "Singer - First Track.wav"
    sf.write(str(track1), stereo, sr)

    engine = _FakeWatchEngine()
    opts = ExtractOptions(
        output_dir=outbox,
        output_format=OutputFormat.WAV,
        generate_demos=False,
    )
    svc = WatchFolderService(
        inbox_dir=inbox,
        options=opts,
        poll_interval_sec=0.2,
        require_stability_polls=1,
        engine=engine,  # type: ignore[arg-type]
    )

    # First scan registers file as pending (waiting for size stability)
    assert svc.scan_once() == []
    assert engine.calls == []

    # Second scan confirms file is stable and processes it
    processed = svc.scan_once()
    assert len(processed) == 1
    assert engine.calls == ["Singer - First Track.wav"]
    assert (outbox / STATE_FILENAME).exists()
    assert svc.status_snapshot()["processed_count"] == 1

    # Third scan does not re-process
    assert svc.scan_once() == []
    assert len(engine.calls) == 1

    # Restarting a fresh WatchFolderService loads persisted state and skips already-done files
    svc2 = WatchFolderService(
        inbox_dir=inbox,
        options=opts,
        poll_interval_sec=0.2,
        require_stability_polls=0,
        engine=engine,  # type: ignore[arg-type]
    )
    assert svc2.scan_once() == []
    assert len(engine.calls) == 1

    # Dropping a second file processes only the new file
    track2 = inbox / "Singer - Second Track.wav"
    sf.write(str(track2), stereo, sr)
    processed2 = svc2.scan_once()
    assert len(processed2) == 1
    assert engine.calls == ["Singer - First Track.wav", "Singer - Second Track.wav"]
