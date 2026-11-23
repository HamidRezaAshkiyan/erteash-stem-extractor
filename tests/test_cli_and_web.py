"""Tests for batch pipeline (mocked separator), CLI commands, and FastAPI Web UI."""

from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from erteash_stems.cli import app as cli_app
from erteash_stems.config import ExtractOptions, OutputFormat
from erteash_stems.pipeline import run_batch_extraction
from erteash_stems.separator import SeparatedStems
from erteash_stems.web.server import app as web_app


class _FakeSeparatorEngine:
    resolved_device = "cpu"

    def separate(self, audio_path: Path, on_status=None) -> SeparatedStems:
        if on_status:
            on_status("Fake separating...")
        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        return SeparatedStems(
            vocals=(data * 0.5).astype(np.float32),
            instrumental=(data * 0.5).astype(np.float32),
            sample_rate=sr,
            models_used=("fake-model.ckpt",),
        )

    def close(self) -> None:
        pass


def test_batch_pipeline_and_skip_existing(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()

    sr = 44100
    t = np.linspace(0, 4, sr * 4, endpoint=False, dtype=np.float32)
    tone = 0.4 * np.sin(2.0 * np.pi * 220.0 * t)
    stereo = np.stack([tone, tone], axis=-1)
    sf.write(str(in_dir / "Artist - Test Song.wav"), stereo, sr)

    opts = ExtractOptions(
        output_dir=out_dir,
        output_format=OutputFormat.WAV,
        generate_demos=True,
        demo_duration_sec=2.0,
        skip_existing=True,
    )

    report1 = run_batch_extraction([in_dir], opts, engine=_FakeSeparatorEngine())  # type: ignore[arg-type]
    assert report1.succeeded == 1
    assert report1.failed == 0
    assert (out_dir / "test-song-full.wav").exists()
    assert (out_dir / "test-song-inst.wav").exists()
    assert (out_dir / "test-song-vocal.wav").exists()
    assert (out_dir / "test-song-demo-full.wav").exists()
    assert (out_dir / "bulk-manifest.csv").exists()
    assert (out_dir / "bulk-manifest.json").exists()
    assert (out_dir / "batch-report.json").exists()

    # Second run should skip automatically
    report2 = run_batch_extraction([in_dir], opts, engine=_FakeSeparatorEngine())  # type: ignore[arg-type]
    assert report2.skipped == 1
    assert report2.succeeded == 0


def test_cli_doctor_and_models() -> None:
    runner = CliRunner(env={"COLUMNS": "140"})
    res_models = runner.invoke(cli_app, ["models"])
    assert res_models.exit_code == 0
    assert "model_bs_roformer_ep_317_sdr_12.9755.ckpt" in res_models.stdout

    res_doctor = runner.invoke(cli_app, ["doctor"])
    assert res_doctor.exit_code == 0
    assert "Python" in res_doctor.stdout


def test_web_ui_endpoints() -> None:
    client = TestClient(web_app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Erteash Stem Extractor" in resp.text

    info = client.get("/api/info")
    assert info.status_code == 200
    data = info.json()
    assert "presets" in data
    assert len(data["presets"]) == 3
