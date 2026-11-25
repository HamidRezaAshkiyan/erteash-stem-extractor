"""Tests for V2 Web UI & API endpoints: editors, waveform recutter, ZIP, cancel, history, watch."""

from __future__ import annotations

import io
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image

from erteash_stems.config import ExtractOptions, OutputFormat
from erteash_stems.pipeline import run_batch_extraction
from erteash_stems.separator import SeparatedStems
from erteash_stems.web import server


class _FakeEngine:
    resolved_device = "cpu"

    def separate(self, audio_path: Path, on_status=None) -> SeparatedStems:
        sr = 44100
        t = np.linspace(0, 6, sr * 6, endpoint=False, dtype=np.float32)
        wave = np.stack([0.3 * np.sin(2 * np.pi * 220 * t)] * 2, axis=-1)
        return SeparatedStems(
            vocals=wave * 0.5,
            instrumental=wave * 0.5,
            sample_rate=sr,
            models_used=("fake.ckpt",),
        )

    def close(self) -> None:
        pass


def _seed_completed_job(tmp_path: Path) -> str:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    sr = 44100
    t = np.linspace(0, 6, sr * 6, endpoint=False, dtype=np.float32)
    stereo = np.stack([0.3 * np.sin(2 * np.pi * 220 * t)] * 2, axis=-1)
    sf.write(str(in_dir / "Homayoun - Studio Song.wav"), stereo, sr)

    opts = ExtractOptions(
        output_dir=out_dir,
        output_format=OutputFormat.WAV,
        generate_demos=True,
        demo_duration_sec=2.0,
    )
    report = run_batch_extraction([in_dir], opts, engine=_FakeEngine())  # type: ignore[arg-type]

    job_id = "testv2job1"
    with server._JOBS_LOCK:
        server._JOBS[job_id] = server.JobState(
            job_id=job_id,
            status="done",
            output_dir=out_dir,
            quality="high",
            output_format="wav",
            report=asdict(report),
        )
    return job_id


def test_info_and_diagnostics_endpoints() -> None:
    client = TestClient(server.app)

    info = client.get("/api/info").json()
    assert "default_output_dir" in info
    assert len(info["presets"]) == 3
    assert all("pro_name" in p and "friendly_label_fa" in p for p in info["presets"])
    assert {m["id"] for m in info["modes"]} == {"vocal_inst", "karaoke", "four_stem"}
    assert "pro_name" in info["dereverb"]

    diag = client.get("/api/diagnostics").json()
    assert "python" in diag
    assert "device" in diag
    assert "cached_models" in diag


def test_metadata_editor_cover_upload_peaks_recut_and_zip(tmp_path: Path) -> None:
    client = TestClient(server.app)
    job_id = _seed_completed_job(tmp_path)

    # 1. History list includes job
    hist = client.get("/api/jobs").json()
    assert any(j["job_id"] == job_id for j in hist["jobs"])

    # 2. Inline metadata editor (GET + PUT)
    m_res = client.get(f"/api/jobs/{job_id}/manifest")
    assert m_res.status_code == 200
    tracks = m_res.json()["tracks"]
    assert len(tracks) == 1
    slug = tracks[0]["slug"]

    tracks[0]["title"] = "Edited Persian Title"
    tracks[0]["priceFull"] = 149000
    tracks[0]["priceBundle"] = 349000
    put_res = client.put(f"/api/jobs/{job_id}/manifest", json={"tracks": tracks})
    assert put_res.status_code == 200
    assert "Edited Persian Title" in (tmp_path / "out" / "bulk-manifest.csv").read_text(encoding="utf-8")

    # 3. Cover art upload
    img_buf = io.BytesIO()
    Image.new("RGB", (200, 200), (120, 80, 200)).save(img_buf, format="PNG")
    img_buf.seek(0)
    cov_res = client.post(
        f"/api/jobs/{job_id}/tracks/{slug}/cover",
        files={"file": ("cover.png", img_buf, "image/png")},
    )
    assert cov_res.status_code == 200
    assert (tmp_path / "out" / f"{slug}-cover.jpg").exists()

    # 4. Waveform peaks & instant demo recut
    pk_res = client.get(f"/api/jobs/{job_id}/tracks/{slug}/peaks?bins=80")
    assert pk_res.status_code == 200
    pk = pk_res.json()
    assert len(pk["peaks"]) == 80
    assert pk["duration_sec"] >= 5.5

    rc_res = client.post(
        f"/api/jobs/{job_id}/tracks/{slug}/recut-demo",
        json={"start_sec": 1.5, "duration_sec": 5.0, "normalize_lufs": -14.0},
    )
    assert rc_res.status_code == 200
    assert rc_res.json()["demo_start_sec"] == 1.5

    # 5. Download ZIP archive
    zip_res = client.get(f"/api/jobs/{job_id}/download-zip")
    assert zip_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_res.content)) as zf:
        names = set(zf.namelist())
        assert "bulk-manifest.csv" in names
        assert f"{slug}-full.wav" in names
        assert f"{slug}-cover.jpg" in names

    # 6. Cancel endpoint
    c_res = client.post(f"/api/jobs/{job_id}/cancel")
    assert c_res.status_code == 200
    assert c_res.json()["status"] == "cancelling"


def test_watch_folder_api_start_and_stop(tmp_path: Path) -> None:
    client = TestClient(server.app)
    inbox = tmp_path / "watch_in"
    outbox = tmp_path / "watch_out"
    inbox.mkdir()

    r_start = client.post(
        "/api/watch/start",
        json={"inbox_dir": str(inbox), "outbox_dir": str(outbox), "poll_interval_sec": 5.0},
    )
    assert r_start.status_code == 200
    assert r_start.json()["running"] is True

    r_stop = client.post("/api/watch/stop")
    assert r_stop.status_code == 200
    assert r_stop.json()["running"] is False
