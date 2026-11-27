"""Tests for offline model pack ZIP builder, Web UI import endpoints, and `python -m erteash_stems`."""

from __future__ import annotations

import importlib.util
import io
import subprocess
import sys
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from erteash_stems.config import (
    DEREVERB_MODEL_FILENAME,
    MODE_SPECS,
    PRESET_SPECS,
    QualityPreset,
    SeparationMode,
)
from erteash_stems.web.server import app


def _load_build_model_packs_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_model_packs.py"
    spec = importlib.util.spec_from_file_location("build_model_packs", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_model_packs"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_model_packs_cover_all_six_studio_models() -> None:
    mod = _load_build_model_packs_module()
    assert set(mod.MODEL_PACKS.keys()) == {"pack1", "pack2", "pack3"}

    all_pack_models = {m for spec in mod.MODEL_PACKS.values() for m in spec.models}
    expected_models = {
        PRESET_SPECS[QualityPreset.HIGH].models[0],
        PRESET_SPECS[QualityPreset.FAST].models[0],
        "mel_band_roformer_kim_ft_unwa.ckpt",
        DEREVERB_MODEL_FILENAME,
        MODE_SPECS[SeparationMode.KARAOKE].models[0],
        MODE_SPECS[SeparationMode.FOUR_STEM].models[0],
    }
    assert all_pack_models == expected_models


def test_create_pack_zip_uses_store_for_weights_and_includes_readme(tmp_path: Path) -> None:
    mod = _load_build_model_packs_module()
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "model_bs_roformer_ep_317_sdr_12.9755.ckpt").write_bytes(b"fake-ckpt-bytes")
    (staging / "model_bs_roformer_ep_317_sdr_12.9755.yaml").write_text("audio:\n  sr: 44100\n", encoding="utf-8")
    (staging / "UVR-MDX-NET-Inst_HQ_3.onnx").write_bytes(b"fake-onnx-bytes")
    (staging / "download_checks.json").write_text('{"ok": true}\n', encoding="utf-8")

    out_dir = tmp_path / "out"
    zip_path = mod.create_pack_zip(mod.MODEL_PACKS["pack1"], staging, out_dir)
    assert zip_path.exists()
    assert zip_path.name == "erteash-models-pack1-standard-fast.zip"

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "PACK_README.txt" in names
        assert "model_bs_roformer_ep_317_sdr_12.9755.ckpt" in names
        assert "model_bs_roformer_ep_317_sdr_12.9755.yaml" in names
        assert "UVR-MDX-NET-Inst_HQ_3.onnx" in names
        assert "download_checks.json" in names
        assert zf.getinfo("model_bs_roformer_ep_317_sdr_12.9755.ckpt").compress_type == zipfile.ZIP_STORED
        assert zf.getinfo("model_bs_roformer_ep_317_sdr_12.9755.yaml").compress_type == zipfile.ZIP_DEFLATED


def test_api_import_model_pack_upload_updates_cached_status(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "models"
    monkeypatch.setenv("ERTEASH_MODEL_DIR", str(model_dir))
    client = TestClient(app)

    # Before import: fast preset is not cached
    info_before = client.get("/api/info").json()
    fast_before = next(p for p in info_before["presets"] if p["id"] == "fast")
    assert fast_before["cached"] is False

    # Build a synthetic pack ZIP with valid files + ignored junk
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("UVR-MDX-NET-Inst_HQ_3.onnx", b"onnx-dummy")
        zf.writestr("download_checks.json", '{"v": 1}')
        zf.writestr("PACK_README.txt", "readme ignored")
        zf.writestr("__MACOSX/._UVR-MDX-NET-Inst_HQ_3.onnx", b"mac-junk")
    buf.seek(0)

    res = client.post(
        "/api/models/import",
        files={"file": ("erteash-models-pack1-standard-fast.zip", buf, "application/zip")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert set(body["imported_files"]) == {"UVR-MDX-NET-Inst_HQ_3.onnx", "download_checks.json"}
    assert (model_dir / "UVR-MDX-NET-Inst_HQ_3.onnx").exists()
    assert not (model_dir / "PACK_README.txt").exists()

    # After import: fast preset is now cached offline
    info_after = client.get("/api/info").json()
    fast_after = next(p for p in info_after["presets"] if p["id"] == "fast")
    assert fast_after["cached"] is True


def test_api_import_model_pack_path_and_zip_slip_protection(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "models"
    monkeypatch.setenv("ERTEASH_MODEL_DIR", str(model_dir))
    client = TestClient(app)

    # Valid local zip
    good_zip = tmp_path / "pack3.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("nested/htdemucs_ft.yaml", "models: []\n")
        zf.writestr("nested/f7e0c4bc-ba3fe64a.th", b"demucs-weights")

    res = client.post("/api/models/import-path", json={"path": str(good_zip)})
    assert res.status_code == 200
    assert set(res.json()["imported_files"]) == {"f7e0c4bc-ba3fe64a.th", "htdemucs_ft.yaml"}
    assert (model_dir / "htdemucs_ft.yaml").exists()
    assert (model_dir / "f7e0c4bc-ba3fe64a.th").exists()

    # Zip Slip attempt must be rejected with HTTP 400
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.ckpt", b"malicious")

    bad_res = client.post("/api/models/import-path", json={"path": str(evil_zip)})
    assert bad_res.status_code == 400
    assert not (tmp_path / "escape.ckpt").exists()

    # Empty / non-model zip must be rejected with HTTP 400
    empty_zip = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty_zip, "w") as zf:
        zf.writestr("malware.exe", b"nope")
    empty_res = client.post("/api/models/import-path", json={"path": str(empty_zip)})
    assert empty_res.status_code == 400


def test_python_module_entrypoint_help() -> None:
    import os

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src_dir}
    res = subprocess.run(
        [sys.executable, "-m", "erteash_stems", "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert res.returncode == 0
    assert "extract" in res.stdout
    assert "ui" in res.stdout
