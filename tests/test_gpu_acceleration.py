"""Tests for GPU acceleration detection, device enforcement, OOM fallback, CLI, and Web API."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from erteash_stems.cli import app as cli_app
from erteash_stems.config import (
    DeviceChoice,
    detect_best_device,
    inspect_hardware_acceleration,
)
from erteash_stems.separator import (
    StemSeparatorEngine,
    _apply_device_override,
    _is_gpu_oom_error,
)
from erteash_stems.web import server


def test_inspect_hardware_acceleration_returns_complete_info() -> None:
    hw = inspect_hardware_acceleration()
    data = hw.to_dict()

    assert hw.active_device in {"cuda", "mps", "directml", "cpu"}
    assert isinstance(hw.gpu_available, bool)
    assert hw.gpu_available == (hw.active_device != "cpu")
    assert "auto" in hw.available_devices
    assert "cpu" in hw.available_devices
    assert hw.recommended_batch_size >= 1
    assert hw.recommended_segment_size >= 32
    assert isinstance(data["onnx_providers"], (list, tuple))


def test_detect_best_device_respects_explicit_choices() -> None:
    assert detect_best_device(DeviceChoice.CPU) == "cpu"
    assert detect_best_device(DeviceChoice.CUDA) == "cuda"
    assert detect_best_device(DeviceChoice.MPS) == "mps"
    assert detect_best_device(DeviceChoice.DIRECTML) == "directml"


def test_engine_gpu_properties_and_fp16_auto() -> None:
    eng_cuda = StemSeparatorEngine(device=DeviceChoice.CUDA, gpu_id=1)
    assert eng_cuda.resolved_device == "cuda"
    assert eng_cuda.effective_fp16 is True
    assert eng_cuda.device_label == "cuda:1 (FP16)"

    eng_cuda_fp32 = StemSeparatorEngine(device=DeviceChoice.CUDA, gpu_id=0, use_fp16=False)
    assert eng_cuda_fp32.effective_fp16 is False
    assert eng_cuda_fp32.device_label == "cuda:0"

    eng_cpu = StemSeparatorEngine(device=DeviceChoice.CPU, use_fp16=True)
    assert eng_cpu.effective_fp16 is False
    assert eng_cpu.device_label == "cpu"


def test_apply_device_override_enforces_cpu() -> None:
    import torch

    fake_sep = SimpleNamespace(
        torch_device=torch.device("meta"),
        onnx_execution_provider=["CUDAExecutionProvider"],
    )
    _apply_device_override(fake_sep, "cpu", gpu_id=0)
    assert fake_sep.torch_device == torch.device("cpu")
    assert fake_sep.onnx_execution_provider == ["CPUExecutionProvider"]


def test_oom_detection_and_cpu_fallback(tmp_path: Path) -> None:
    assert _is_gpu_oom_error(RuntimeError("CUDA error: out of memory")) is True
    assert _is_gpu_oom_error(RuntimeError("MPS backend out of memory")) is True
    assert _is_gpu_oom_error(ValueError("invalid sample rate")) is False

    eng = StemSeparatorEngine(
        device=DeviceChoice.CUDA,
        model_dir=tmp_path,
        cpu_fallback_on_oom=True,
    )

    gpu_sep = MagicMock()
    gpu_sep.separate.side_effect = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    out_vocal = tmp_path / "song_(Vocals).wav"
    out_inst = tmp_path / "song_(Instrumental).wav"
    out_vocal.write_bytes(b"RIFF")
    out_inst.write_bytes(b"RIFF")

    cpu_sep = MagicMock()
    cpu_sep.separate.return_value = [str(out_vocal), str(out_inst)]

    calls: list[str | None] = []

    def fake_get_sep(model_filename, output_dir, on_status=None, force_device=None):
        calls.append(force_device)
        return cpu_sep if force_device == "cpu" else gpu_sep

    eng._get_separator = fake_get_sep  # type: ignore[method-assign]

    statuses: list[str] = []
    paths = eng._separate_with_oom_fallback(
        "dummy.ckpt", tmp_path / "in.wav", tmp_path, on_status=statuses.append
    )
    assert calls == [None, "cpu"]
    assert len(paths) == 2
    assert any("out of memory" in s.lower() and "cpu" in s.lower() for s in statuses)


def test_web_api_exposes_hardware_info_and_accepts_gpu_params() -> None:
    client = TestClient(server.app)

    info = client.get("/api/info").json()
    assert "hardware" in info
    assert info["hardware"]["active_device"] == info["device"]
    assert "available_devices" in info["hardware"]
    assert "onnx_providers" in info["hardware"]

    diag = client.get("/api/diagnostics").json()
    assert "hardware" in diag
    assert diag["hardware"]["active_device"] == diag["device"]

    # Invalid device should return 400
    bad = client.post(
        "/api/jobs",
        data={"local_path": "/nonexistent/file.mp3", "device": "invalid_gpu"},
    )
    assert bad.status_code == 400


def test_cli_doctor_and_extract_gpu_flags() -> None:
    runner = CliRunner()

    doc_res = runner.invoke(cli_app, ["doctor"])
    assert doc_res.exit_code == 0
    assert "GPU Accelerator" in doc_res.output
    assert "ONNX Runtime" in doc_res.output

    help_res = runner.invoke(cli_app, ["extract", "--help"])
    assert help_res.exit_code == 0
    for flag in ("--device", "--gpu-id", "--fp16", "--batch-size", "--segment-size", "--overlap", "--chunk-duration"):
        assert flag in help_res.output
