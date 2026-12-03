"""Scriptable CLI for Erteash Stem Extractor (`erteash-stems`)."""

from __future__ import annotations

import json
import platform
import shutil
import sys
import webbrowser
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from erteash_stems import __version__
from erteash_stems.config import (
    DEREVERB_MODEL_FILENAME,
    MODE_SPECS,
    PRESET_SPECS,
    DeviceChoice,
    ExtractOptions,
    OutputFormat,
    QualityPreset,
    SeparationMode,
    default_model_cache_dir,
    detect_best_device,
    env_offline_mode,
    inspect_hardware_acceleration,
)
from erteash_stems.pipeline import run_batch_extraction

app = typer.Typer(
    name="erteash-stems",
    help="Studio-grade vocal & instrumental stem extractor for Erteash Studio V2.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


@app.command()
def extract(
    inputs: Annotated[
        list[Path],
        typer.Argument(
            exists=True,
            help="One or more audio files or directories containing music tracks.",
        ),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "-o",
            "--output-dir",
            help="Destination folder for stems, demos, covers, and bulk manifests.",
        ),
    ] = Path("./output"),
    quality: Annotated[
        QualityPreset,
        typer.Option(
            "-q",
            "--quality",
            case_sensitive=False,
            help="Separation preset: high (BS-RoFormer 1297), ultra (2-model ensemble), fast (MDX-NET).",
        ),
    ] = QualityPreset.HIGH,
    mode: Annotated[
        SeparationMode,
        typer.Option(
            "-m",
            "--mode",
            case_sensitive=False,
            help="Separation mode: vocal_inst (2-stem), karaoke (keep backing vocals), four_stem (Demucs v4).",
        ),
    ] = SeparationMode.VOCAL_INST,
    dereverb: Annotated[
        bool,
        typer.Option(
            "--dereverb/--no-dereverb",
            help="Apply optional Mel-Band RoFormer vocal de-reverb cleanup pass.",
        ),
    ] = False,
    model: Annotated[
        Optional[str],
        typer.Option(
            "--model",
            help="Override with a specific audio-separator model checkpoint filename.",
        ),
    ] = None,
    fmt: Annotated[
        OutputFormat,
        typer.Option(
            "-f",
            "--format",
            case_sensitive=False,
            help="Output audio format: wav (24-bit), flac (24-bit lossless), or mp3 (320kbps).",
        ),
    ] = OutputFormat.WAV,
    demos: Annotated[
        bool,
        typer.Option(
            "--demos/--no-demos",
            help="Generate frame-aligned 30s chorus demo clips (-demo-full/-inst/-vocal).",
        ),
    ] = True,
    demo_duration: Annotated[
        float,
        typer.Option("--demo-duration", help="Demo clip duration in seconds."),
    ] = 30.0,
    demo_start: Annotated[
        Optional[float],
        typer.Option(
            "--demo-start",
            help="Fixed demo start offset in seconds (default: auto chorus peak detection).",
        ),
    ] = None,
    cover: Annotated[
        bool,
        typer.Option(
            "--cover/--no-cover",
            help="Extract embedded cover art to <slug>-cover.jpg.",
        ),
    ] = True,
    manifest: Annotated[
        bool,
        typer.Option(
            "--erteash-manifest/--no-erteash-manifest",
            help="Generate bulk-manifest.csv (UTF-8 BOM) and bulk-manifest.json for Erteash Studio V2.",
        ),
    ] = True,
    url_prefix: Annotated[
        str,
        typer.Option(
            "--url-prefix",
            help="URL path prefix written into bulk manifests (e.g. /audio or /uploads).",
        ),
    ] = "/audio",
    recursive: Annotated[
        bool,
        typer.Option(
            "-r", "--recursive", help="Recursively scan subdirectories for audio files."
        ),
    ] = False,
    skip_existing: Annotated[
        bool,
        typer.Option(
            "--skip-existing/--force",
            help="Skip tracks whose outputs already exist (enables clean batch resume).",
        ),
    ] = True,
    ascii_slugs: Annotated[
        bool,
        typer.Option(
            "--ascii-slugs",
            help="Force ASCII-only output filenames instead of preserving Unicode/Persian slugs.",
        ),
    ] = False,
    device: Annotated[
        DeviceChoice,
        typer.Option(
            "--device",
            case_sensitive=False,
            help="Compute backend: auto (CUDA/MPS/DirectML/CPU), cuda, mps, directml, or cpu.",
        ),
    ] = DeviceChoice.AUTO,
    gpu_id: Annotated[
        int,
        typer.Option(
            "--gpu-id",
            min=0,
            help="Target GPU device index on multi-GPU machines (e.g. 0, 1).",
        ),
    ] = 0,
    fp16: Annotated[
        Optional[bool],
        typer.Option(
            "--fp16/--no-fp16",
            help="Use FP16 half-precision autocast on GPU (default: auto-enabled on CUDA).",
        ),
    ] = None,
    batch_size: Annotated[
        int,
        typer.Option(
            "--batch-size",
            min=1,
            max=16,
            help="Inference batch size (1=safe default; 2-4=faster on 8GB+ GPUs).",
        ),
    ] = 1,
    segment_size: Annotated[
        int,
        typer.Option(
            "--segment-size",
            min=32,
            max=1024,
            help="MDX/MDXC window size (128=low VRAM, 256=standard, 512=high VRAM).",
        ),
    ] = 256,
    overlap: Annotated[
        int,
        typer.Option(
            "--overlap",
            min=2,
            max=16,
            help="MDXC chunk overlap passes (higher = smoother transitions, slower).",
        ),
    ] = 8,
    chunk_duration: Annotated[
        Optional[float],
        typer.Option(
            "--chunk-duration",
            help="Optional audio chunk duration in seconds to cap VRAM on long tracks.",
        ),
    ] = None,
    torch_compile: Annotated[
        bool,
        typer.Option(
            "--torch-compile/--no-torch-compile",
            help="Enable experimental PyTorch 2.x torch.compile acceleration on CUDA.",
        ),
    ] = False,
    model_dir: Annotated[
        Optional[Path],
        typer.Option(
            "--model-dir",
            help="Directory for caching downloaded separation model weights.",
        ),
    ] = None,
    normalize_demos: Annotated[
        bool,
        typer.Option(
            "--normalize-demos/--no-normalize-demos",
            help="Normalize 30s demo clips to -14 LUFS for consistent playback volume.",
        ),
    ] = True,
    trim_silence: Annotated[
        bool,
        typer.Option(
            "--trim-silence/--no-trim-silence",
            help="Trim leading and trailing silence from exported stems.",
        ),
    ] = False,
    offline: Annotated[
        bool,
        typer.Option(
            "--offline",
            help="Strict offline mode: use only locally cached models and never access the network.",
        ),
    ] = False,
    proxy: Annotated[
        Optional[str],
        typer.Option(
            "--proxy",
            help="Optional HTTP/HTTPS proxy URL for downloading AI models (e.g. http://127.0.0.1:7890).",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Print machine-readable JSON batch report to stdout (ideal for scripting).",
        ),
    ] = False,
) -> None:
    """Extract high-quality vocal & instrumental stems from one or many music files."""
    opts = ExtractOptions(
        output_dir=output_dir,
        quality=quality,
        mode=mode,
        dereverb_vocals=dereverb,
        custom_model=model,
        output_format=fmt,
        generate_demos=demos,
        demo_duration_sec=demo_duration,
        demo_start_sec=demo_start,
        extract_cover=cover,
        generate_manifest=manifest,
        url_prefix=url_prefix,
        cover_url_prefix=url_prefix,
        skip_existing=skip_existing,
        recursive=recursive,
        ascii_slugs=ascii_slugs,
        device=device,
        gpu_id=gpu_id,
        use_fp16=fp16,
        batch_size=batch_size,
        segment_size=segment_size,
        overlap=overlap,
        chunk_duration=chunk_duration,
        torch_compile=torch_compile,
        model_dir=model_dir or default_model_cache_dir(),
        normalize_demo_lufs=-14.0 if normalize_demos else None,
        trim_silence=trim_silence,
        offline_mode=offline or env_offline_mode(),
        proxy_url=proxy,
    )

    if not json_output:
        resolved_dev = detect_best_device(device)
        preset_label = model or PRESET_SPECS[quality].label
        console.print(
            f"[bold cyan]Erteash Stem Extractor v{__version__}[/bold cyan]  "
            f"Preset: [green]{preset_label}[/green] | Format: [yellow]{fmt.value.upper()}[/yellow] | "
            f"Device: [magenta]{resolved_dev}[/magenta]"
        )

    def on_progress(idx: int, total: int, track_name: str, msg: str) -> None:
        if not json_output:
            console.print(f"[dim][{idx}/{total}][/dim] [bold]{track_name}[/bold] — {msg}")

    report = run_batch_extraction(inputs, opts, on_progress=on_progress)

    if json_output:
        typer.echo(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    else:
        table = Table(title="Batch Extraction Summary")
        table.add_column("Track", style="bold")
        table.add_column("Slug")
        table.add_column("Status")
        table.add_column("Time", justify="right")
        for t in report.tracks:
            color = {"ok": "green", "skipped": "yellow", "error": "red"}.get(t.status, "white")
            table.add_row(
                t.title,
                t.slug,
                f"[{color}]{t.status}[/{color}]",
                f"{t.elapsed_sec:.1f}s",
            )
        console.print(table)
        console.print(
            f"[bold]Completed:[/bold] {report.succeeded} succeeded, "
            f"{report.skipped} skipped, {report.failed} failed "
            f"in {report.total_elapsed_sec:.1f}s."
        )
        if report.manifest_csv:
            console.print(f"Erteash CSV Manifest:  [cyan]{report.manifest_csv}[/cyan]")
        if report.manifest_json:
            console.print(f"Erteash JSON Manifest: [cyan]{report.manifest_json}[/cyan]")

    if report.total_files == 0:
        if not json_output:
            console.print("[yellow]No supported audio files found.[/yellow]")
        raise typer.Exit(code=2)

    if report.failed > 0:
        raise typer.Exit(code=1)


@app.command()
def models(
    model_dir: Annotated[
        Optional[Path],
        typer.Option("--model-dir", help="Model cache directory to inspect."),
    ] = None,
) -> None:
    """List available separation presets, model checkpoints, and local cache status."""
    cache = model_dir or default_model_cache_dir()
    table = Table(title=f"Separation Presets (Cache: {cache})")
    table.add_column("Preset", style="bold cyan")
    table.add_column("Models", overflow="fold")
    table.add_column("Est. Size", justify="right")
    table.add_column("Cached")

    for spec in PRESET_SPECS.values():
        cached_all = all((cache / m).exists() for m in spec.models)
        status = "[green]Yes[/green]" if cached_all else "[dim]Auto-download on first run[/dim]"
        table.add_row(
            f"{spec.preset.value} ({spec.friendly_label})",
            "\n".join(spec.models),
            f"~{spec.approx_download_mb} MB",
            status,
        )
    for mspec in MODE_SPECS.values():
        if not mspec.models:
            continue
        cached_all = all((cache / m).exists() for m in mspec.models)
        status = "[green]Yes[/green]" if cached_all else "[dim]Auto-download on first run[/dim]"
        table.add_row(
            f"mode:{mspec.mode.value} ({mspec.friendly_label})",
            "\n".join(mspec.models),
            f"~{mspec.approx_download_mb} MB",
            status,
        )
    derev_cached = (cache / DEREVERB_MODEL_FILENAME).exists()
    table.add_row(
        "dereverb (Vocal De-Reverb)",
        DEREVERB_MODEL_FILENAME,
        "~910 MB",
        "[green]Yes[/green]" if derev_cached else "[dim]Auto-download on first run[/dim]",
    )
    console.print(table)


@app.command()
def doctor() -> None:
    """Check Python version, PyTorch MPS/CUDA acceleration, ffmpeg, and disk space."""
    table = Table(title=f"Erteash Stem Extractor v{__version__} — Environment Check")
    table.add_column("Component", style="bold")
    table.add_column("Status")
    table.add_column("Details")

    py_ver = platform.python_version()
    py_ok = (3, 10) <= sys.version_info[:2] < (3, 13)
    table.add_row(
        "Python",
        "[green]OK[/green]" if py_ok else "[yellow]WARN[/yellow]",
        f"{py_ver} ({sys.executable})",
    )

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    table.add_row(
        "FFmpeg / FFprobe",
        "[green]OK[/green]" if (ffmpeg_bin and ffprobe_bin) else "[red]MISSING[/red]",
        f"{ffmpeg_bin or 'not found'}",
    )

    hw = inspect_hardware_acceleration()
    if hw.torch_version:
        cuda_str = f"CUDA={hw.cuda_available}" + (f" ({hw.cuda_version})" if hw.cuda_version else "")
        table.add_row(
            "PyTorch",
            "[green]OK[/green]",
            f"v{hw.torch_version} | active={hw.active_device} ({cuda_str}, MPS={hw.mps_available}, DirectML={hw.directml_available})",
        )
    else:
        table.add_row("PyTorch", "[red]ERROR[/red]", "PyTorch could not be imported")

    if hw.gpus:
        gpu_lines = [
            f"[{g.index}] {g.name}" + (f" ({g.vram_gb:.1f} GB VRAM)" if g.vram_gb else "")
            for g in hw.gpus
        ]
        table.add_row("GPU Accelerator", "[green]GPU READY[/green]", "\n".join(gpu_lines))
    else:
        table.add_row("GPU Accelerator", "[yellow]CPU ONLY[/yellow]", "No CUDA, Apple MPS, or DirectML GPU active")

    if hw.onnx_providers:
        ort_status = "[green]GPU[/green]" if hw.onnx_gpu_available else "[yellow]CPU[/yellow]"
        table.add_row("ONNX Runtime", ort_status, ", ".join(hw.onnx_providers))
    else:
        table.add_row("ONNX Runtime", "[yellow]WARN[/yellow]", "onnxruntime not detected")

    try:
        import audio_separator

        table.add_row("audio-separator", "[green]OK[/green]", str(Path(audio_separator.__file__).parent))
    except Exception as exc:
        table.add_row("audio-separator", "[red]ERROR[/red]", str(exc))

    usage = shutil.disk_usage(Path.cwd())
    free_gb = usage.free / (1024**3)
    table.add_row(
        "Disk Free",
        "[green]OK[/green]" if free_gb >= 5.0 else "[yellow]LOW[/yellow]",
        f"{free_gb:.1f} GB available",
    )

    console.print(table)
    for warn in hw.warnings:
        console.print(f"[yellow]⚠ {warn}[/yellow]")


@app.command()
def watch(
    inbox_dir: Annotated[
        Path,
        typer.Argument(help="Inbox folder to watch for newly dropped audio files."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "-o",
            "--output-dir",
            help="Outbox folder where extracted stems and manifests are saved.",
        ),
    ] = Path("./output"),
    quality: Annotated[
        QualityPreset,
        typer.Option("-q", "--quality", case_sensitive=False, help="Quality preset."),
    ] = QualityPreset.HIGH,
    mode: Annotated[
        SeparationMode,
        typer.Option("-m", "--mode", case_sensitive=False, help="Separation mode."),
    ] = SeparationMode.VOCAL_INST,
    dereverb: Annotated[
        bool,
        typer.Option("--dereverb/--no-dereverb", help="Apply vocal de-reverb pass."),
    ] = False,
    fmt: Annotated[
        OutputFormat,
        typer.Option("-f", "--format", case_sensitive=False, help="Output audio format."),
    ] = OutputFormat.WAV,
    interval: Annotated[
        float,
        typer.Option("--interval", help="Polling interval in seconds."),
    ] = 3.0,
    recursive: Annotated[
        bool,
        typer.Option("-r", "--recursive", help="Watch subfolders recursively."),
    ] = False,
    device: Annotated[
        DeviceChoice,
        typer.Option(
            "--device",
            case_sensitive=False,
            help="Compute backend: auto, cuda, mps, directml, or cpu.",
        ),
    ] = DeviceChoice.AUTO,
    gpu_id: Annotated[
        int,
        typer.Option("--gpu-id", min=0, help="Target GPU index on multi-GPU machines."),
    ] = 0,
    offline: Annotated[
        bool,
        typer.Option("--offline", help="Strict offline mode (cached models only)."),
    ] = False,
) -> None:
    """Watch an Inbox folder and automatically extract stems whenever new songs arrive."""
    import time as _time

    from erteash_stems.watcher import WatchFolderService

    opts = ExtractOptions(
        output_dir=output_dir,
        quality=quality,
        mode=mode,
        dereverb_vocals=dereverb,
        output_format=fmt,
        recursive=recursive,
        device=device,
        gpu_id=gpu_id,
        offline_mode=offline or env_offline_mode(),
        model_dir=default_model_cache_dir(),
    )

    service = WatchFolderService(
        inbox_dir=inbox_dir,
        options=opts,
        poll_interval_sec=interval,
        on_event=lambda line: console.print(line),
    )
    console.print(
        f"[bold cyan]Erteash Watch Folder v{__version__}[/bold cyan]  "
        f"[green]{inbox_dir}[/green] -> [yellow]{output_dir}[/yellow]  (Press Ctrl+C to stop)"
    )
    service.start()
    try:
        while service.is_running:
            _time.sleep(0.5)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopping watch folder...[/yellow]")
        service.stop()


@app.command()
def prefetch(
    quality: Annotated[
        QualityPreset,
        typer.Option("-q", "--quality", case_sensitive=False, help="Quality preset to pre-download."),
    ] = QualityPreset.HIGH,
    mode: Annotated[
        SeparationMode,
        typer.Option("-m", "--mode", case_sensitive=False, help="Separation mode to pre-download."),
    ] = SeparationMode.VOCAL_INST,
    dereverb: Annotated[
        bool,
        typer.Option("--dereverb/--no-dereverb", help="Also pre-download Vocal De-Reverb model."),
    ] = False,
    model_dir: Annotated[
        Optional[Path],
        typer.Option("--model-dir", help="Destination cache directory for downloaded models."),
    ] = None,
    proxy: Annotated[
        Optional[str],
        typer.Option("--proxy", help="Optional HTTP/HTTPS proxy URL."),
    ] = None,
) -> None:
    """Pre-download and cache AI models locally for 100% offline usage."""
    import tempfile

    from erteash_stems.separator import StemSeparatorEngine

    target_dir = model_dir or default_model_cache_dir()
    eng = StemSeparatorEngine(
        quality=quality,
        mode=mode,
        dereverb_vocals=dereverb,
        model_dir=target_dir,
        offline_mode=False,
        proxy_url=proxy,
    )
    console.print(f"[bold cyan]Prefetching AI models into {target_dir}...[/bold cyan]")
    with tempfile.TemporaryDirectory(prefix="erteash_prefetch_") as tmpdir:
        for model_name in eng.all_required_models:
            if eng.is_model_cached(model_name):
                console.print(f"  [green]✓ Already cached:[/green] {model_name}")
            else:
                console.print(f"  [yellow]↓ Downloading:[/yellow] {model_name} ...")
                eng._get_separator(model_name, Path(tmpdir))
                console.print(f"  [green]✓ Downloaded:[/green] {model_name}")
    eng.close()
    console.print("[bold green]All requested models are ready for offline mode![/bold green]")


@app.command()
def ui(
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8765,
    native: Annotated[
        bool,
        typer.Option(
            "--native/--browser",
            help="Open inside a native desktop window (pywebview) instead of a browser tab.",
        ),
    ] = False,
    no_open: Annotated[
        bool, typer.Option("--no-open", help="Do not automatically open the browser.")
    ] = False,
) -> None:
    """Launch the local Studio UI (native window or browser tab)."""
    from erteash_stems.desktop import launch_desktop_app

    url = f"http://{host}:{port}"
    console.print(f"[bold cyan]Starting Erteash Stem Extractor Studio UI at {url}[/bold cyan]")
    launch_desktop_app(
        host=host,
        port=port,
        native=native,
        open_browser_fallback=not no_open,
    )


if __name__ == "__main__":
    app()
