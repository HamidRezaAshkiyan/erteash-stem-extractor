"""End-to-end batch extraction pipeline with resume, error isolation, and reporting."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

from erteash_stems.audio_analysis import (
    estimate_bpm,
    estimate_musical_key,
    inspect_source_quality,
)
from erteash_stems.audio_io import (
    export_audio_file,
    export_demo_clip,
    find_best_demo_window,
    load_audio_float32,
    trim_silence,
)
from erteash_stems.config import SUPPORTED_AUDIO_EXTENSIONS, ExtractOptions
from erteash_stems.manifest import ManifestTrackEntry, write_erteash_manifests
from erteash_stems.metadata import extract_metadata, save_cover_image
from erteash_stems.separator import StemSeparatorEngine
from erteash_stems.slugify import slugify_track_name


@dataclass
class TrackResult:
    """Result record for one processed audio file."""

    input_path: str
    slug: str
    title: str
    singer: str
    status: str  # "ok" | "skipped" | "error"
    elapsed_sec: float = 0.0
    duration_sec: int = 0
    full_path: Optional[str] = None
    inst_path: Optional[str] = None
    vocal_path: Optional[str] = None
    demo_full_path: Optional[str] = None
    demo_inst_path: Optional[str] = None
    demo_vocal_path: Optional[str] = None
    cover_path: Optional[str] = None
    demo_start_sec: Optional[float] = None
    bpm: Optional[int] = None
    musical_key: Optional[str] = None
    source_codec: Optional[str] = None
    source_bitrate_kbps: Optional[int] = None
    source_sample_rate: Optional[int] = None
    quality_warnings: list[str] = field(default_factory=list)
    extra_stem_paths: dict[str, str] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class BatchReport:
    """Summary of an entire extraction batch."""

    output_dir: str
    quality: str
    output_format: str
    device: str
    total_files: int
    mode: str = "vocal_inst"
    cancelled: bool = False
    succeeded: int = 0
    skipped: int = 0
    failed: int = 0
    total_elapsed_sec: float = 0.0
    manifest_csv: Optional[str] = None
    manifest_json: Optional[str] = None
    tracks: list[TrackResult] = field(default_factory=list)


ProgressCallback = Callable[[int, int, str, str], None]
# Signature: (current_index_1based, total, track_name, status_message)


def discover_audio_files(
    inputs: list[Path], recursive: bool = False
) -> list[Path]:
    """Expand files and folders into a sorted, deduplicated list of audio files."""
    found: list[Path] = []
    seen: set[Path] = set()

    for raw in inputs:
        p = raw.expanduser().resolve()
        if not p.exists():
            continue
        if p.is_file():
            if p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS and p not in seen:
                seen.add(p)
                found.append(p)
        elif p.is_dir():
            iterator = p.rglob("*") if recursive else p.iterdir()
            for child in sorted(iterator):
                if (
                    child.is_file()
                    and not child.name.startswith(".")
                    and child.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
                ):
                    resolved = child.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        found.append(resolved)
    return found


def _join_url(prefix: str, filename: str) -> str:
    clean_prefix = prefix.rstrip("/")
    return f"{clean_prefix}/{filename}" if clean_prefix else f"/{filename}"


def run_batch_extraction(
    inputs: list[Path],
    options: ExtractOptions,
    *,
    engine: Optional[StemSeparatorEngine] = None,
    on_progress: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> BatchReport:
    """
    Run vocal/instrumental (or karaoke / 4-stem) extraction across all discovered tracks.

    - Reuses one loaded model instance across tracks for speed & memory safety.
    - Supports `--skip-existing` so interrupted batches resume cleanly.
    - Supports cooperative cancellation via `cancel_event`.
    - Isolates per-track errors so one bad file never aborts a batch.
    - Writes `bulk-manifest.csv`, `bulk-manifest.json`, and `batch-report.json`.
    """
    t0 = time.perf_counter()
    files = discover_audio_files(inputs, recursive=options.recursive)
    options.output_dir.mkdir(parents=True, exist_ok=True)

    owns_engine = engine is None
    if engine is None:
        engine = StemSeparatorEngine(
            quality=options.quality,
            mode=options.mode,
            dereverb_vocals=options.dereverb_vocals,
            custom_model=options.custom_model,
            model_dir=options.model_dir,
            device=options.device,
            gpu_id=options.gpu_id,
            use_fp16=options.use_fp16,
            batch_size=options.batch_size,
            segment_size=options.segment_size,
            overlap=options.overlap,
            chunk_duration=options.chunk_duration,
            torch_compile=options.torch_compile,
            cpu_fallback_on_oom=options.cpu_fallback_on_oom,
            sample_rate=options.sample_rate,
            offline_mode=options.offline_mode,
            proxy_url=options.proxy_url,
        )

    ext = options.output_format.value
    report = BatchReport(
        output_dir=str(options.output_dir.resolve()),
        quality=options.quality.value,
        output_format=ext,
        device=engine.resolved_device,
        total_files=len(files),
        mode=options.mode.value,
    )
    manifest_entries: list[ManifestTrackEntry] = []
    used_slugs: set[str] = set()

    try:
        for idx, audio_path in enumerate(files, start=1):
            if cancel_event is not None and cancel_event.is_set():
                report.cancelled = True
                if on_progress:
                    on_progress(idx, len(files), audio_path.name, "Cancelled by user.")
                break

            track_t0 = time.perf_counter()
            meta = extract_metadata(audio_path)

            base_slug = slugify_track_name(
                meta.title or audio_path.stem, ascii_only=options.ascii_slugs
            )
            slug = base_slug
            suffix_num = 2
            while slug in used_slugs:
                slug = f"{base_slug}-{suffix_num}"
                suffix_num += 1
            used_slugs.add(slug)

            full_path = options.output_dir / f"{slug}-full.{ext}"
            inst_path = options.output_dir / f"{slug}-inst.{ext}"
            vocal_path = options.output_dir / f"{slug}-vocal.{ext}"
            demo_full_path = options.output_dir / f"{slug}-demo-full.{ext}"
            demo_inst_path = options.output_dir / f"{slug}-demo-inst.{ext}"
            demo_vocal_path = options.output_dir / f"{slug}-demo-vocal.{ext}"
            cover_path = options.output_dir / f"{slug}-cover.jpg"

            def notify(msg: str) -> None:
                if on_progress:
                    on_progress(idx, len(files), audio_path.name, msg)

            # Resume / skip-existing check
            required_exist = (
                full_path.exists() and inst_path.exists() and vocal_path.exists()
            )
            if options.generate_demos:
                required_exist = required_exist and (
                    demo_full_path.exists()
                    and demo_inst_path.exists()
                    and demo_vocal_path.exists()
                )

            if options.skip_existing and required_exist:
                notify("Skipped (outputs already exist)")
                report.skipped += 1
                res = TrackResult(
                    input_path=str(audio_path),
                    slug=slug,
                    title=meta.title,
                    singer=meta.singer,
                    status="skipped",
                    elapsed_sec=round(time.perf_counter() - track_t0, 2),
                    duration_sec=meta.duration_sec,
                    full_path=str(full_path),
                    inst_path=str(inst_path),
                    vocal_path=str(vocal_path),
                    demo_full_path=str(demo_full_path) if demo_full_path.exists() else None,
                    demo_inst_path=str(demo_inst_path) if demo_inst_path.exists() else None,
                    demo_vocal_path=str(demo_vocal_path) if demo_vocal_path.exists() else None,
                    cover_path=str(cover_path) if cover_path.exists() else None,
                )
                report.tracks.append(res)
                manifest_entries.append(
                    _build_manifest_entry(
                        slug=slug,
                        meta=meta,
                        options=options,
                        ext=ext,
                        has_demos=demo_full_path.exists(),
                        has_cover=cover_path.exists(),
                    )
                )
                continue

            try:
                notify("Inspecting source quality & loading master audio...")
                src_quality = inspect_source_quality(audio_path)
                for warn in src_quality.warnings:
                    notify(f"Quality warning: {warn}")

                full_audio, sr = load_audio_float32(
                    audio_path, target_sr=options.sample_rate
                )
                duration_sec = meta.duration_sec or int(round(full_audio.shape[0] / float(sr)))
                meta.duration_sec = duration_sec

                # Auto-detect BPM and Musical Key when ID3/file tags are absent
                if options.auto_detect_bpm_key and (not meta.bpm_from_tag or not meta.key_from_tag):
                    notify("Analyzing BPM & musical key...")
                    if not meta.bpm_from_tag:
                        meta.bpm = estimate_bpm(full_audio, sr)
                    if not meta.key_from_tag:
                        meta.musical_key = estimate_musical_key(full_audio, sr)

                # Extract cover art if embedded
                saved_cover: Optional[Path] = None
                if options.extract_cover and meta.cover_bytes:
                    notify("Extracting embedded cover art...")
                    saved_cover = save_cover_image(meta.cover_bytes, cover_path)

                # Run vocal/instrumental separation
                stems = engine.separate(audio_path, on_status=notify)

                full_export = full_audio
                inst_export = stems.instrumental
                vocal_export = stems.vocals
                if options.trim_silence:
                    full_export = trim_silence(full_export, sr)
                    inst_export = trim_silence(inst_export, stems.sample_rate)
                    vocal_export = trim_silence(vocal_export, stems.sample_rate)

                # Export studio-quality stems
                notify(f"Exporting {ext.upper()} stems (full / inst / vocal)...")
                export_audio_file(
                    full_export, sr, full_path, options.output_format, options.peak_ceiling_db
                )
                export_audio_file(
                    inst_export,
                    stems.sample_rate,
                    inst_path,
                    options.output_format,
                    options.peak_ceiling_db,
                )
                export_audio_file(
                    vocal_export,
                    stems.sample_rate,
                    vocal_path,
                    options.output_format,
                    options.peak_ceiling_db,
                )

                extra_stem_paths: dict[str, str] = {}
                for stem_name, stem_arr in getattr(stems, "extra_stems", {}).items():
                    s_export = (
                        trim_silence(stem_arr, stems.sample_rate)
                        if options.trim_silence
                        else stem_arr
                    )
                    s_path = options.output_dir / f"{slug}-{stem_name}.{ext}"
                    export_audio_file(
                        s_export,
                        stems.sample_rate,
                        s_path,
                        options.output_format,
                        options.peak_ceiling_db,
                    )
                    extra_stem_paths[stem_name] = str(s_path)

                # Export frame-aligned 30s chorus demo clips
                demo_start: Optional[float] = None
                if options.generate_demos:
                    if options.demo_start_sec is not None:
                        demo_start = max(0.0, options.demo_start_sec)
                        demo_dur = min(
                            options.demo_duration_sec,
                            max(0.0, (full_audio.shape[0] / float(sr)) - demo_start),
                        )
                    else:
                        demo_start, demo_dur = find_best_demo_window(
                            full_audio, sr, options.demo_duration_sec
                        )

                    notify(
                        f"Generating {int(round(demo_dur))}s demo clips (from {int(round(demo_start))}s)..."
                    )
                    export_demo_clip(
                        full_audio,
                        sr,
                        demo_full_path,
                        options.output_format,
                        demo_start,
                        demo_dur,
                        options.demo_fade_in_sec,
                        options.demo_fade_out_sec,
                        options.peak_ceiling_db,
                        target_lufs=options.normalize_demo_lufs,
                    )
                    export_demo_clip(
                        stems.instrumental,
                        stems.sample_rate,
                        demo_inst_path,
                        options.output_format,
                        demo_start,
                        demo_dur,
                        options.demo_fade_in_sec,
                        options.demo_fade_out_sec,
                        options.peak_ceiling_db,
                        target_lufs=options.normalize_demo_lufs,
                    )
                    export_demo_clip(
                        stems.vocals,
                        stems.sample_rate,
                        demo_vocal_path,
                        options.output_format,
                        demo_start,
                        demo_dur,
                        options.demo_fade_in_sec,
                        options.demo_fade_out_sec,
                        options.peak_ceiling_db,
                        target_lufs=options.normalize_demo_lufs,
                    )

                elapsed = round(time.perf_counter() - track_t0, 2)
                notify(f"Done in {elapsed:.1f}s")
                report.succeeded += 1
                report.tracks.append(
                    TrackResult(
                        input_path=str(audio_path),
                        slug=slug,
                        title=meta.title,
                        singer=meta.singer,
                        status="ok",
                        elapsed_sec=elapsed,
                        duration_sec=duration_sec,
                        full_path=str(full_path),
                        inst_path=str(inst_path),
                        vocal_path=str(vocal_path),
                        demo_full_path=str(demo_full_path) if options.generate_demos else None,
                        demo_inst_path=str(demo_inst_path) if options.generate_demos else None,
                        demo_vocal_path=str(demo_vocal_path) if options.generate_demos else None,
                        cover_path=str(saved_cover) if saved_cover else None,
                        demo_start_sec=round(demo_start, 2) if demo_start is not None else None,
                        bpm=meta.bpm,
                        musical_key=meta.musical_key,
                        source_codec=src_quality.codec,
                        source_bitrate_kbps=src_quality.bitrate_kbps,
                        source_sample_rate=src_quality.sample_rate,
                        quality_warnings=list(src_quality.warnings),
                        extra_stem_paths=extra_stem_paths,
                    )
                )
                manifest_entries.append(
                    _build_manifest_entry(
                        slug=slug,
                        meta=meta,
                        options=options,
                        ext=ext,
                        has_demos=options.generate_demos,
                        has_cover=saved_cover is not None,
                    )
                )

            except Exception as exc:
                elapsed = round(time.perf_counter() - track_t0, 2)
                notify(f"Failed: {exc}")
                report.failed += 1
                report.tracks.append(
                    TrackResult(
                        input_path=str(audio_path),
                        slug=slug,
                        title=meta.title,
                        singer=meta.singer,
                        status="error",
                        elapsed_sec=elapsed,
                        duration_sec=meta.duration_sec,
                        error=str(exc),
                    )
                )

        if options.generate_manifest and manifest_entries:
            csv_path, json_path = write_erteash_manifests(
                manifest_entries, options.output_dir
            )
            report.manifest_csv = str(csv_path)
            report.manifest_json = str(json_path)

    finally:
        if owns_engine:
            engine.close()

    report.total_elapsed_sec = round(time.perf_counter() - t0, 2)
    report_path = options.output_dir / "batch-report.json"
    report_path.write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def _build_manifest_entry(
    *,
    slug: str,
    meta: object,
    options: ExtractOptions,
    ext: str,
    has_demos: bool,
    has_cover: bool,
) -> ManifestTrackEntry:
    full_url = _join_url(options.url_prefix, f"{slug}-full.{ext}")
    inst_url = _join_url(options.url_prefix, f"{slug}-inst.{ext}")
    vocal_url = _join_url(options.url_prefix, f"{slug}-vocal.{ext}")

    demo_full = (
        _join_url(options.url_prefix, f"{slug}-demo-full.{ext}")
        if has_demos
        else full_url
    )
    demo_inst = (
        _join_url(options.url_prefix, f"{slug}-demo-inst.{ext}")
        if has_demos
        else inst_url
    )
    demo_vocal = (
        _join_url(options.url_prefix, f"{slug}-demo-vocal.{ext}")
        if has_demos
        else vocal_url
    )
    cover_url = (
        _join_url(options.cover_url_prefix, f"{slug}-cover.jpg") if has_cover else None
    )

    return ManifestTrackEntry(
        slug=slug,
        title=getattr(meta, "title"),
        singer=getattr(meta, "singer"),
        producer=options.default_producer,
        album=getattr(meta, "album"),
        release_year=getattr(meta, "release_year"),
        category=options.default_category,
        emotion=options.default_emotion,
        bpm=getattr(meta, "bpm"),
        musical_key=getattr(meta, "musical_key"),
        duration_sec=getattr(meta, "duration_sec"),
        instruments="لاین‌های مجزای بی‌کلام و وکال استودیویی",
        price_full=options.default_price_stem,
        price_instrumental=options.default_price_stem,
        price_vocal=options.default_price_stem,
        price_bundle=options.default_price_bundle,
        full_audio_url=full_url,
        instrumental_audio_url=inst_url,
        vocal_audio_url=vocal_url,
        demo_full_url=demo_full,
        demo_instrumental_url=demo_inst,
        demo_vocal_url=demo_vocal,
        cover_image_url=cover_url,
    )
