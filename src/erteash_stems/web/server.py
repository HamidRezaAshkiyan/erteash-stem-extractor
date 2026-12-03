"""FastAPI local Studio Web UI server with batch queue, editors, waveform recutter, and watch folder."""

from __future__ import annotations

import asyncio
import io
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from erteash_stems import __version__
from erteash_stems.audio_analysis import compute_waveform_peaks
from erteash_stems.audio_io import export_demo_clip, load_audio_float32
from erteash_stems.config import (
    DEREVERB_MODEL_FILENAME,
    DEREVERB_PRO_NAME,
    MODE_SPECS,
    PRESET_SPECS,
    DeviceChoice,
    ExtractOptions,
    OutputFormat,
    QualityPreset,
    SeparationMode,
    default_export_dir,
    default_model_cache_dir,
    detect_best_device,
    env_offline_mode,
    inspect_hardware_acceleration,
)
from erteash_stems.manifest import ManifestTrackEntry, write_erteash_manifests
from erteash_stems.metadata import save_cover_image
from erteash_stems.pipeline import BatchReport, run_batch_extraction
from erteash_stems.watcher import WatchFolderService

STATIC_DIR = Path(__file__).resolve().parent / "static"
JOBS_ROOT = Path.cwd() / "jobs"
HISTORY_FILE = JOBS_ROOT / "history.json"

app = FastAPI(title="Erteash Stem Extractor Studio UI", version=__version__)


@dataclass
class JobState:
    job_id: str
    status: str  # "queued" | "running" | "done" | "cancelled" | "error"
    output_dir: Path
    quality: str
    output_format: str
    mode: str = "vocal_inst"
    created_at: float = field(default_factory=time.time)
    progress_index: int = 0
    progress_total: int = 0
    current_track: str = ""
    current_message: str = "Queued..."
    downloading_model: Optional[str] = None
    logs: list[str] = field(default_factory=list)
    report: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def snapshot(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "output_dir": str(self.output_dir),
            "quality": self.quality,
            "mode": self.mode,
            "output_format": self.output_format,
            "created_at": self.created_at,
            "progress_index": self.progress_index,
            "progress_total": self.progress_total,
            "current_track": self.current_track,
            "current_message": self.current_message,
            "downloading_model": self.downloading_model,
            "logs": self.logs[-80:],
            "report": self.report,
            "error": self.error,
        }


_JOBS: dict[str, JobState] = {}
_JOBS_LOCK = threading.Lock()
_WATCHER: Optional[WatchFolderService] = None
_WATCHER_LOCK = threading.Lock()


def _persist_history() -> None:
    """Save recent job metadata to `JOBS_ROOT/history.json` so history survives restarts."""
    try:
        JOBS_ROOT.mkdir(parents=True, exist_ok=True)
        with _JOBS_LOCK:
            records = []
            for job in sorted(_JOBS.values(), key=lambda j: j.created_at, reverse=True)[:40]:
                records.append(
                    {
                        "job_id": job.job_id,
                        "status": job.status,
                        "output_dir": str(job.output_dir),
                        "quality": job.quality,
                        "mode": job.mode,
                        "output_format": job.output_format,
                        "created_at": job.created_at,
                        "current_message": job.current_message,
                        "error": job.error,
                    }
                )
        HISTORY_FILE.write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except Exception:
        pass


def _load_history() -> None:
    """Load persisted jobs from `history.json` and their `batch-report.json` files."""
    if not HISTORY_FILE.exists():
        return
    try:
        records = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            return
        with _JOBS_LOCK:
            for rec in records:
                jid = rec.get("job_id")
                out_str = rec.get("output_dir")
                if not jid or not out_str or jid in _JOBS:
                    continue
                out_dir = Path(out_str)
                report_data = None
                rp = out_dir / "batch-report.json"
                if rp.exists():
                    try:
                        report_data = json.loads(rp.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                status = rec.get("status", "done")
                if status in ("queued", "running"):
                    status = "done" if report_data else "error"
                _JOBS[jid] = JobState(
                    job_id=jid,
                    status=status,
                    output_dir=out_dir,
                    quality=rec.get("quality", "high"),
                    mode=rec.get("mode", "vocal_inst"),
                    output_format=rec.get("output_format", "wav"),
                    created_at=float(rec.get("created_at", time.time())),
                    current_message=rec.get("current_message", "Loaded from history"),
                    report=report_data,
                    error=rec.get("error"),
                )
    except Exception:
        pass


_load_history()


def _get_job_or_404(job_id: str) -> JobState:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


def _free_disk_gb(path: Path) -> float:
    try:
        target = path if path.exists() else path.parent
        while not target.exists() and target.parent != target:
            target = target.parent
        return round(shutil.disk_usage(target).free / (1024**3), 2)
    except Exception:
        return 0.0


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/info")
async def api_info() -> dict[str, Any]:
    cache_dir = default_model_cache_dir()
    exp_dir = default_export_dir()
    hw = inspect_hardware_acceleration()
    return {
        "version": __version__,
        "device": hw.active_device,
        "hardware": hw.to_dict(),
        "default_output_dir": str(exp_dir),
        "model_cache_dir": str(cache_dir),
        "offline_mode": env_offline_mode(),
        "free_disk_gb": _free_disk_gb(exp_dir),
        "ffmpeg_ok": bool(shutil.which("ffmpeg") and shutil.which("ffprobe")),
        "presets": [
            {
                "id": spec.preset.value,
                "label": spec.label,
                "friendly_label": spec.friendly_label,
                "friendly_label_fa": spec.friendly_label_fa,
                "pro_name": spec.pro_name,
                "models": list(spec.models),
                "description": spec.description,
                "approx_download_mb": spec.approx_download_mb,
                "cached": all((cache_dir / m).exists() for m in spec.models),
            }
            for spec in PRESET_SPECS.values()
        ],
        "modes": [
            {
                "id": mspec.mode.value,
                "friendly_label": mspec.friendly_label,
                "friendly_label_fa": mspec.friendly_label_fa,
                "pro_name": mspec.pro_name,
                "models": list(mspec.models),
                "description": mspec.description,
                "description_fa": mspec.description_fa,
                "approx_download_mb": mspec.approx_download_mb,
                "cached": all((cache_dir / m).exists() for m in mspec.models)
                if mspec.models
                else True,
            }
            for mspec in MODE_SPECS.values()
        ],
        "dereverb": {
            "model": DEREVERB_MODEL_FILENAME,
            "pro_name": DEREVERB_PRO_NAME,
            "approx_download_mb": 910,
            "cached": (cache_dir / DEREVERB_MODEL_FILENAME).exists(),
        },
    }


@app.get("/api/diagnostics")
async def api_diagnostics() -> dict[str, Any]:
    """Return human-readable system diagnostics for troubleshooting / Copy Diagnostics."""
    cache_dir = default_model_cache_dir()
    cached_files = sorted(p.name for p in cache_dir.iterdir() if p.is_file()) if cache_dir.exists() else []
    hw = inspect_hardware_acceleration()
    return {
        "version": __version__,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "executable": sys.executable,
        "device": hw.active_device,
        "hardware": hw.to_dict(),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "free_disk_gb": _free_disk_gb(default_export_dir()),
        "model_cache_dir": str(cache_dir),
        "cached_models": cached_files,
        "offline_mode": env_offline_mode(),
        "default_output_dir": str(default_export_dir()),
    }


def _execute_job(job: JobState, input_paths: list[Path], options: ExtractOptions) -> None:
    with _JOBS_LOCK:
        job.status = "running"
        job.current_message = "Initializing separation engine..."

    def on_progress(idx: int, total: int, track_name: str, msg: str) -> None:
        with _JOBS_LOCK:
            job.progress_index = idx
            job.progress_total = total
            job.current_track = track_name
            job.current_message = msg
            if "Downloading AI model" in msg:
                job.downloading_model = msg
            elif "Separating" in msg or "Done" in msg or "Exporting" in msg:
                job.downloading_model = None
            job.logs.append(f"[{idx}/{total}] {track_name}: {msg}")

    try:
        report: BatchReport = run_batch_extraction(
            input_paths,
            options,
            on_progress=on_progress,
            cancel_event=job.cancel_event,
        )
        with _JOBS_LOCK:
            job.downloading_model = None
            job.report = asdict(report)
            if report.cancelled:
                job.status = "cancelled"
                job.current_message = (
                    f"Cancelled ({report.succeeded} completed before stop)"
                )
            else:
                job.status = "done"
                job.current_message = (
                    f"Finished: {report.succeeded} ok, {report.skipped} skipped, {report.failed} failed"
                )
    except Exception as exc:
        with _JOBS_LOCK:
            job.downloading_model = None
            job.status = "error"
            job.error = str(exc)
            job.current_message = f"Error: {exc}"
            job.logs.append(f"ERROR: {exc}")
    finally:
        _persist_history()


@app.get("/api/jobs")
async def list_jobs() -> dict[str, Any]:
    """List recent extraction batches (newest first)."""
    with _JOBS_LOCK:
        jobs = sorted(_JOBS.values(), key=lambda j: j.created_at, reverse=True)[:30]
        items = []
        for j in jobs:
            rep = j.report or {}
            items.append(
                {
                    "job_id": j.job_id,
                    "status": j.status,
                    "output_dir": str(j.output_dir),
                    "quality": j.quality,
                    "mode": j.mode,
                    "output_format": j.output_format,
                    "created_at": j.created_at,
                    "current_message": j.current_message,
                    "total_files": rep.get("total_files", j.progress_total),
                    "succeeded": rep.get("succeeded", 0),
                    "failed": rep.get("failed", 0),
                }
            )
    return {"jobs": items}


@app.post("/api/jobs")
async def create_job(
    files: list[UploadFile] = File(default=[]),
    local_path: str = Form(default=""),
    output_dir: str = Form(default=""),
    quality: str = Form(default="high"),
    mode: str = Form(default="vocal_inst"),
    dereverb_vocals: bool = Form(default=False),
    output_format: str = Form(default="wav"),
    generate_demos: bool = Form(default=True),
    normalize_demos: bool = Form(default=True),
    trim_silence: bool = Form(default=False),
    extract_cover: bool = Form(default=True),
    generate_manifest: bool = Form(default=True),
    recursive: bool = Form(default=False),
    skip_existing: bool = Form(default=True),
    offline_mode: bool = Form(default=False),
    proxy_url: str = Form(default=""),
    url_prefix: str = Form(default="/audio"),
    device: str = Form(default="auto"),
    gpu_id: int = Form(default=0),
    use_fp16: str = Form(default="auto"),
    batch_size: int = Form(default=1),
    segment_size: int = Form(default=256),
    overlap: int = Form(default=8),
    chunk_duration: str = Form(default=""),
) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    job_base = JOBS_ROOT / job_id
    uploads_dir = job_base / "uploads"

    if output_dir.strip():
        resolved_out = Path(output_dir.strip()).expanduser().resolve()
    else:
        resolved_out = (default_export_dir() / f"batch-{job_id}").resolve()

    # Pre-flight disk space check (require at least 0.5 GB free)
    free_gb = _free_disk_gb(resolved_out)
    if free_gb > 0 and free_gb < 0.5:
        raise HTTPException(
            status_code=400,
            detail=f"Not enough free disk space ({free_gb:.2f} GB available). Please free at least 1 GB before extracting.",
        )

    input_paths: list[Path] = []
    if files:
        uploads_dir.mkdir(parents=True, exist_ok=True)
        for uf in files:
            if not uf.filename:
                continue
            safe_name = Path(uf.filename).name
            dest = uploads_dir / safe_name
            with dest.open("wb") as f:
                shutil.copyfileobj(uf.file, f)
            input_paths.append(dest)

    if local_path.strip():
        lp = Path(local_path.strip()).expanduser().resolve()
        if not lp.exists():
            raise HTTPException(status_code=400, detail=f"Folder or file not found: {lp}")
        input_paths.append(lp)

    if not input_paths:
        raise HTTPException(
            status_code=400,
            detail="Please drop at least one audio file or choose a music folder first.",
        )

    try:
        q_enum = QualityPreset(quality.lower())
        m_enum = SeparationMode(mode.lower())
        f_enum = OutputFormat(output_format.lower())
        d_enum = DeviceChoice(device.lower())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    fp16_raw = use_fp16.strip().lower()
    if fp16_raw in ("true", "1", "yes", "on"):
        parsed_fp16: Optional[bool] = True
    elif fp16_raw in ("false", "0", "no", "off"):
        parsed_fp16 = False
    else:
        parsed_fp16 = None

    parsed_chunk: Optional[float] = None
    if chunk_duration.strip():
        try:
            val = float(chunk_duration.strip())
            if val > 0:
                parsed_chunk = val
        except ValueError:
            raise HTTPException(status_code=400, detail="chunk_duration must be a positive number.")

    opts = ExtractOptions(
        output_dir=resolved_out,
        quality=q_enum,
        mode=m_enum,
        dereverb_vocals=dereverb_vocals,
        output_format=f_enum,
        generate_demos=generate_demos,
        normalize_demo_lufs=-14.0 if normalize_demos else None,
        trim_silence=trim_silence,
        extract_cover=extract_cover,
        generate_manifest=generate_manifest,
        recursive=recursive,
        skip_existing=skip_existing,
        device=d_enum,
        gpu_id=max(0, int(gpu_id)),
        use_fp16=parsed_fp16,
        batch_size=max(1, min(16, int(batch_size))),
        segment_size=max(32, min(1024, int(segment_size))),
        overlap=max(2, min(16, int(overlap))),
        chunk_duration=parsed_chunk,
        offline_mode=offline_mode or env_offline_mode(),
        proxy_url=proxy_url.strip() or None,
        url_prefix=url_prefix.strip() or "/audio",
        cover_url_prefix=url_prefix.strip() or "/audio",
        model_dir=default_model_cache_dir(),
    )

    job = JobState(
        job_id=job_id,
        status="queued",
        output_dir=resolved_out,
        quality=q_enum.value,
        mode=m_enum.value,
        output_format=f_enum.value,
    )
    with _JOBS_LOCK:
        _JOBS[job_id] = job
    _persist_history()

    worker = threading.Thread(
        target=_execute_job, args=(job, input_paths, opts), daemon=True
    )
    worker.start()

    return job.snapshot()


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    return _get_job_or_404(job_id).snapshot()


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> dict[str, Any]:
    """Request cooperative cancellation of a running batch job."""
    job = _get_job_or_404(job_id)
    job.cancel_event.set()
    with _JOBS_LOCK:
        if job.status in ("queued", "running"):
            job.current_message = "Cancelling after current track..."
    return {"status": "cancelling", "job_id": job_id}


@app.get("/api/jobs/{job_id}/events")
async def stream_job_events(job_id: str) -> StreamingResponse:
    _get_job_or_404(job_id)

    async def event_generator():
        while True:
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
                if not job:
                    break
                snap = job.snapshot()
            yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
            if snap["status"] in ("done", "error", "cancelled"):
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/jobs/{job_id}/files/{filename}")
async def serve_job_file(job_id: str, filename: str) -> FileResponse:
    job = _get_job_or_404(job_id)
    safe_name = Path(filename).name
    target = (job.output_dir / safe_name).resolve()
    if target.parent != job.output_dir.resolve() or not target.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(target)


@app.get("/api/jobs/{job_id}/download-zip")
async def download_job_zip(job_id: str) -> StreamingResponse:
    """Package all exported stems, demos, covers, and manifests for a job into a ZIP download."""
    job = _get_job_or_404(job_id)
    if not job.output_dir.exists():
        raise HTTPException(status_code=404, detail="Output folder not found")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for child in sorted(job.output_dir.iterdir()):
            if child.is_file() and not child.name.startswith("."):
                zf.write(child, arcname=child.name)
    buf.seek(0)
    headers = {
        "Content-Disposition": f'attachment; filename="erteash-{job_id}.zip"'
    }
    return StreamingResponse(buf, media_type="application/zip", headers=headers)


# ---------------------------------------------------------------------------
# Inline Metadata, Pricing & Cover Editor
# ---------------------------------------------------------------------------


@app.get("/api/jobs/{job_id}/manifest")
async def get_job_manifest(job_id: str) -> dict[str, Any]:
    """Return editable bulk-manifest.json tracks for a job."""
    job = _get_job_or_404(job_id)
    json_path = job.output_dir / "bulk-manifest.json"
    if not json_path.exists():
        return {"tracks": []}
    try:
        tracks = json.loads(json_path.read_text(encoding="utf-8"))
        return {"tracks": tracks if isinstance(tracks, list) else []}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read manifest: {exc}")


@app.put("/api/jobs/{job_id}/manifest")
async def update_job_manifest(
    job_id: str, payload: dict[str, Any] = Body(...)
) -> dict[str, Any]:
    """Update track metadata/pricing and rewrite both bulk-manifest.csv and bulk-manifest.json."""
    job = _get_job_or_404(job_id)
    raw_tracks = payload.get("tracks")
    if not isinstance(raw_tracks, list):
        raise HTTPException(status_code=400, detail="Payload must include a 'tracks' list.")

    entries: list[ManifestTrackEntry] = []
    for item in raw_tracks:
        entries.append(
            ManifestTrackEntry(
                slug=str(item.get("slug", "")),
                title=str(item.get("title", "")),
                singer=str(item.get("singer", "")),
                producer=str(item.get("producer", "تیم استودیو ارتعاش")),
                album=str(item.get("album", "تک‌آهنگ استودیویی")),
                release_year=int(item.get("releaseYear", 1405)),
                category=str(item.get("category", "پاپ")),
                emotion=str(item.get("emotion", "احساسی")),
                bpm=int(item.get("bpm", 100)),
                musical_key=str(item.get("musicalKey", "Am")),
                duration_sec=int(item.get("durationSec", 0)),
                instruments=str(
                    item.get("instruments", "لاین‌های مجزای بی‌کلام و وکال استودیویی")
                ),
                price_full=int(item.get("priceFull", 99000)),
                price_instrumental=int(item.get("priceInstrumental", 99000)),
                price_vocal=int(item.get("priceVocal", 99000)),
                price_bundle=int(item.get("priceBundle", 239000)),
                full_audio_url=str(item.get("fullAudioUrl", "")),
                instrumental_audio_url=str(item.get("instrumentalAudioUrl", "")),
                vocal_audio_url=str(item.get("vocalAudioUrl", "")),
                demo_full_url=str(item.get("demoFullUrl", "")),
                demo_instrumental_url=str(item.get("demoInstrumentalUrl", "")),
                demo_vocal_url=str(item.get("demoVocalUrl", "")),
                cover_image_url=item.get("coverImageUrl") or None,
                is_free_track=bool(item.get("isFreeTrack", False)),
                featured=bool(item.get("featured", False)),
                lyrics_excerpt=str(item.get("lyricsExcerpt", "")),
                synced_lyrics_lrc=str(item.get("syncedLyricsLrc", "")),
                description=str(
                    item.get(
                        "description",
                        "استخراج و مسترینگ لاین‌های مجزا با کیفیت ۲۴ بیت در ارتعاش استودیو.",
                    )
                ),
            )
        )

    csv_path, json_path = write_erteash_manifests(entries, job.output_dir)

    # Also sync updated titles/singers/bpm/key back into in-memory report
    by_slug = {e.slug: e for e in entries}
    with _JOBS_LOCK:
        if job.report and isinstance(job.report.get("tracks"), list):
            for t in job.report["tracks"]:
                e = by_slug.get(t.get("slug", ""))
                if e:
                    t["title"] = e.title
                    t["singer"] = e.singer
                    t["bpm"] = e.bpm
                    t["musical_key"] = e.musical_key
            job.report["manifest_csv"] = str(csv_path)
            job.report["manifest_json"] = str(json_path)

    return {
        "status": "saved",
        "count": len(entries),
        "manifest_csv": str(csv_path),
        "manifest_json": str(json_path),
    }


@app.post("/api/jobs/{job_id}/tracks/{slug}/cover")
async def upload_track_cover(
    job_id: str, slug: str, file: UploadFile = File(...)
) -> dict[str, Any]:
    """Upload or replace cover artwork for a specific track in a job."""
    job = _get_job_or_404(job_id)
    safe_slug = Path(slug).name
    cover_bytes = await file.read()
    dest = job.output_dir / f"{safe_slug}-cover.jpg"
    saved = save_cover_image(cover_bytes, dest)
    if saved is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    # Update report & manifest if present
    with _JOBS_LOCK:
        if job.report and isinstance(job.report.get("tracks"), list):
            for t in job.report["tracks"]:
                if t.get("slug") == safe_slug:
                    t["cover_path"] = str(saved)

    json_path = job.output_dir / "bulk-manifest.json"
    if json_path.exists():
        try:
            tracks = json.loads(json_path.read_text(encoding="utf-8"))
            updated = False
            for item in tracks:
                if item.get("slug") == safe_slug:
                    item["coverImageUrl"] = f"/audio/{saved.name}"
                    updated = True
            if updated:
                await update_job_manifest(job_id, {"tracks": tracks})
        except Exception:
            pass

    return {
        "status": "ok",
        "cover_url": f"/api/jobs/{job_id}/files/{saved.name}?t={int(time.time())}",
    }


# ---------------------------------------------------------------------------
# Interactive Waveform Peaks & Instant 30s Demo Re-cutter
# ---------------------------------------------------------------------------


def _find_track_in_report(job: JobState, slug: str) -> dict[str, Any]:
    if not job.report or not isinstance(job.report.get("tracks"), list):
        raise HTTPException(status_code=404, detail="Job report not available")
    for t in job.report["tracks"]:
        if t.get("slug") == slug:
            return t
    raise HTTPException(status_code=404, detail=f"Track '{slug}' not found")


@app.get("/api/jobs/{job_id}/tracks/{slug}/peaks")
async def get_track_peaks(job_id: str, slug: str, bins: int = 220) -> dict[str, Any]:
    """Return normalized waveform peaks and duration for the interactive chorus picker."""
    job = _get_job_or_404(job_id)
    track = _find_track_in_report(job, slug)
    full_path = Path(track["full_path"]) if track.get("full_path") else None
    if not full_path or not full_path.exists():
        raise HTTPException(status_code=404, detail="Master audio file not found")

    audio, sr = load_audio_float32(full_path, target_sr=22050)
    duration_sec = round(audio.shape[0] / float(sr), 2)
    peaks = compute_waveform_peaks(audio, num_bins=max(40, min(600, bins)))
    return {
        "slug": slug,
        "duration_sec": duration_sec,
        "demo_start_sec": track.get("demo_start_sec") or 0.0,
        "peaks": peaks,
    }


@app.post("/api/jobs/{job_id}/tracks/{slug}/recut-demo")
async def recut_track_demo(
    job_id: str, slug: str, payload: dict[str, Any] = Body(...)
) -> dict[str, Any]:
    """Instantly re-slice -demo-full, -demo-inst, and -demo-vocal from a custom start_sec."""
    job = _get_job_or_404(job_id)
    track = _find_track_in_report(job, slug)

    start_sec = max(0.0, float(payload.get("start_sec", 0.0)))
    duration_sec = max(5.0, min(90.0, float(payload.get("duration_sec", 30.0))))
    normalize_lufs = payload.get("normalize_lufs", -14.0)
    target_lufs = float(normalize_lufs) if normalize_lufs is not None else None

    fmt = OutputFormat(job.output_format.lower())
    ext = fmt.value
    stems_map = [
        ("full_path", f"{slug}-demo-full.{ext}", "demo_full_path"),
        ("inst_path", f"{slug}-demo-inst.{ext}", "demo_inst_path"),
        ("vocal_path", f"{slug}-demo-vocal.{ext}", "demo_vocal_path"),
    ]

    written: dict[str, str] = {}
    for src_key, demo_name, demo_key in stems_map:
        src_str = track.get(src_key)
        if not src_str or not Path(src_str).exists():
            continue
        audio, sr = load_audio_float32(Path(src_str), target_sr=44100)
        dest = job.output_dir / demo_name
        export_demo_clip(
            audio=audio,
            sample_rate=sr,
            dest_path=dest,
            fmt=fmt,
            start_sec=start_sec,
            duration_sec=duration_sec,
            target_lufs=target_lufs,
        )
        written[demo_key] = str(dest)

    with _JOBS_LOCK:
        track["demo_start_sec"] = round(start_sec, 2)
        track.update(written)

    report_path = job.output_dir / "batch-report.json"
    if job.report and report_path.parent.exists():
        report_path.write_text(
            json.dumps(job.report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return {
        "status": "ok",
        "slug": slug,
        "demo_start_sec": round(start_sec, 2),
        "duration_sec": duration_sec,
        "demo_urls": {
            "full": f"/api/jobs/{job_id}/files/{slug}-demo-full.{ext}?t={int(time.time())}",
            "inst": f"/api/jobs/{job_id}/files/{slug}-demo-inst.{ext}?t={int(time.time())}",
            "vocal": f"/api/jobs/{job_id}/files/{slug}-demo-vocal.{ext}?t={int(time.time())}",
        },
    }


# ---------------------------------------------------------------------------
# Watch Folder API
# ---------------------------------------------------------------------------


@app.get("/api/watch")
async def get_watch_status() -> dict[str, Any]:
    with _WATCHER_LOCK:
        if _WATCHER is None:
            return {"running": False, "current_message": "Not started", "logs": []}
        return _WATCHER.status_snapshot()


@app.post("/api/watch/start")
async def start_watch(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    global _WATCHER
    inbox_str = str(payload.get("inbox_dir", "")).strip()
    outbox_str = str(payload.get("outbox_dir", "")).strip() or str(default_export_dir())
    if not inbox_str:
        raise HTTPException(status_code=400, detail="Please choose an Inbox folder to watch.")

    inbox = Path(inbox_str).expanduser().resolve()
    outbox = Path(outbox_str).expanduser().resolve()
    if inbox == outbox:
        raise HTTPException(status_code=400, detail="Inbox and Outbox folders must be different.")

    q_enum = QualityPreset(str(payload.get("quality", "high")).lower())
    m_enum = SeparationMode(str(payload.get("mode", "vocal_inst")).lower())
    f_enum = OutputFormat(str(payload.get("output_format", "wav")).lower())
    d_enum = DeviceChoice(str(payload.get("device", "auto")).lower())

    fp16_raw = str(payload.get("use_fp16", "auto")).strip().lower()
    parsed_fp16: Optional[bool] = (
        True if fp16_raw in ("true", "1", "yes", "on") else False if fp16_raw in ("false", "0", "no", "off") else None
    )

    opts = ExtractOptions(
        output_dir=outbox,
        quality=q_enum,
        mode=m_enum,
        dereverb_vocals=bool(payload.get("dereverb_vocals", False)),
        output_format=f_enum,
        generate_demos=bool(payload.get("generate_demos", True)),
        normalize_demo_lufs=-14.0 if bool(payload.get("normalize_demos", True)) else None,
        recursive=bool(payload.get("recursive", False)),
        device=d_enum,
        gpu_id=max(0, int(payload.get("gpu_id", 0))),
        use_fp16=parsed_fp16,
        batch_size=max(1, min(16, int(payload.get("batch_size", 1)))),
        segment_size=max(32, min(1024, int(payload.get("segment_size", 256)))),
        offline_mode=bool(payload.get("offline_mode", False)) or env_offline_mode(),
        proxy_url=str(payload.get("proxy_url", "")).strip() or None,
        model_dir=default_model_cache_dir(),
    )

    with _WATCHER_LOCK:
        if _WATCHER is not None and _WATCHER.is_running:
            _WATCHER.stop()
        _WATCHER = WatchFolderService(
            inbox_dir=inbox,
            options=opts,
            poll_interval_sec=float(payload.get("poll_interval_sec", 3.0)),
        )
        _WATCHER.start()
        return _WATCHER.status_snapshot()


@app.post("/api/watch/stop")
async def stop_watch() -> dict[str, Any]:
    global _WATCHER
    with _WATCHER_LOCK:
        if _WATCHER is not None:
            _WATCHER.stop()
            return _WATCHER.status_snapshot()
    return {"running": False, "current_message": "Stopped", "logs": []}


# ---------------------------------------------------------------------------
# OS Helpers (Folder Picker, Open Folder in Finder/Explorer, Shutdown)
# ---------------------------------------------------------------------------


@app.post("/api/pick-folder")
async def pick_folder() -> dict[str, Optional[str]]:
    """Open a native OS folder picker dialog for non-technical desktop users."""
    system = platform.system()
    try:
        if system == "Darwin":
            res = subprocess.run(
                [
                    "osascript",
                    "-e",
                    'POSIX path of (choose folder with prompt "Select a folder for Erteash Stem Extractor")',
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if res.returncode == 0 and res.stdout.strip():
                return {"path": res.stdout.strip().rstrip("/")}
            return {"path": None}

        if system == "Windows":
            ps_script = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
                "$d.Description = 'Select a folder for Erteash Stem Extractor'; "
                "if ($d.ShowDialog() -eq 'OK') { Write-Output $d.SelectedPath }"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if res.returncode == 0 and res.stdout.strip():
                return {"path": res.stdout.strip()}
            return {"path": None}
    except Exception:
        return {"path": None}
    return {"path": None}


@app.post("/api/open-folder")
async def open_folder(payload: dict[str, Any] = Body(...)) -> dict[str, str]:
    """Open a local output folder in Finder (macOS), Explorer (Windows), or xdg-open (Linux)."""
    raw = str(payload.get("path", "")).strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Missing 'path'")
    target = Path(raw).expanduser().resolve()
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Folder does not exist: {target}")

    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.Popen(["open", str(target)])
        elif system == "Windows":
            subprocess.Popen(["explorer", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not open folder: {exc}")
    return {"status": "opened", "path": str(target)}


_ALLOWED_MODEL_PACK_EXTENSIONS: frozenset[str] = frozenset(
    {".ckpt", ".onnx", ".th", ".pth", ".safetensors", ".yaml", ".yml", ".json"}
)


def _extract_model_pack_zip(zip_path: Path, dest_dir: Path) -> list[str]:
    """Safely extract allowed AI model files from a downloaded model pack ZIP into `dest_dir`."""
    if not zip_path.exists() or not zip_path.is_file():
        raise HTTPException(status_code=404, detail=f"Model pack file not found: {zip_path}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                raw_name = info.filename.replace("\\", "/")
                parts = [p for p in raw_name.split("/") if p]
                if not parts or raw_name.startswith("/") or ".." in parts:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsafe path detected inside ZIP archive: {info.filename}",
                    )
                if any(p == "__MACOSX" or p.startswith("._") for p in parts):
                    continue
                filename = parts[-1]
                if filename.startswith("."):
                    continue
                if Path(filename).suffix.lower() not in _ALLOWED_MODEL_PACK_EXTENSIONS:
                    continue

                target = dest_dir / filename
                tmp_target = dest_dir / f".{filename}.importing"
                try:
                    with zf.open(info, "r") as src, tmp_target.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                    tmp_target.replace(target)
                    extracted.append(filename)
                except Exception:
                    tmp_target.unlink(missing_ok=True)
                    raise
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail=f"Invalid ZIP archive: {exc}") from exc

    if not extracted:
        raise HTTPException(
            status_code=400,
            detail="No valid AI model files (.ckpt, .onnx, .yaml, .th, .json) were found in this ZIP.",
        )

    return sorted(set(extracted))


@app.post("/api/pick-file")
async def pick_file() -> dict[str, Optional[str]]:
    """Open a native OS file picker for selecting a model pack .zip without browser upload overhead."""
    system = platform.system()
    try:
        if system == "Darwin":
            res = subprocess.run(
                [
                    "osascript",
                    "-e",
                    'POSIX path of (choose file of type {"zip"} with prompt "Select an Erteash Model Pack (.zip)")',
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if res.returncode == 0 and res.stdout.strip():
                return {"path": res.stdout.strip()}
            return {"path": None}

        if system == "Windows":
            ps_script = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$d = New-Object System.Windows.Forms.OpenFileDialog; "
                "$d.Title = 'Select an Erteash Model Pack (.zip)'; "
                "$d.Filter = 'Model Pack ZIP (*.zip)|*.zip|All files (*.*)|*.*'; "
                "if ($d.ShowDialog() -eq 'OK') { Write-Output $d.FileName }"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if res.returncode == 0 and res.stdout.strip():
                return {"path": res.stdout.strip()}
            return {"path": None}
    except Exception:
        return {"path": None}
    return {"path": None}


@app.post("/api/models/import-path")
async def import_model_pack_path(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Import an offline AI model pack directly from a local .zip path."""
    raw = str(payload.get("path", "")).strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Missing 'path'")
    zip_path = Path(raw).expanduser().resolve()
    cache_dir = default_model_cache_dir()
    imported = await asyncio.to_thread(_extract_model_pack_zip, zip_path, cache_dir)
    return {
        "status": "ok",
        "imported_files": imported,
        "count": len(imported),
        "model_cache_dir": str(cache_dir),
    }


@app.post("/api/models/import")
async def import_model_pack_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    """Import an offline AI model pack from an uploaded .zip file (streamed in chunks)."""
    if not file.filename or not file.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Please select a valid .zip model pack file.")

    cache_dir = default_model_cache_dir()
    tmp_fd, tmp_name = tempfile.mkstemp(prefix="erteash_model_pack_", suffix=".zip")
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        with tmp_path.open("wb") as out:
            while True:
                chunk = await file.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        imported = await asyncio.to_thread(_extract_model_pack_zip, tmp_path, cache_dir)
        return {
            "status": "ok",
            "imported_files": imported,
            "count": len(imported),
            "model_cache_dir": str(cache_dir),
        }
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/open-models-folder")
async def open_models_folder() -> dict[str, str]:
    """Open the local AI models cache folder in Finder / Explorer."""
    target = default_model_cache_dir()
    target.mkdir(parents=True, exist_ok=True)
    return await open_folder({"path": str(target)})


@app.post("/api/shutdown")
async def shutdown_server() -> dict[str, str]:
    """Allow desktop users to cleanly quit the local app from the browser."""
    with _WATCHER_LOCK:
        if _WATCHER is not None and _WATCHER.is_running:
            _WATCHER.stop()

    def _stop() -> None:
        os.kill(os.getpid(), signal.SIGINT)

    threading.Timer(0.4, _stop).start()
    return {"status": "shutting_down"}
