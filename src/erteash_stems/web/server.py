"""FastAPI local Web UI server with drag-and-drop batch queue, SSE progress, and stem streaming."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shutil
import signal
import subprocess
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from erteash_stems import __version__
from erteash_stems.config import (
    PRESET_SPECS,
    DeviceChoice,
    ExtractOptions,
    OutputFormat,
    QualityPreset,
    default_model_cache_dir,
    detect_best_device,
)
from erteash_stems.pipeline import BatchReport, run_batch_extraction

STATIC_DIR = Path(__file__).resolve().parent / "static"
JOBS_ROOT = Path.cwd() / "jobs"

app = FastAPI(title="Erteash Stem Extractor Studio UI", version=__version__)


@dataclass
class JobState:
    job_id: str
    status: str  # "queued" | "running" | "done" | "error"
    output_dir: Path
    quality: str
    output_format: str
    progress_index: int = 0
    progress_total: int = 0
    current_track: str = ""
    current_message: str = "Queued..."
    logs: list[str] = field(default_factory=list)
    report: Optional[dict[str, Any]] = None
    error: Optional[str] = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "output_dir": str(self.output_dir),
            "quality": self.quality,
            "output_format": self.output_format,
            "progress_index": self.progress_index,
            "progress_total": self.progress_total,
            "current_track": self.current_track,
            "current_message": self.current_message,
            "logs": self.logs[-50:],
            "report": self.report,
            "error": self.error,
        }


_JOBS: dict[str, JobState] = {}
_JOBS_LOCK = threading.Lock()


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/info")
async def api_info() -> dict[str, Any]:
    return {
        "version": __version__,
        "device": detect_best_device(DeviceChoice.AUTO),
        "presets": [
            {
                "id": spec.preset.value,
                "label": spec.label,
                "description": spec.description,
                "approx_download_mb": spec.approx_download_mb,
            }
            for spec in PRESET_SPECS.values()
        ],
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
            job.logs.append(f"[{idx}/{total}] {track_name}: {msg}")

    try:
        report: BatchReport = run_batch_extraction(
            input_paths, options, on_progress=on_progress
        )
        with _JOBS_LOCK:
            job.report = asdict(report)
            job.status = "done"
            job.current_message = (
                f"Finished: {report.succeeded} ok, {report.skipped} skipped, {report.failed} failed"
            )
    except Exception as exc:
        with _JOBS_LOCK:
            job.status = "error"
            job.error = str(exc)
            job.current_message = f"Error: {exc}"
            job.logs.append(f"ERROR: {exc}")


@app.post("/api/jobs")
async def create_job(
    files: list[UploadFile] = File(default=[]),
    local_path: str = Form(default=""),
    output_dir: str = Form(default=""),
    quality: str = Form(default="high"),
    output_format: str = Form(default="wav"),
    generate_demos: bool = Form(default=True),
    extract_cover: bool = Form(default=True),
    generate_manifest: bool = Form(default=True),
    recursive: bool = Form(default=False),
    skip_existing: bool = Form(default=True),
    url_prefix: str = Form(default="/audio"),
) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    job_base = JOBS_ROOT / job_id
    uploads_dir = job_base / "uploads"
    resolved_out = (
        Path(output_dir).expanduser().resolve()
        if output_dir.strip()
        else (job_base / "output").resolve()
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
            raise HTTPException(status_code=400, detail=f"Local path not found: {lp}")
        input_paths.append(lp)

    if not input_paths:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least one audio file or specify a local folder/file path.",
        )

    try:
        q_enum = QualityPreset(quality.lower())
        f_enum = OutputFormat(output_format.lower())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    opts = ExtractOptions(
        output_dir=resolved_out,
        quality=q_enum,
        output_format=f_enum,
        generate_demos=generate_demos,
        extract_cover=extract_cover,
        generate_manifest=generate_manifest,
        recursive=recursive,
        skip_existing=skip_existing,
        url_prefix=url_prefix.strip() or "/audio",
        cover_url_prefix=url_prefix.strip() or "/audio",
        model_dir=default_model_cache_dir(),
    )

    job = JobState(
        job_id=job_id,
        status="queued",
        output_dir=resolved_out,
        quality=q_enum.value,
        output_format=f_enum.value,
    )
    with _JOBS_LOCK:
        _JOBS[job_id] = job

    worker = threading.Thread(
        target=_execute_job, args=(job, input_paths, opts), daemon=True
    )
    worker.start()

    return job.snapshot()


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job.snapshot()


@app.get("/api/jobs/{job_id}/events")
async def stream_job_events(job_id: str) -> StreamingResponse:
    with _JOBS_LOCK:
        if job_id not in _JOBS:
            raise HTTPException(status_code=404, detail="Job not found")

    async def event_generator():
        while True:
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
                if not job:
                    break
                snap = job.snapshot()
            yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
            if snap["status"] in ("done", "error"):
                break
            await asyncio.sleep(0.6)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/jobs/{job_id}/files/{filename}")
async def serve_job_file(job_id: str, filename: str) -> FileResponse:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Prevent path traversal
    safe_name = Path(filename).name
    target = (job.output_dir / safe_name).resolve()
    if target.parent != job.output_dir.resolve() or not target.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(target)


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


@app.post("/api/shutdown")
async def shutdown_server() -> dict[str, str]:
    """Allow desktop users to cleanly quit the local app from the browser."""

    def _stop() -> None:
        os.kill(os.getpid(), signal.SIGINT)

    threading.Timer(0.4, _stop).start()
    return {"status": "shutting_down"}

