"""Watch Folder ('Drop & Forget') service for automatic background stem extraction."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from erteash_stems.config import ExtractOptions
from erteash_stems.pipeline import discover_audio_files, run_batch_extraction
from erteash_stems.separator import StemSeparatorEngine

STATE_FILENAME = ".erteash-watch-state.json"


@dataclass
class WatchStatus:
    """Live snapshot of a WatchFolderService instance."""

    running: bool
    inbox_dir: str
    outbox_dir: str
    poll_interval_sec: float
    processed_count: int = 0
    failed_count: int = 0
    last_scan_at: Optional[float] = None
    current_message: str = "Idle"
    logs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "inbox_dir": self.inbox_dir,
            "outbox_dir": self.outbox_dir,
            "poll_interval_sec": self.poll_interval_sec,
            "processed_count": self.processed_count,
            "failed_count": self.failed_count,
            "last_scan_at": self.last_scan_at,
            "current_message": self.current_message,
            "logs": self.logs[-50:],
        }


class WatchFolderService:
    """
    Polls `inbox_dir` for newly dropped audio files, waits for file-size stability,
    runs extraction into `options.output_dir`, and records processed fingerprints
    so files are never re-extracted across restarts.
    """

    def __init__(
        self,
        inbox_dir: Path,
        options: ExtractOptions,
        *,
        poll_interval_sec: float = 3.0,
        require_stability_polls: int = 1,
        engine: Optional[StemSeparatorEngine] = None,
        on_event: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.inbox_dir = inbox_dir.expanduser().resolve()
        self.options = options
        self.options.output_dir = options.output_dir.expanduser().resolve()
        self.poll_interval_sec = max(0.2, float(poll_interval_sec))
        self.require_stability_polls = max(0, int(require_stability_polls))
        self._engine = engine
        self._on_event = on_event

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Pending files awaiting size stability: path -> (size, mtime_ns, stable_count)
        self._pending: dict[str, tuple[int, int, int]] = {}
        self._state_path = self.options.output_dir / STATE_FILENAME
        self._processed: dict[str, dict[str, Any]] = self._load_state()

        self._status = WatchStatus(
            running=False,
            inbox_dir=str(self.inbox_dir),
            outbox_dir=str(self.options.output_dir),
            poll_interval_sec=self.poll_interval_sec,
            processed_count=sum(
                1 for v in self._processed.values() if v.get("status") == "ok"
            ),
            failed_count=sum(
                1 for v in self._processed.values() if v.get("status") == "error"
            ),
        )

    def _log(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        with self._lock:
            self._status.current_message = msg
            self._status.logs.append(line)
            if len(self._status.logs) > 200:
                self._status.logs = self._status.logs[-200:]
        if self._on_event:
            try:
                self._on_event(line)
            except Exception:
                pass

    def _load_state(self) -> dict[str, dict[str, Any]]:
        if not self._state_path.exists():
            return {}
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {}

    def _save_state(self) -> None:
        self.options.output_dir.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(
            json.dumps(self._processed, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._status.to_dict()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._status.running

    def scan_once(self) -> list[Path]:
        """
        Scan `inbox_dir` once and process any newly stable audio files.
        Returns the list of files processed during this scan.
        """
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.options.output_dir.mkdir(parents=True, exist_ok=True)

        candidates = discover_audio_files([self.inbox_dir], recursive=self.options.recursive)
        ready: list[Path] = []
        current_keys: set[str] = set()

        for path in candidates:
            key = str(path)
            current_keys.add(key)
            try:
                st = path.stat()
            except OSError:
                continue

            prev = self._processed.get(key)
            if (
                prev
                and prev.get("size") == st.st_size
                and prev.get("mtime_ns") == st.st_mtime_ns
            ):
                continue

            if self.require_stability_polls == 0:
                ready.append(path)
                continue

            pend = self._pending.get(key)
            if pend and pend[0] == st.st_size and pend[1] == st.st_mtime_ns:
                count = pend[2] + 1
                if count >= self.require_stability_polls:
                    self._pending.pop(key, None)
                    ready.append(path)
                else:
                    self._pending[key] = (st.st_size, st.st_mtime_ns, count)
            else:
                self._pending[key] = (st.st_size, st.st_mtime_ns, 0)

        # Clean up vanished pending files
        for stale in list(self._pending.keys()):
            if stale not in current_keys:
                self._pending.pop(stale, None)

        with self._lock:
            self._status.last_scan_at = time.time()

        if not ready:
            return []

        self._log(f"Detected {len(ready)} new track(s). Starting extraction...")

        def on_progress(idx: int, total: int, track_name: str, msg: str) -> None:
            self._log(f"[{idx}/{total}] {track_name}: {msg}")

        report = run_batch_extraction(
            ready,
            self.options,
            engine=self._engine,
            on_progress=on_progress,
            cancel_event=self._stop_event,
        )

        for track in report.tracks:
            p = Path(track.input_path)
            try:
                st = p.stat()
                size, mtime_ns = st.st_size, st.st_mtime_ns
            except OSError:
                size, mtime_ns = 0, 0
            self._processed[str(p)] = {
                "size": size,
                "mtime_ns": mtime_ns,
                "status": track.status,
                "slug": track.slug,
                "processed_at": time.time(),
            }
            with self._lock:
                if track.status in ("ok", "skipped"):
                    self._status.processed_count += 1
                else:
                    self._status.failed_count += 1

        self._save_state()
        self._log(
            f"Watch batch complete: {report.succeeded} ok, {report.skipped} skipped, {report.failed} failed. Waiting for new files..."
        )
        return ready

    def _run_loop(self) -> None:
        self._log(f"Watching {self.inbox_dir} -> {self.options.output_dir}")
        while not self._stop_event.is_set():
            try:
                self.scan_once()
            except Exception as exc:
                self._log(f"Watch scan error: {exc}")
            self._stop_event.wait(self.poll_interval_sec)

        with self._lock:
            self._status.running = False
            self._status.current_message = "Stopped"

    def start(self) -> None:
        """Start watching in a background daemon thread."""
        with self._lock:
            if self._status.running:
                return
            self._stop_event.clear()
            self._status.running = True
            self._status.current_message = "Watching..."
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the watcher loop to stop and wait briefly for clean shutdown."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        with self._lock:
            self._status.running = False
            self._status.current_message = "Stopped"
