"""Audio metadata extraction (mutagen + ffprobe) and embedded cover art export."""

from __future__ import annotations

import io
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from mutagen import File as MutagenFile
from PIL import Image


@dataclass
class TrackMetadata:
    """Extracted metadata for a single music track."""

    title: str
    singer: str
    album: str = "تک‌آهنگ استودیویی"
    release_year: int = 1405
    duration_sec: int = 0
    bpm: int = 100
    musical_key: str = "Am"
    cover_bytes: Optional[bytes] = None
    bpm_from_tag: bool = False
    key_from_tag: bool = False


_YEAR_RE = re.compile(r"\b(13\d{2}|14\d{2}|19\d{2}|20\d{2})\b")


def probe_duration_sec(audio_path: Path) -> int:
    """Return rounded duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(audio_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(res.stdout)
        dur = float(data.get("format", {}).get("duration", 0))
        return max(0, int(round(dur)))
    except Exception:
        return 0


def _first_tag(tags: object, keys: tuple[str, ...]) -> Optional[str]:
    """Read first non-empty string value from mutagen tag dict."""
    if not tags:
        return None
    for key in keys:
        try:
            val = tags.get(key)  # type: ignore[union-attr]
        except Exception:
            val = None
        if not val:
            continue
        if isinstance(val, (list, tuple)):
            val = val[0]
        text = str(val).strip()
        if text:
            return text
    return None


def _extract_cover_bytes(audio_file: object) -> Optional[bytes]:
    """Extract embedded cover art bytes from ID3, MP4, FLAC, or Ogg/Opus."""
    tags = getattr(audio_file, "tags", None)
    if tags is not None:
        # MP3 / ID3 APIC frames
        for key in list(tags.keys()):
            if str(key).startswith("APIC"):
                frame = tags[key]
                data = getattr(frame, "data", None)
                if data:
                    return bytes(data)
        # MP4 / M4A covr atom
        covr = tags.get("covr")
        if covr and isinstance(covr, list) and covr[0]:
            return bytes(covr[0])

    # FLAC / Ogg pictures list
    pictures = getattr(audio_file, "pictures", None)
    if pictures:
        for pic in pictures:
            data = getattr(pic, "data", None)
            if data:
                return bytes(data)

    return None


def _parse_filename_fallback(audio_path: Path) -> tuple[str, str]:
    """Infer (singer, title) from filenames like 'Artist - Song Title.mp3'."""
    stem = audio_path.stem.strip()
    # Strip trailing -full / _full if re-processing an already named file
    stem = re.sub(r"[-_.\s]+(full|master)$", "", stem, flags=re.IGNORECASE).strip()
    if " - " in stem:
        parts = stem.split(" - ", 1)
        singer = parts[0].strip()
        title = parts[1].strip()
        if singer and title:
            return singer, title
    return "هنرمند ارتعاش استودیو", stem or audio_path.stem


def extract_metadata(audio_path: Path) -> TrackMetadata:
    """Read audio tags, duration, and embedded cover art with graceful fallbacks."""
    fallback_singer, fallback_title = _parse_filename_fallback(audio_path)
    duration_sec = probe_duration_sec(audio_path)

    title = fallback_title
    singer = fallback_singer
    album = "تک‌آهنگ استودیویی"
    release_year = 1405
    bpm = 100
    musical_key = "Am"
    cover_bytes: Optional[bytes] = None
    bpm_from_tag = False
    key_from_tag = False

    try:
        easy = MutagenFile(str(audio_path), easy=True)
        if easy is not None:
            if not duration_sec and getattr(easy, "info", None):
                duration_sec = int(round(getattr(easy.info, "length", 0) or 0))
            tags = getattr(easy, "tags", None)
            t = _first_tag(tags, ("title",))
            if t:
                title = t
            a = _first_tag(tags, ("artist", "albumartist", "performer"))
            if a:
                singer = a
            alb = _first_tag(tags, ("album",))
            if alb:
                album = alb
            date_str = _first_tag(tags, ("date", "originaldate", "year"))
            if date_str:
                m = _YEAR_RE.search(date_str)
                if m:
                    release_year = int(m.group(1))
            bpm_str = _first_tag(tags, ("bpm",))
            if bpm_str:
                try:
                    parsed_bpm = int(round(float(bpm_str)))
                    if 40 <= parsed_bpm <= 240:
                        bpm = parsed_bpm
                        bpm_from_tag = True
                except ValueError:
                    pass

        raw = MutagenFile(str(audio_path), easy=False)
        if raw is not None:
            cover_bytes = _extract_cover_bytes(raw)
            raw_tags = getattr(raw, "tags", None)
            if raw_tags is not None:
                tkey = _first_tag(raw_tags, ("TKEY", "initialkey", "KEY"))
                if tkey and len(tkey) <= 6:
                    musical_key = tkey
                    key_from_tag = True
    except Exception:
        # Keep safe fallbacks on unreadable tags
        pass

    return TrackMetadata(
        title=title,
        singer=singer,
        album=album,
        release_year=release_year,
        duration_sec=duration_sec,
        bpm=bpm,
        musical_key=musical_key,
        cover_bytes=cover_bytes,
        bpm_from_tag=bpm_from_tag,
        key_from_tag=key_from_tag,
    )


def save_cover_image(
    cover_bytes: bytes, dest_path: Path, max_size: int = 1200
) -> Optional[Path]:
    """Normalize embedded artwork to an RGB JPEG at `dest_path`."""
    try:
        with Image.open(io.BytesIO(cover_bytes)) as img:
            img = img.convert("RGB")
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(dest_path, format="JPEG", quality=92, optimize=True)
        return dest_path
    except Exception:
        return None
