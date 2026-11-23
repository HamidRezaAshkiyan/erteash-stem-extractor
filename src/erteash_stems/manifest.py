"""Erteash Studio V2 bulk-manifest CSV (UTF-8 BOM) & JSON generator."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


# Exact 24-column header order from erteash-studio-v2/src/lib/bulk-import.ts
BULK_CSV_HEADERS: tuple[str, ...] = (
    "title",
    "singer",
    "producer",
    "album",
    "releaseYear",
    "category",
    "emotion",
    "bpm",
    "musicalKey",
    "durationSec",
    "instruments",
    "priceFull",
    "priceInstrumental",
    "priceVocal",
    "priceBundle",
    "isFreeTrack",
    "featured",
    "fullAudioUrl",
    "instrumentalAudioUrl",
    "vocalAudioUrl",
    "coverImageUrl",
    "lyricsExcerpt",
    "syncedLyricsLrc",
    "description",
)


@dataclass
class ManifestTrackEntry:
    """Single track row compatible with Erteash Studio V2 BulkTrackDraft."""

    slug: str
    title: str
    singer: str
    producer: str
    album: str
    release_year: int
    category: str
    emotion: str
    bpm: int
    musical_key: str
    duration_sec: int
    instruments: str
    price_full: int
    price_instrumental: int
    price_vocal: int
    price_bundle: int
    full_audio_url: str
    instrumental_audio_url: str
    vocal_audio_url: str
    demo_full_url: str
    demo_instrumental_url: str
    demo_vocal_url: str
    cover_image_url: Optional[str] = None
    is_free_track: bool = False
    featured: bool = False
    lyrics_excerpt: str = ""
    synced_lyrics_lrc: str = ""
    description: str = "استخراج و مسترینگ لاین‌های مجزا با کیفیت ۲۴ بیت در ارتعاش استودیو."

    def to_json_dict(self) -> dict[str, object]:
        return {
            "slug": self.slug,
            "title": self.title,
            "singer": self.singer,
            "producer": self.producer,
            "album": self.album,
            "releaseYear": self.release_year,
            "category": self.category,
            "emotion": self.emotion,
            "bpm": self.bpm,
            "musicalKey": self.musical_key,
            "durationSec": self.duration_sec,
            "instruments": self.instruments,
            "priceFull": self.price_full,
            "priceInstrumental": self.price_instrumental,
            "priceVocal": self.price_vocal,
            "priceBundle": self.price_bundle,
            "isFreeTrack": self.is_free_track,
            "featured": self.featured,
            "fullAudioUrl": self.full_audio_url,
            "instrumentalAudioUrl": self.instrumental_audio_url,
            "vocalAudioUrl": self.vocal_audio_url,
            "demoFullUrl": self.demo_full_url,
            "demoInstrumentalUrl": self.demo_instrumental_url,
            "demoVocalUrl": self.demo_vocal_url,
            "coverImageUrl": self.cover_image_url,
            "lyricsExcerpt": self.lyrics_excerpt,
            "syncedLyricsLrc": self.synced_lyrics_lrc,
            "description": self.description,
        }

    def to_csv_row(self) -> list[str]:
        return [
            self.title,
            self.singer,
            self.producer,
            self.album,
            str(self.release_year),
            self.category,
            self.emotion,
            str(self.bpm),
            self.musical_key,
            str(self.duration_sec),
            self.instruments,
            str(self.price_full),
            str(self.price_instrumental),
            str(self.price_vocal),
            str(self.price_bundle),
            "true" if self.is_free_track else "false",
            "true" if self.featured else "false",
            self.full_audio_url,
            self.instrumental_audio_url,
            self.vocal_audio_url,
            self.cover_image_url or "",
            self.lyrics_excerpt,
            self.synced_lyrics_lrc,
            self.description,
        ]


def build_bulk_csv(entries: list[ManifestTrackEntry]) -> str:
    """Render UTF-8 BOM CSV string matching Erteash Studio V2 bulk import format."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(BULK_CSV_HEADERS)
    for entry in entries:
        writer.writerow(entry.to_csv_row())
    # Prepend UTF-8 BOM so Microsoft Excel renders Persian characters properly
    return "\ufeff" + buf.getvalue()


def build_bulk_json(entries: list[ManifestTrackEntry]) -> str:
    """Render pretty UTF-8 JSON matching Erteash Studio V2 BulkTrackDraft[]."""
    payload = [e.to_json_dict() for e in entries]
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def write_erteash_manifests(
    entries: list[ManifestTrackEntry], output_dir: Path
) -> tuple[Path, Path]:
    """Write both `bulk-manifest.csv` and `bulk-manifest.json` into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "bulk-manifest.csv"
    json_path = output_dir / "bulk-manifest.json"
    csv_path.write_text(build_bulk_csv(entries), encoding="utf-8")
    json_path.write_text(build_bulk_json(entries), encoding="utf-8")
    return csv_path, json_path
