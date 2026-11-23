"""Tests for Erteash Studio V2 bulk-manifest CSV & JSON generation."""

import csv
import io
import json
from pathlib import Path

from erteash_stems.manifest import (
    BULK_CSV_HEADERS,
    ManifestTrackEntry,
    write_erteash_manifests,
)


def _sample_entry() -> ManifestTrackEntry:
    return ManifestTrackEntry(
        slug="ماه-و-مهتاب",
        title="ماه و مهتاب",
        singer="امیرحسین راد",
        producer="تیم استودیو ارتعاش",
        album="شب‌های تهران",
        release_year=1405,
        category="پاپ",
        emotion="احساسی",
        bpm=94,
        musical_key="Am",
        duration_sec=192,
        instruments="پیانو، گیتار",
        price_full=99000,
        price_instrumental=99000,
        price_vocal=99000,
        price_bundle=239000,
        full_audio_url="/audio/ماه-و-مهتاب-full.wav",
        instrumental_audio_url="/audio/ماه-و-مهتاب-inst.wav",
        vocal_audio_url="/audio/ماه-و-مهتاب-vocal.wav",
        demo_full_url="/audio/ماه-و-مهتاب-demo-full.wav",
        demo_instrumental_url="/audio/ماه-و-مهتاب-demo-inst.wav",
        demo_vocal_url="/audio/ماه-و-مهتاب-demo-vocal.wav",
        cover_image_url="/audio/ماه-و-مهتاب-cover.jpg",
    )


def test_write_csv_with_bom_and_exact_headers(tmp_path: Path) -> None:
    csv_path, json_path = write_erteash_manifests([_sample_entry()], tmp_path)

    raw_csv = csv_path.read_text(encoding="utf-8")
    assert raw_csv.startswith("\ufeff")

    rows = list(csv.reader(io.StringIO(raw_csv.lstrip("\ufeff"))))
    assert tuple(rows[0]) == BULK_CSV_HEADERS
    assert len(rows) == 2
    assert rows[1][0] == "ماه و مهتاب"
    assert rows[1][17] == "/audio/ماه-و-مهتاب-full.wav"
    assert rows[1][18] == "/audio/ماه-و-مهتاب-inst.wav"
    assert rows[1][19] == "/audio/ماه-و-مهتاب-vocal.wav"

    parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(parsed_json) == 1
    assert parsed_json[0]["slug"] == "ماه-و-مهتاب"
    assert parsed_json[0]["demoVocalUrl"] == "/audio/ماه-و-مهتاب-demo-vocal.wav"
    assert parsed_json[0]["priceBundle"] == 239000
