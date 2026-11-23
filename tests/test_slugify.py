"""Tests for slugify_track_name compatibility with Erteash Studio V2."""

from erteash_stems.slugify import slugify_track_name


def test_persian_slug_preserved() -> None:
    assert slugify_track_name("ماه و مهتاب") == "ماه-و-مهتاب"
    assert slugify_track_name("  نبضِ   خیابان!  ") == "نبض-خیابان"


def test_latin_slug_normalization() -> None:
    assert slugify_track_name("Baroon_Night (Master) 2026") == "baroon-night-master-2026"
    assert slugify_track_name("Track---01") == "track-01"


def test_ascii_only_option() -> None:
    assert slugify_track_name("Café Night 01", ascii_only=True) == "cafe-night-01"
    slug = slugify_track_name("!!!", ascii_only=True)
    assert slug.startswith("track-")
