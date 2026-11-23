"""Slug generation compatible with Erteash Studio V2 (slugifyPersianOrLatin)."""

from __future__ import annotations

import re
import time
import unicodedata


_NON_WORD_UNICODE_RE = re.compile(r"[^\w-]+", re.UNICODE)
_NON_ASCII_ALNUM_RE = re.compile(r"[^a-z0-9-]+")
_MULTI_HYPHEN_RE = re.compile(r"-+")
_WHITESPACE_RE = re.compile(r"\s+")


def slugify_track_name(name: str, *, ascii_only: bool = False) -> str:
    """
    Create a clean URL/filename slug matching Erteash Studio V2's `slugifyPersianOrLatin`.

    Preserves Persian/Unicode letters and digits by default, or transliterates/strips
    to ASCII-only if `ascii_only=True`.
    """
    cleaned = unicodedata.normalize("NFKC", name).strip().lower()
    cleaned = cleaned.replace("_", "-")
    cleaned = _WHITESPACE_RE.sub("-", cleaned)

    if ascii_only:
        cleaned = (
            unicodedata.normalize("NFKD", cleaned)
            .encode("ascii", "ignore")
            .decode("ascii")
        )
        cleaned = _NON_ASCII_ALNUM_RE.sub("", cleaned)
    else:
        # Remove punctuation/symbols while keeping Unicode letters, digits, and hyphens
        # (Python \w includes underscore, which we already turned into hyphen)
        cleaned = _NON_WORD_UNICODE_RE.sub("", cleaned)
        cleaned = cleaned.replace("_", "-")

    cleaned = _MULTI_HYPHEN_RE.sub("-", cleaned).strip("-")
    if not cleaned:
        return f"track-{int(time.time() * 1000)}"
    return cleaned
