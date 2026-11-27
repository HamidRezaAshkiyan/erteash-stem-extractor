"""Allow running the CLI via `python -m erteash_stems` (used by relocatable offline bundles)."""

from erteash_stems.cli import app

if __name__ == "__main__":
    app()
