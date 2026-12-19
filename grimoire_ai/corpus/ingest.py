"""Corpus ingestion: extract clean text from web URLs and local documents.

Supported sources
-----------------
- **Web URL** — fetches HTML and strips boilerplate (scripts, nav, footer).
  Note: JavaScript-rendered pages are not supported; the raw HTML is parsed.
- **PDF** (.pdf) — extracts prose text and tables page-by-page via
  ``pdfplumber``.  Tables are rendered as Markdown pipe tables so stat
  blocks and ability-score grids survive extraction intact.
- **Word document** (.docx) — extracts paragraph text via ``python-docx``.
- **Markdown** (.md, .markdown) — strips syntax markers, returns plain text.
- **Excel workbook** (.xlsx) — each sheet is rendered as a Markdown pipe
  table.  Requires ``openpyxl``.
- **Plain text** (.txt) — returned as-is.
- **Image** (.png, .jpg, .jpeg, .tiff, .bmp, .gif) — OCR via
  ``pytesseract`` + ``Pillow``.  Requires both libraries **and** a system
  Tesseract install.  Raises ``ImportError`` with a helpful message if
  either is missing.

Typical usage
-------------
Write a single source to a directory::

    from grimoire_ai.corpus.ingest import ingest

    ingest("https://www.dndbeyond.com/sources/basic-rules", output_dir="data/raw/")
    ingest("docs/phb_excerpt.pdf",   output_dir="data/raw/")
    ingest("notes/",                 output_dir="data/raw/", recursive=True)

Or get the text directly (no file written)::

    text = ingest("docs/phb_excerpt.pdf")

Per-format readers live in ``readers.py`` and cleaning in ``cleaning.py``;
the public names (``CleaningLevel``, ``from_*``) are re-exported here.

CLI::

    python -m grimoire_ai.corpus.ingest --source URL_OR_PATH --output data/raw/
    python -m grimoire_ai.corpus.ingest --source docs/ --output data/raw/ --recursive
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

from grimoire_ai.corpus.cleaning import CleaningLevel
from grimoire_ai.corpus.readers import (
    from_docx,
    from_image,
    from_markdown,
    from_pdf,
    from_txt,
    from_url,
    from_xlsx,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".gif"}
_DOC_EXTS   = {".pdf", ".docx", ".xlsx", ".md", ".markdown", ".txt"} | _IMAGE_EXTS


def _url_to_filename(url: str) -> str:
    """Derive a safe filename stem from a URL."""
    parsed = urlparse(url)
    # Use the path component; fall back to the hostname.
    slug = parsed.path.strip("/").replace("/", "_") or parsed.hostname or "page"
    # Remove characters that are unsafe in filenames.
    slug = re.sub(r"[^\w\-.]", "_", slug)
    return slug[:128] or "page"


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

def from_file(
    path: str,
    cleaning: CleaningLevel = CleaningLevel.STANDARD,
) -> str:
    """Extract text from a local file, auto-detecting format by extension.

    Args:
        path: Path to a file with a supported extension
            (``.txt``, ``.pdf``, ``.docx``, ``.xlsx``, ``.md``,
            ``.markdown``, ``.png``, ``.jpg``, ``.jpeg``, ``.tiff``,
            ``.bmp``, ``.gif``).
        cleaning: Cleaning level applied to the extracted text.  Images
            always use ``THOROUGH`` regardless of this setting.

    Returns:
        Extracted plain-text string.

    Raises:
        ValueError: If the file extension is not recognised.
        FileNotFoundError: If ``path`` does not exist.
    """
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return from_pdf(path, cleaning=cleaning)
    if ext == ".docx":
        return from_docx(path, cleaning=cleaning)
    if ext == ".xlsx":
        return from_xlsx(path, cleaning=cleaning)
    if ext in {".md", ".markdown"}:
        return from_markdown(path, cleaning=cleaning)
    if ext == ".txt":
        return from_txt(path, cleaning=cleaning)
    if ext in _IMAGE_EXTS:
        return from_image(path)  # always THOROUGH
    raise ValueError(
        f"Unsupported file extension {ext!r}. "
        f"Supported: {', '.join(sorted(_DOC_EXTS))}"
    )


def from_directory(
    path: str,
    recursive: bool = False,
    cleaning: CleaningLevel = CleaningLevel.STANDARD,
    on_progress: Optional[Callable[[str], None]] = None,
) -> dict[str, str]:
    """Extract text from all supported files in a directory.

    Args:
        path: Path to the directory.
        recursive: If ``True``, descend into subdirectories.
        cleaning: Cleaning level applied to each extracted file.
        on_progress: Optional callback called with a status string after
            each file is processed.  Falls back to ``print`` when ``None``.

    Returns:
        A ``{file_path: text}`` dict for every file that was successfully
        extracted.  Files with unsupported extensions are silently skipped.
        Files that raise extraction errors are skipped with a warning.

    Raises:
        FileNotFoundError: If ``path`` does not exist or is not a directory.
    """
    d = Path(path)
    if not d.exists() or not d.is_dir():
        raise FileNotFoundError(f"Directory not found: {path}")

    _emit = on_progress if on_progress is not None else print

    glob = "**/*" if recursive else "*"
    results: dict[str, str] = {}
    for entry in sorted(d.glob(glob)):
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in _DOC_EXTS:
            continue
        try:
            results[str(entry)] = from_file(str(entry), cleaning=cleaning)
            _emit(f"  ✓ {entry}")
        except Exception as exc:  # noqa: BLE001
            _emit(f"  ✗ skipping {entry}: {exc}")

    return results


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def ingest(
    source: str,
    output_dir: Optional[str] = None,
    recursive: bool = False,
    timeout: int = 15,
    cleaning: CleaningLevel = CleaningLevel.STANDARD,
    on_progress: Optional[Callable[[str], None]] = None,
) -> Optional[str]:
    """Ingest a source and optionally write the result to ``output_dir``.

    ``source`` may be:
    - An HTTP/HTTPS URL
    - A path to a supported file
    - A path to a directory (all supported files are processed)

    When ``output_dir`` is given each result is written as a ``.txt`` file
    whose name is derived from the source.  When ``output_dir`` is ``None``
    the text is returned directly (only valid for single-file and URL sources;
    directory ingestion always requires ``output_dir``).

    Args:
        source: URL, file path, or directory path.
        output_dir: Directory to write ``.txt`` output files.  Created if it
            does not exist.
        recursive: When ``source`` is a directory, descend into
            subdirectories.
        timeout: HTTP request timeout in seconds (URL sources only).

    Returns:
        The extracted text when ``output_dir`` is ``None`` and ``source`` is
        a single file or URL.  ``None`` when writing to disk.

    Raises:
        ValueError: If ``source`` is a directory and ``output_dir`` is
            ``None``.
    """
    source_path = Path(source)
    is_url = source.startswith("http://") or source.startswith("https://")
    is_dir = source_path.is_dir()

    if is_dir and output_dir is None:
        raise ValueError("output_dir is required when source is a directory.")

    _emit = on_progress if on_progress is not None else print

    out = Path(output_dir) if output_dir else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)

    if is_url:
        text = from_url(source, timeout=timeout, cleaning=cleaning)
        if out is not None:
            dest = out / (_url_to_filename(source) + ".txt")
            dest.write_text(text, encoding="utf-8")
            _emit(f"  → {dest}")
            return None
        return text

    if is_dir:
        results = from_directory(
            source,
            recursive=recursive,
            cleaning=cleaning,
            on_progress=on_progress,
        )
        for file_path, text in results.items():
            src = Path(file_path)
            stem = src.stem
            dest = out / (stem + ".txt")
            # When two source files share the same stem (e.g. rules.pdf and
            # rules.docx), append the original extension to avoid silent overwrite.
            if dest.exists():
                stem = stem + "_" + src.suffix.lstrip(".")
                dest = out / (stem + ".txt")
            dest.write_text(text, encoding="utf-8")
        return None

    # Single file.
    text = from_file(source, cleaning=cleaning)
    if out is not None:
        dest = out / (source_path.stem + ".txt")
        dest.write_text(text, encoding="utf-8")
        _emit(f"  → {dest}")
        return None
    return text


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Ingest text from URLs, PDFs, DOCX, Markdown, or images into corpus .txt files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--source", required=True,
                   help="URL, file path, or directory path to ingest.")
    p.add_argument("--output", default=None,
                   help="Output directory for .txt files. Prints to stdout if omitted.")
    p.add_argument("--recursive", action="store_true",
                   help="Recurse into subdirectories (only applies when --source is a directory).")
    p.add_argument("--timeout", type=int, default=15,
                   help="HTTP request timeout in seconds.")
    p.add_argument(
        "--cleaning",
        choices=[l.value for l in CleaningLevel],
        default=CleaningLevel.STANDARD.value,
        help=(
            "Text cleaning level. "
            "minimal=whitespace only; "
            "standard=collapse blank lines + spaces (default); "
            "thorough=standard + drop short lines + dedup paragraphs."
        ),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    args = _parse_args(argv)
    result = ingest(
        source=args.source,
        output_dir=args.output,
        recursive=args.recursive,
        timeout=args.timeout,
        cleaning=CleaningLevel(args.cleaning),
    )
    if result is not None:
        print(result)


if __name__ == "__main__":
    main()
