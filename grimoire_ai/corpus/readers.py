"""Per-format text extractors used by ``grimoire_ai.corpus.ingest``.

One ``from_<format>`` function per supported source (URL, PDF, DOCX, XLSX,
Markdown, image, plain text).  Optional third-party dependencies are imported
inside each function so a missing library only affects that format.  See the
``ingest`` module docstring for the supported-source overview; every function
here is re-exported from ``grimoire_ai.corpus.ingest``.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlparse

from grimoire_ai.corpus.cleaning import CleaningLevel, _clean


# ---------------------------------------------------------------------------
# Per-format extractors
# ---------------------------------------------------------------------------

def _clean_markdown_text(text: str, cleaning: CleaningLevel) -> str:
    """Apply markdown syntax stripping to a raw string (no file I/O)."""
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_]{1,3}([^*_]+)[*_]{1,3}", r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"^```[^\n]*\n(.*?)^```", r"\1", text, flags=re.MULTILINE | re.DOTALL)
    text = re.sub(r"^[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^>\s?", "", text, flags=re.MULTILINE)
    return _clean(text, level=cleaning)


def from_url(
    url: str,
    timeout: int = 15,
    cleaning: CleaningLevel = CleaningLevel.STANDARD,
) -> str:
    """Fetch a web page and return its main text content.

    Strips ``<script>``, ``<style>``, ``<nav>``, ``<footer>``, ``<header>``,
    and ``<aside>`` tags.  Prefers ``<main>`` or ``<article>`` over the full
    ``<body>`` when they are present.

    Args:
        url: Fully-qualified HTTP/HTTPS URL.
        timeout: Request timeout in seconds.

    Returns:
        Cleaned plain-text string.

    Raises:
        ImportError: If ``beautifulsoup4`` is not installed.
        RuntimeError: If the HTTP request fails or returns a non-200 status.
    """
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise ImportError(
            "beautifulsoup4 is required for URL ingestion. "
            "Install it with: pip install beautifulsoup4"
        ) from exc

    import requests  # always available (listed in core deps)

    try:
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": "GrimoireBot/1.0"})
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to fetch {url!r}: {exc}") from exc

    # If the URL path ends in .md/.markdown, or the server says text/plain,
    # treat the body as raw Markdown rather than HTML.
    content_type = resp.headers.get("Content-Type", "")
    url_path = urlparse(url).path.lower()
    is_markdown = url_path.endswith((".md", ".markdown")) or (
        "text/plain" in content_type and not "html" in content_type
    )
    if is_markdown:
        return _clean_markdown_text(resp.text, cleaning)

    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove noise tags in-place.
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    # Prefer <main> or <article> for the main content block.
    body = soup.find("main") or soup.find("article") or soup.find("body") or soup
    return _clean(body.get_text(separator="\n"), level=cleaning)


def _table_to_markdown(table: list[list[str | None]]) -> str:
    """Convert a pdfplumber table (list-of-rows) to a Markdown pipe table.

    Empty cells are replaced with a single space so the pipe structure is
    preserved.  A separator row is inserted after the first (header) row.
    """
    def _cell(v: str | None) -> str:
        return (v or "").replace("\n", " ").strip() or " "

    rows = [[_cell(c) for c in row] for row in table if any(c for c in row)]
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    # Pad short rows
    rows = [r + [" "] * (col_count - len(r)) for r in rows]
    header = "| " + " | ".join(rows[0]) + " |"
    sep    = "| " + " | ".join("---" for _ in rows[0]) + " |"
    body   = "\n".join("| " + " | ".join(r) + " |" for r in rows[1:])
    return "\n".join(filter(None, [header, sep, body]))


def from_pdf(path: str, cleaning: CleaningLevel = CleaningLevel.STANDARD) -> str:
    """Extract text and tables from a PDF file.

    Uses ``pdfplumber`` to detect table regions on each page and render them
    as Markdown pipe tables.  Prose text outside those regions is extracted
    separately and interleaved with the tables in page order.  This preserves
    D&D stat blocks, ability-score grids, and other structured content that
    plain text extraction would garble.

    Args:
        path: Path to the ``.pdf`` file.
        cleaning: Cleaning level applied to the prose sections.

    Returns:
        Cleaned text with tables rendered as Markdown.

    Raises:
        ImportError: If ``pdfplumber`` is not installed.
        FileNotFoundError: If ``path`` does not exist.
    """
    try:
        import pdfplumber
    except ImportError as exc:
        raise ImportError(
            "pdfplumber is required for PDF ingestion. "
            "Install it with: pip install pdfplumber"
        ) from exc

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    page_chunks: list[str] = []

    with pdfplumber.open(str(p)) as pdf:
        for page in pdf.pages:
            tables      = page.find_tables()
            table_bboxes = [t.bbox for t in tables]

            # Crop out table regions and extract surrounding prose.
            prose_page = page
            for bbox in table_bboxes:
                # pdfplumber.Page.filter() removes objects inside the bbox.
                prose_page = prose_page.filter(
                    lambda obj, bb=bbox: not (
                        bb[0] <= obj.get("x0", 0) <= bb[2]
                        and bb[1] <= obj.get("top", 0) <= bb[3]
                    )
                )
            prose_text = prose_page.extract_text() or ""

            # Render tables as Markdown.
            md_tables = [
                _table_to_markdown(t.extract())
                for t in tables
                if t.extract()
            ]

            # Interleave: prose first, then tables (pdfplumber tables are
            # ordered top-to-bottom so this approximates reading order).
            chunks = [prose_text] + md_tables
            page_chunks.append("\n\n".join(c for c in chunks if c.strip()))

    raw = "\n\n".join(page_chunks)
    return _clean(raw, level=cleaning)


def from_docx(path: str, cleaning: CleaningLevel = CleaningLevel.STANDARD) -> str:
    """Extract text from a Word document (.docx).

    Args:
        path: Path to the ``.docx`` file.

    Returns:
        Paragraph text joined by newlines.

    Raises:
        ImportError: If ``python-docx`` is not installed.
        FileNotFoundError: If ``path`` does not exist.
    """
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError(
            "python-docx is required for DOCX ingestion. "
            "Install it with: pip install python-docx"
        ) from exc

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"DOCX not found: {path}")

    doc = Document(str(p))
    paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
    return _clean("\n\n".join(paragraphs), level=cleaning)


def from_xlsx(path: str, cleaning: CleaningLevel = CleaningLevel.STANDARD) -> str:
    """Extract text from an Excel workbook (.xlsx).

    Each worksheet is rendered as a Markdown pipe table using the same
    ``_table_to_markdown`` helper as the PDF extractor.  Sheets are separated
    by a heading line so the model can tell them apart.

    Args:
        path: Path to the ``.xlsx`` file.
        cleaning: Cleaning level applied to the combined output.

    Returns:
        All sheets rendered as Markdown tables, joined by newlines.

    Raises:
        ImportError: If ``openpyxl`` is not installed.
        FileNotFoundError: If ``path`` does not exist.
    """
    try:
        import openpyxl
    except ImportError as exc:
        raise ImportError(
            "openpyxl is required for XLSX ingestion. "
            "Install it with: pip install openpyxl"
        ) from exc

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"XLSX file not found: {path}")

    wb = openpyxl.load_workbook(str(p), read_only=True, data_only=True)
    sections: list[str] = []
    for sheet in wb.worksheets:
        rows = [[str(cell.value) if cell.value is not None else "" for cell in row]
                for row in sheet.iter_rows()]
        rows = [row for row in rows if any(c.strip() for c in row)]
        if not rows:
            continue
        md = _table_to_markdown(rows)
        if md:
            sections.append(f"## {sheet.title}\n\n{md}")
    wb.close()

    raw = "\n\n".join(sections)
    return _clean(raw, level=cleaning)


def from_markdown(path: str, cleaning: CleaningLevel = CleaningLevel.STANDARD) -> str:
    """Extract plain text from a Markdown file by stripping syntax markers.

    Removes: headings (``#``), bold/italic (``*``, ``_``), inline code
    (`` ` ``), links (``[text](url)``), images (``![alt](url)``), horizontal
    rules, and blockquote markers.

    Args:
        path: Path to the ``.md`` or ``.markdown`` file.

    Returns:
        Plain-text string with Markdown syntax removed.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Markdown file not found: {path}")

    # Use errors="replace" to handle non-UTF-8 Markdown files gracefully.
    text = p.read_text(encoding="utf-8", errors="replace")
    return _clean_markdown_text(text, cleaning)


def from_image(path: str, cleaning: CleaningLevel = CleaningLevel.THOROUGH) -> str:
    """Extract text from an image file via OCR (Tesseract).

    Requires ``pytesseract``, ``Pillow``, **and** a system Tesseract install.
    On Windows: https://github.com/UB-Mannheim/tesseract/wiki
    On Linux: ``apt install tesseract-ocr``

    Args:
        path: Path to the image file (.png, .jpg, .jpeg, .tiff, .bmp, .gif).

    Returns:
        OCR-extracted text string.

    Raises:
        ImportError: If ``pytesseract`` or ``Pillow`` is not installed.
        FileNotFoundError: If ``path`` does not exist.
        RuntimeError: If Tesseract is not found on the system PATH.
    """
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "pytesseract and Pillow are required for image OCR. "
            "Install with: pip install pytesseract Pillow\n"
            "You also need Tesseract on your system: "
            "https://github.com/UB-Mannheim/tesseract/wiki"
        ) from exc

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    try:
        text = pytesseract.image_to_string(Image.open(str(p)))
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError(
            "Tesseract not found. Install it:\n"
            "  Linux:   apt install tesseract-ocr\n"
            "  Windows: https://github.com/UB-Mannheim/tesseract/wiki"
        ) from exc

    # OCR output is always cleaned at THOROUGH level regardless of the
    # caller's preference — raw OCR tends to have many short noise lines.
    return _clean(text, level=CleaningLevel.THOROUGH)


def from_txt(path: str, cleaning: CleaningLevel = CleaningLevel.STANDARD) -> str:
    """Read a plain-text file.

    Args:
        path: Path to the ``.txt`` file.

    Returns:
        Cleaned text content.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Text file not found: {path}")
    # Use errors="replace" to handle non-UTF-8 files gracefully instead of
    # raising UnicodeDecodeError when called from a single-file ingest path.
    return _clean(p.read_text(encoding="utf-8", errors="replace"), level=cleaning)
