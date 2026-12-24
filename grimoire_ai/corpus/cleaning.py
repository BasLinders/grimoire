"""Text cleaning levels and the post-processing shared by every ingest reader.

Split out of ``ingest.py``; both ``CleaningLevel`` and ``_clean`` are
re-exported from ``grimoire_ai.corpus.ingest`` for backward compatibility.
"""

from __future__ import annotations

import re
import unicodedata
from enum import Enum


# ---------------------------------------------------------------------------
# Cleaning levels
# ---------------------------------------------------------------------------

class CleaningLevel(str, Enum):
    """Controls how aggressively extracted text is post-processed.

    Attributes:
        MINIMAL:  Unicode normalization and edge whitespace only.  Use when
            you want to preserve structure — poetry, stat blocks, tables.
        STANDARD: MINIMAL plus collapsing of multiple blank lines and
            runs of spaces/tabs.  Good default for most prose sources.
        THOROUGH: STANDARD plus removal of very short lines (likely
            navigation remnants, page numbers, or headers) and deduplication
            of consecutive identical paragraphs.  Best for web-scraped HTML
            where boilerplate stripping leaves residual fragments.
    """

    MINIMAL  = "minimal"
    STANDARD = "standard"
    THOROUGH = "thorough"


# Thorough cleaning: lines with fewer than this many words are dropped.
_MIN_WORDS_THOROUGH = 4


def _clean(text: str, level: CleaningLevel = CleaningLevel.STANDARD) -> str:
    """Post-process extracted text according to ``level``.

    Args:
        text: Raw extracted text string.
        level: One of ``CleaningLevel.MINIMAL``, ``STANDARD``, ``THOROUGH``.

    Returns:
        Cleaned text string.
    """
    # Always normalise Unicode and strip edges — applies at every level.
    text = unicodedata.normalize("NFKC", text)
    text = text.strip()

    if level == CleaningLevel.MINIMAL:
        return text

    # Standard and above: collapse whitespace.
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    if level == CleaningLevel.THOROUGH:
        # Drop lines that are too short to be meaningful prose.
        lines = text.splitlines()
        lines = [
            line for line in lines
            if len(line.split()) >= _MIN_WORDS_THOROUGH or not line.strip()
        ]
        text = "\n".join(lines)

        # Deduplicate consecutive identical paragraphs.
        paragraphs = text.split("\n\n")
        deduped: list[str] = []
        prev = None
        for para in paragraphs:
            stripped = para.strip()
            if stripped != prev:
                deduped.append(para)
                prev = stripped
        text = "\n\n".join(deduped)

        # Re-collapse any blank lines introduced by the line filter.
        text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
