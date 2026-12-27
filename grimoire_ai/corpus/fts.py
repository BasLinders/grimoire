"""Disk-backed BM25 retrieval over SQLite FTS5 (roadmap C3, ``docs/retrieval_fts5.md``).

``FtsCorpus`` has the interface ``InferenceEngine`` already uses for
``GrimoireCorpus``: ``query(text, top_k) -> list[QueryResult]``. The engine,
CRAG, the corrective retry, the router and the eval suite work unchanged.

Usage::

    from grimoire_ai.corpus.fts import FtsCorpus

    corpus = FtsCorpus.from_files(txt_files, "data/corpus/saga/.cache/fts-abc.sqlite")
    for r in corpus.query("What is the armor class of a goblin?", top_k=3):
        print(r.score, r.source, r.excerpt[:60])

Differences from the lexical (Jaccard) backend:

- Passages are paragraphs of up to ``MAX_CHUNK_CHARS`` characters, each led
  by its section heading, instead of 200-character windows.
- Scores are ``-bm25()``: higher is better, but not bounded to [0, 1]. CRAG's
  and the router's thresholds are backend-specific (§4.4 of the design note).
- The index lives on disk, so memory use doesn't grow with the corpus.
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Iterator, Optional, Sequence

from grimoire_ai.corpus.corpus import QueryResult

#: Longest chunk, in characters (about 300 tokens; ``hallucination_plan.md`` Part 2).
MAX_CHUNK_CHARS = 1200

#: Weight of the heading column against the body in ``bm25()``: the entity a
#: question names is usually the heading.
HEADING_WEIGHT = 5.0

#: Bumped whenever the schema or the chunker changes, so old databases rebuild.
INDEX_VERSION = 1

_SETEXT_UNDERLINE = re.compile(r"^(=+|-+)\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_TERM = re.compile(r"[A-Za-z0-9]+")


def _heading_of(paragraph: str) -> Optional[str]:
    """The heading a paragraph starts with (``# Title`` or ``Title`` over ``===``), else None."""
    lines = paragraph.split("\n", 2)
    first = lines[0].strip()
    if first.startswith("#"):
        return first.lstrip("#").strip() or None
    if len(lines) > 1 and len(lines[1].strip()) >= 3 and _SETEXT_UNDERLINE.match(lines[1].strip()):
        return first or None
    return None


def _split_long(paragraph: str, limit: int) -> list[str]:
    """Cut *paragraph* at sentence boundaries into pieces of at most *limit* characters.

    A single sentence longer than *limit* is cut at the last space before it.
    """
    pieces: list[str] = []
    buf = ""
    for sentence in _SENTENCE_END.split(paragraph):
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.append(sentence[:cut].rstrip())
            sentence = sentence[cut:].lstrip()
        if buf and len(buf) + 1 + len(sentence) > limit:
            pieces.append(buf)
            buf = sentence
        else:
            buf = f"{buf} {sentence}" if buf else sentence
    if buf:
        pieces.append(buf)
    return pieces


def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> Iterator[tuple[str, str]]:
    """Split *text* into ``(heading, passage)`` chunks.

    Paragraphs (separated by blank lines) are merged up to *max_chars*. A
    paragraph that starts with a heading starts a new chunk and sets the
    current heading. A chunk that doesn't start with its heading's line gets
    it prepended (``# Heading``), so every injected passage names its subject.
    The heading line doesn't count toward *max_chars*.
    """
    heading = ""
    buf: list[str] = []
    size = 0

    def flush() -> Optional[tuple[str, str]]:
        if not buf:
            return None
        body = "\n\n".join(buf)
        if heading and _heading_of(buf[0]) is None:
            body = f"# {heading}\n{body}"
        return heading, body

    for para in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        para = para.strip()
        if not para:
            continue
        new_heading = _heading_of(para)
        if new_heading is not None:
            chunk = flush()
            if chunk:
                yield chunk
            heading, buf, size = new_heading, [], 0
        for piece in _split_long(para, max_chars) if len(para) > max_chars else [para]:
            if buf and size + 2 + len(piece) > max_chars:  # 2: the blank line between
                chunk = flush()
                if chunk:
                    yield chunk
                buf, size = [], 0
            size += len(piece) + (2 if buf else 0)
            buf.append(piece)
    chunk = flush()
    if chunk:
        yield chunk


def match_expression(text: str) -> Optional[str]:
    """The FTS5 ``MATCH`` expression for a question: its non-stopword terms, quoted, OR-ed.

    Every term is quoted, so no FTS5 operator in user text reaches ``MATCH``.
    Returns ``None`` when nothing is left to search for.
    """
    from grimoire_ai.llm.eval.grounding import STOPWORDS

    terms = [t for t in _TERM.findall(text) if len(t) > 1 and t.lower() not in STOPWORDS]
    terms = list(dict.fromkeys(t.lower() for t in terms))
    if not terms:
        return None
    return " OR ".join(f'"{t}"' for t in terms)


class FtsCorpus:
    """BM25 retrieval over an FTS5 database of heading-led passages.

    Open an existing database with ``FtsCorpus(path)``; build or reuse one
    for a set of files with ``FtsCorpus.from_files``.

    Args:
        path: The SQLite database ``build`` wrote.

    Raises:
        FileNotFoundError: If *path* doesn't exist.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"FTS5 index not found: {self.path}")
        # Gradio calls from worker threads; the lock serializes the one connection.
        self._db = sqlite3.connect(
            f"file:{self.path.as_posix()}?mode=ro", uri=True, check_same_thread=False,
        )
        self._lock = threading.Lock()
        self._size = self._db.execute("SELECT count(*) FROM passages").fetchone()[0]

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    @staticmethod
    def build(
        files: Sequence[Path], path: str | Path, tier: str = "", max_chars: int = MAX_CHUNK_CHARS,
    ) -> int:
        """Write a fresh database at *path* from *files*; return the number of chunks.

        Written to a temporary file first and then moved into place, so a
        failed build never leaves a half-written index that looks fresh.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        if tmp.exists():
            tmp.unlink()
        db = sqlite3.connect(tmp)
        n = 0
        try:
            db.execute(
                "CREATE VIRTUAL TABLE passages USING fts5("
                "heading, body, source UNINDEXED, tier UNINDEXED, "
                "tokenize='porter unicode61')"
            )
            db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
            db.execute("INSERT INTO meta VALUES ('index_version', ?)", (str(INDEX_VERSION),))
            db.execute("INSERT INTO meta VALUES ('max_chars', ?)", (str(max_chars),))
            for f in files:
                text = Path(f).read_text(encoding="utf-8", errors="replace")
                rows = [(h, body, Path(f).stem, tier) for h, body in chunk_text(text, max_chars)]
                db.executemany("INSERT INTO passages VALUES (?, ?, ?, ?)", rows)
                n += len(rows)
            db.execute("INSERT INTO passages(passages) VALUES ('optimize')")
            db.commit()
        finally:
            db.close()
        os.replace(tmp, path)
        return n

    @staticmethod
    def is_fresh(files: Sequence[Path], path: str | Path, max_chars: int = MAX_CHUNK_CHARS) -> bool:
        """Whether *path* exists, is newer than every file, and was built by this code."""
        path = Path(path)
        if not path.is_file() or not files:
            return False
        if path.stat().st_mtime < max(Path(f).stat().st_mtime for f in files):
            return False
        try:
            db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
            try:
                meta = dict(db.execute("SELECT key, value FROM meta").fetchall())
            finally:
                db.close()
        except sqlite3.Error:
            return False
        return meta.get("index_version") == str(INDEX_VERSION) and meta.get("max_chars") == str(max_chars)

    @classmethod
    def from_files(
        cls, files: Sequence[Path], path: str | Path, max_chars: int = MAX_CHUNK_CHARS,
    ) -> "FtsCorpus":
        """Open the database at *path*, building it first unless it is fresh for *files*."""
        if not cls.is_fresh(files, path, max_chars):
            cls.build(files, path, max_chars=max_chars)
        return cls(path)

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def query(self, text: str, top_k: int = 5) -> list[QueryResult]:
        """The *top_k* passages for *text*, best first, scored ``-bm25()``.

        Returns an empty list when *text* has no searchable term or nothing matches.
        """
        expr = match_expression(text)
        if expr is None or top_k <= 0:
            return []
        with self._lock:
            rows = self._db.execute(
                "SELECT body, source, bm25(passages, ?, 1.0) AS rank FROM passages "
                "WHERE passages MATCH ? ORDER BY rank LIMIT ?",
                (HEADING_WEIGHT, expr, top_k),
            ).fetchall()
        return [
            QueryResult(multi_token=(), next_token=None, score=-rank, source=source, excerpt=body)
            for body, source, rank in rows
        ]

    @property
    def size(self) -> int:
        """The number of passages in the index."""
        return self._size

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._db.close()
