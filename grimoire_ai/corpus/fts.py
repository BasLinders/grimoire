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

Tiers (§4.3): every passage carries the name of the tier its file belongs to.
The first tier is always searched; a later tier only when the best score so
far is below its ``fallback_below``. See ``FtsCorpus.query``.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

from grimoire_ai.corpus.corpus import QueryResult

#: Longest chunk, in characters (about 300 tokens; ``hallucination_plan.md`` Part 2).
MAX_CHUNK_CHARS = 1200

#: Weight of the heading column against the body in ``bm25()``: the entity a
#: question names is usually the heading.
HEADING_WEIGHT = 5.0

#: Bumped whenever the schema or the chunker changes, so old databases rebuild.
INDEX_VERSION = 2

@dataclass(frozen=True)
class Tier:
    """One retrieval tier: a name, and the score below which it is searched.

    Attributes:
        name: The tier's name, as stored in the ``tier`` column.
        fallback_below: For every tier but the first: it is searched only
            when the best score of the tiers before it is below this BM25
            value (or they found nothing). ``None`` for the first tier,
            which is always searched.
    """

    name: str
    fallback_below: Optional[float] = None


def tier_key(files: Sequence[Path], file_tiers: Optional[Sequence[str]]) -> str:
    """A key for which file is in which tier; ``""`` when no file has a tier.

    Stored in the database, so a change of tier assignment rebuilds it even
    when the set of files is the same.
    """
    if not file_tiers or not any(file_tiers):
        return ""
    lines = sorted(f"{Path(f).resolve()}\t{t}" for f, t in zip(files, file_tiers))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


_SETEXT_UNDERLINE = re.compile(r"^(=+|-+)\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_TERM = re.compile(r"[A-Za-z0-9]+")


def _heading_of(paragraph: str) -> Optional[tuple[int, str]]:
    """The heading a paragraph starts with, as ``(level, text)``, else None.

    ATX headings (``## Title``) have their number of ``#``; setext headings
    (``Title`` over ``===`` or ``---``) are level 1 or 2.
    """
    lines = paragraph.split("\n", 2)
    first = lines[0].strip()
    if first.startswith("#"):
        text = first.lstrip("#").strip()
        return (len(first) - len(first.lstrip("#")), text) if text else None
    if len(lines) > 1 and len(lines[1].strip()) >= 3 and _SETEXT_UNDERLINE.match(lines[1].strip()):
        return (1 if lines[1].strip().startswith("=") else 2, first) if first else None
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
    paragraph that starts with a heading starts a new chunk. Headings nest by
    level, and every chunk is led by the full path of headings above it
    (``# Stone Giant`` then ``## Traits``), so an injected passage always
    names its subject, also under a sub-heading. The heading column holds the
    nearest heading only (``Traits``): with the whole path there, BM25's
    heading weight ranks every sub-section of an entity above its one stat
    block (measured on the dev set, hit@5 98.4% against 92.9%). The heading
    lines don't count toward *max_chars*.
    """
    path: list[tuple[int, str]] = []
    buf: list[str] = []
    size = 0

    def flush() -> Optional[tuple[str, str]]:
        if not buf:
            return None
        # The chunk's own heading line is already in it when it starts with one.
        above = path[:-1] if path and _heading_of(buf[0]) is not None else path
        lines = [f"{'#' * level} {title}" for level, title in above]
        body = "\n".join(lines + ["\n\n".join(buf)])
        return (path[-1][1] if path else ""), body

    for para in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        para = para.strip()
        if not para:
            continue
        heading = _heading_of(para)
        if heading is not None:
            chunk = flush()
            if chunk:
                yield chunk
            path = [h for h in path if h[0] < heading[0]] + [heading]
            buf, size = [], 0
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
        tiers: The tiers to search, in order (see ``query``). ``None`` or
            empty searches every passage at once, as without tiers.

    Raises:
        FileNotFoundError: If *path* doesn't exist.
        ValueError: If the first tier has a ``fallback_below``, a later one
            hasn't, or two tiers share a name.
    """

    def __init__(self, path: str | Path, tiers: Optional[Sequence[Tier]] = None) -> None:
        self.path = Path(path)
        self.tiers: list[Tier] = list(tiers or [])
        _check_tiers(self.tiers)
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
        files: Sequence[Path],
        path: str | Path,
        tier: str = "",
        max_chars: int = MAX_CHUNK_CHARS,
        file_tiers: Optional[Sequence[str]] = None,
    ) -> int:
        """Write a fresh database at *path* from *files*; return the number of chunks.

        Every passage of a file gets that file's tier: ``file_tiers[i]`` for
        ``files[i]`` when given, otherwise *tier* for all of them.

        Written to a temporary file first and then moved into place, so a
        failed build never leaves a half-written index that looks fresh.
        """
        if file_tiers is not None and len(file_tiers) != len(files):
            raise ValueError(f"file_tiers has {len(file_tiers)} entries for {len(files)} files.")
        tiers = list(file_tiers) if file_tiers is not None else [tier] * len(files)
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
            db.execute("INSERT INTO meta VALUES ('tiers', ?)", (tier_key(files, tiers),))
            for f, file_tier in zip(files, tiers):
                text = Path(f).read_text(encoding="utf-8", errors="replace")
                rows = [(h, body, Path(f).stem, file_tier) for h, body in chunk_text(text, max_chars)]
                db.executemany("INSERT INTO passages VALUES (?, ?, ?, ?)", rows)
                n += len(rows)
            db.execute("INSERT INTO passages(passages) VALUES ('optimize')")
            db.commit()
        finally:
            db.close()
        os.replace(tmp, path)
        return n

    @staticmethod
    def is_fresh(
        files: Sequence[Path],
        path: str | Path,
        max_chars: int = MAX_CHUNK_CHARS,
        file_tiers: Optional[Sequence[str]] = None,
    ) -> bool:
        """Whether *path* exists, is newer than every file, and was built by this code
        with the same tier assignment."""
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
        return (
            meta.get("index_version") == str(INDEX_VERSION)
            and meta.get("max_chars") == str(max_chars)
            # A database from before tiers has no key, which is right for one without.
            and meta.get("tiers", "") == tier_key(files, file_tiers)
        )

    @classmethod
    def from_files(
        cls,
        files: Sequence[Path],
        path: str | Path,
        max_chars: int = MAX_CHUNK_CHARS,
        file_tiers: Optional[Sequence[str]] = None,
        tiers: Optional[Sequence[Tier]] = None,
    ) -> "FtsCorpus":
        """Open the database at *path*, building it first unless it is fresh for *files*.

        Args:
            files: The source files.
            path: The database file.
            max_chars: Longest chunk.
            file_tiers: The tier name of each file, aligned with *files*.
                Every name must be one of *tiers*.
            tiers: The tiers to search, in order (see ``query``).

        Raises:
            ValueError: If a file's tier isn't one of *tiers*.
        """
        if file_tiers is not None:
            names = {t.name for t in tiers or []}
            unknown = sorted(set(file_tiers) - names)
            if unknown:
                raise ValueError(f"Files assigned to undeclared tier(s) {unknown}.")
        if not cls.is_fresh(files, path, max_chars, file_tiers):
            cls.build(files, path, max_chars=max_chars, file_tiers=file_tiers)
        return cls(path, tiers=tiers)

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def query(self, text: str, top_k: int = 5, tier: Optional[str] = None) -> list[QueryResult]:
        """The *top_k* passages for *text*, scored ``-bm25()``.

        Without tiers, the best *top_k* of all passages, best first. With
        tiers, the first tier is searched, then each later tier whose
        ``fallback_below`` is above the best score found so far (or every
        later tier while nothing was found). A fallback tier is searched
        because the tiers before it had nothing good, so its results go ahead
        of theirs: the last tier searched comes first, then the one before
        it, each best first, cut at *top_k*. When the first tier answers,
        that is just its best *top_k*.

        Args:
            text: The question.
            top_k: How many passages to return.
            tier: Search only this tier, without the fallback rule.

        Returns:
            The passages; empty when *text* has no searchable term or nothing matches.
        """
        expr = match_expression(text)
        if expr is None or top_k <= 0:
            return []
        if tier is not None or not self.tiers:
            return self._search(expr, top_k, tier)

        found: list[list[QueryResult]] = []
        best: Optional[float] = None
        for i, t in enumerate(self.tiers):
            if i > 0 and best is not None and best >= t.fallback_below:
                continue
            results = self._search(expr, top_k, t.name)
            if results:
                found.append(results)
                best = results[0].score if best is None else max(best, results[0].score)
        return [r for results in reversed(found) for r in results][:top_k]

    def _search(self, expr: str, top_k: int, tier: Optional[str]) -> list[QueryResult]:
        """The best *top_k* passages matching *expr*, in one tier or in all."""
        sql = "SELECT body, source, bm25(passages, ?, 1.0) AS rank FROM passages WHERE passages MATCH ?"
        args: tuple = (HEADING_WEIGHT, expr)
        if tier is not None:
            sql += " AND tier = ?"
            args += (tier,)
        with self._lock:
            rows = self._db.execute(sql + " ORDER BY rank LIMIT ?", args + (top_k,)).fetchall()
        return [
            QueryResult(multi_token=(), next_token=None, score=-rank, source=source, excerpt=body)
            for body, source, rank in rows
        ]

    def chunks(self, heading: str, source: Optional[str] = None) -> list[QueryResult]:
        """Every passage under *heading* (exact, case-insensitive), in file order.

        With *source*, only those from that file (its stem). Scores are 0.0:
        this is a lookup, not a ranking.
        """
        sql = "SELECT body, source FROM passages WHERE lower(heading) = lower(?)"
        args: tuple = (heading,)
        if source is not None:
            sql += " AND source = ?"
            args += (source,)
        with self._lock:
            rows = self._db.execute(sql + " ORDER BY rowid", args).fetchall()
        return [QueryResult(multi_token=(), next_token=None, score=0.0, source=s, excerpt=b) for b, s in rows]

    @property
    def size(self) -> int:
        """The number of passages in the index."""
        return self._size

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._db.close()


def _check_tiers(tiers: Sequence[Tier]) -> None:
    """Raise ``ValueError`` unless *tiers* is a valid search order."""
    names = [t.name for t in tiers]
    if len(set(names)) != len(names):
        raise ValueError(f"Tier names must be unique, got {names}.")
    for i, t in enumerate(tiers):
        if i == 0 and t.fallback_below is not None:
            raise ValueError(f"The first tier ({t.name!r}) is always searched; it takes no fallback_below.")
        if i > 0 and t.fallback_below is None:
            raise ValueError(f"Tier {t.name!r} needs a fallback_below: the score below which it is searched.")
