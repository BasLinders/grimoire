"""Unit tests for the FTS5 BM25 backend (grimoire_ai/corpus/fts.py)."""

from __future__ import annotations

import os
import sqlite3

import pytest

from grimoire_ai.corpus import fts
from grimoire_ai.corpus.fts import FtsCorpus, chunk_text, match_expression

GOBLIN = """# Goblin
Type: Humanoid | Size: Small | CR: 1/4
HP: 7 (2d6) | AC: 15 (leather armor, shield)

Nimble Escape. The goblin can take the Disengage or Hide action as a bonus action.
"""

ORC = """# Orc
Type: Humanoid | Size: Medium | CR: 1/2
HP: 15 (2d8+6) | AC: 13 (hide armor)

Aggressive. As a bonus action, the orc can move up to its speed toward a hostile creature.
"""

SRD = """Combat
======

Grappling

When you want to grab a creature, you can use the Attack action to make a grapple.
A grappled creature has its speed reduced to zero.
"""


@pytest.fixture
def corpus(tmp_path):
    files = []
    for name, text in {"monsters_goblin.txt": GOBLIN, "monsters_orc.txt": ORC, "srd_combat.txt": SRD}.items():
        f = tmp_path / name
        f.write_text(text, encoding="utf-8")
        files.append(f)
    c = FtsCorpus.from_files(files, tmp_path / ".cache" / "fts-test.sqlite")
    yield c
    c.close()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def test_chunks_start_with_their_heading():
    chunks = list(chunk_text(GOBLIN + "\n" + ORC))
    assert [h for h, _ in chunks] == ["Goblin", "Orc"]
    assert chunks[0][1].startswith("# Goblin") and "Nimble Escape" in chunks[0][1]


def test_setext_heading_is_recognized():
    (heading, body), = chunk_text(SRD)
    assert heading == "Combat" and body.startswith("Combat\n======")


def test_continuation_chunk_gets_the_heading_prepended():
    text = "# Dragon\n" + "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(6))
    chunks = list(chunk_text(text, max_chars=500))
    assert len(chunks) > 1
    assert all(body.startswith("# Dragon") for _, body in chunks)
    assert all(len(body) <= 500 + len("# Dragon\n") for _, body in chunks)


def test_long_paragraph_is_cut_at_sentence_boundaries():
    para = " ".join(f"Sentence number {i} ends here." for i in range(100))
    chunks = list(chunk_text(para, max_chars=200))
    assert len(chunks) > 1
    assert all(len(body) <= 200 for _, body in chunks)
    assert all(body.endswith(".") for _, body in chunks)
    assert " ".join(body for _, body in chunks) == para


def test_overlong_sentence_is_cut_at_a_space():
    para = "word " * 300
    chunks = list(chunk_text(para.strip(), max_chars=100))
    assert all(len(body) <= 100 for _, body in chunks)
    assert sum(body.count("word") for _, body in chunks) == 300


# ---------------------------------------------------------------------------
# Query expression
# ---------------------------------------------------------------------------

def test_match_expression_drops_stopwords_and_quotes_terms():
    assert match_expression("What is the AC of a Goblin?") == '"ac" OR "goblin"'


def test_match_expression_neutralizes_fts_operators():
    expr = match_expression('goblin" OR NEAR(orc) AND -dragon*')
    assert expr == '"goblin" OR "near" OR "orc" OR "dragon"'


def test_match_expression_none_without_terms():
    assert match_expression("what is the?") is None


# ---------------------------------------------------------------------------
# Querying
# ---------------------------------------------------------------------------

def test_query_ranks_the_named_entity_first(corpus):
    results = corpus.query("What is the armor class of a goblin?", top_k=3)
    assert results[0].source == "monsters_goblin"
    assert results[0].excerpt.startswith("# Goblin")
    assert all(r.score > 0 for r in results)
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_query_stems_with_porter(corpus):
    assert corpus.query("grappling creatures", top_k=1)[0].source == "srd_combat"


def test_query_without_match_or_terms_is_empty(corpus):
    assert corpus.query("xyzzy plugh", top_k=5) == []
    assert corpus.query("what is the", top_k=5) == []
    assert corpus.query("goblin", top_k=0) == []


def test_query_respects_top_k_and_size(corpus):
    assert len(corpus.query("humanoid", top_k=1)) == 1
    assert corpus.size == 3


def test_query_with_quote_in_user_text_does_not_raise(corpus):
    assert corpus.query('the "goblin\'s AC', top_k=1)[0].source == "monsters_goblin"


# ---------------------------------------------------------------------------
# Building and freshness
# ---------------------------------------------------------------------------

def test_fresh_database_is_reused_and_stale_one_rebuilt(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("# Goblin\nSmall humanoid.", encoding="utf-8")
    db = tmp_path / "fts.sqlite"
    FtsCorpus.from_files([f], db).close()
    assert FtsCorpus.is_fresh([f], db)

    f.write_text("# Kobold\nSmall dragon.", encoding="utf-8")
    later = db.stat().st_mtime + 10
    os.utime(f, (later, later))
    assert not FtsCorpus.is_fresh([f], db)
    c = FtsCorpus.from_files([f], db)
    try:
        assert c.query("kobold", top_k=1) and not c.query("goblin", top_k=1)
    finally:
        c.close()


def test_database_of_another_index_version_is_stale(tmp_path, monkeypatch):
    f = tmp_path / "a.txt"
    f.write_text("# Goblin\nSmall humanoid.", encoding="utf-8")
    db = tmp_path / "fts.sqlite"
    FtsCorpus.build([f], db)
    monkeypatch.setattr(fts, "INDEX_VERSION", fts.INDEX_VERSION + 1)
    assert not FtsCorpus.is_fresh([f], db)


def test_corrupt_database_is_stale(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("text", encoding="utf-8")
    db = tmp_path / "fts.sqlite"
    db.write_bytes(b"not a database")
    os.utime(db, (db.stat().st_mtime + 10,) * 2)
    assert not FtsCorpus.is_fresh([f], db)


def test_schema_has_tier_and_source_columns(tmp_path):
    f = tmp_path / "srd_a.txt"
    f.write_text("# Goblin\nSmall humanoid.", encoding="utf-8")
    db = tmp_path / "fts.sqlite"
    FtsCorpus.build([f], db, tier="rules")
    con = sqlite3.connect(db)
    try:
        assert con.execute("SELECT heading, source, tier FROM passages").fetchall() == [
            ("Goblin", "srd_a", "rules")]
    finally:
        con.close()


def test_missing_database_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        FtsCorpus(tmp_path / "none.sqlite")


def test_sub_heading_chunks_keep_the_heading_path():
    text = ("# Stone Giant\nType: giant\n\n## Traits\n\nStone Camouflage: The giant hides in rock.\n\n"
            "## Actions\n\nRock: Ranged attack.\n\n# Grick\n\n## Traits\n\nStone Camouflage: The grick hides.")
    chunks = list(chunk_text(text))
    assert [h for h, _ in chunks] == ["Stone Giant", "Traits", "Actions", "Grick", "Traits"]
    assert chunks[1][1] == "# Stone Giant\n## Traits\n\nStone Camouflage: The giant hides in rock."
    assert chunks[4][1].startswith("# Grick\n## Traits")


def test_continuation_under_a_sub_heading_gets_the_whole_path():
    text = "# Dragon\n\n## Lair\n\n" + "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(4))
    chunks = list(chunk_text(text, max_chars=400))
    assert all(body.startswith("# Dragon\n## Lair") for _, body in chunks[1:])


# ---------------------------------------------------------------------------
# Tiers
# ---------------------------------------------------------------------------

FORUM = """# Grappling a goblin

Q: Can a goblin escape a grapple with Nimble Escape? A: No, Disengage doesn't end a grapple.
"""


@pytest.fixture
def tier_files(tmp_path):
    files = []
    for name, text in {"monsters_goblin.txt": GOBLIN, "srd_combat.txt": SRD, "rpg_se_1.txt": FORUM}.items():
        f = tmp_path / name
        f.write_text(text, encoding="utf-8")
        files.append(f)
    return files, ["rules", "rules", "forum"]


def _tiered(tmp_path, tier_files, fallback_below):
    files, file_tiers = tier_files
    tiers = [fts.Tier("rules"), fts.Tier("forum", fallback_below)]
    return FtsCorpus.from_files(files, tmp_path / "tiers.sqlite", file_tiers=file_tiers, tiers=tiers)


def test_fallback_tier_not_searched_when_first_tier_scores_high_enough(tmp_path, tier_files):
    c = _tiered(tmp_path, tier_files, fallback_below=-1e9)
    try:
        results = c.query("goblin grapple", top_k=5)
        assert results and all(r.source != "rpg_se_1" for r in results)
    finally:
        c.close()


def test_fallback_tier_results_come_first_when_searched(tmp_path, tier_files):
    c = _tiered(tmp_path, tier_files, fallback_below=1e9)
    try:
        results = c.query("goblin grapple", top_k=5)
        assert results[0].source == "rpg_se_1"
        assert {r.source for r in results[1:]} == {"monsters_goblin", "srd_combat"}
        assert len(c.query("goblin grapple", top_k=1)) == 1
    finally:
        c.close()


def test_fallback_tier_searched_when_first_tier_finds_nothing(tmp_path, tier_files):
    c = _tiered(tmp_path, tier_files, fallback_below=-1e9)
    try:
        only_forum = c.query("doesn't end", top_k=5)
        assert [r.source for r in only_forum] == ["rpg_se_1"]
    finally:
        c.close()


def test_query_one_tier(tmp_path, tier_files):
    c = _tiered(tmp_path, tier_files, fallback_below=-1e9)
    try:
        assert {r.source for r in c.query("goblin grapple", top_k=5, tier="forum")} == {"rpg_se_1"}
    finally:
        c.close()


def test_changed_tier_assignment_rebuilds(tmp_path, tier_files):
    files, file_tiers = tier_files
    db = tmp_path / "tiers.sqlite"
    _tiered(tmp_path, tier_files, fallback_below=5.0).close()
    assert FtsCorpus.is_fresh(files, db, file_tiers=file_tiers)
    assert not FtsCorpus.is_fresh(files, db, file_tiers=["rules", "forum", "forum"])
    assert not FtsCorpus.is_fresh(files, db)


def test_database_from_before_tiers_is_fresh_without_tiers(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("# Goblin\nSmall humanoid.", encoding="utf-8")
    db = tmp_path / "fts.sqlite"
    FtsCorpus.build([f], db)
    con = sqlite3.connect(db)
    con.execute("DELETE FROM meta WHERE key = 'tiers'")
    con.commit()
    con.close()
    os.utime(db, (db.stat().st_mtime + 10,) * 2)
    assert FtsCorpus.is_fresh([f], db)


@pytest.mark.parametrize("tiers, match", [
    ([fts.Tier("rules", 3.0)], "always searched"),
    ([fts.Tier("rules"), fts.Tier("forum")], "needs a fallback_below"),
    ([fts.Tier("rules"), fts.Tier("rules", 1.0)], "unique"),
])
def test_invalid_tiers_are_refused(corpus, tiers, match):
    with pytest.raises(ValueError, match=match):
        FtsCorpus(corpus.path, tiers=tiers)


def test_files_in_undeclared_tier_are_refused(tmp_path, tier_files):
    files, file_tiers = tier_files
    with pytest.raises(ValueError, match="undeclared"):
        FtsCorpus.from_files(files, tmp_path / "x.sqlite", file_tiers=file_tiers, tiers=[fts.Tier("rules")])
