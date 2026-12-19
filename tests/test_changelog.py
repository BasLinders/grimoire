"""
Changelog fragments in changes/ and the tool that releases them
(tools/changelog.py; see changes/README.md).
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import changelog  # noqa: E402


def test_committed_fragments_are_valid():
    # Raises with the file name and the reason for an invalid fragment.
    changelog.fragments(ROOT / "changes")


def test_changelog_keeps_an_unreleased_heading():
    assert "\n## Unreleased\n" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_current_version_matches_package():
    import grimoire_ai

    assert changelog.current_version() == grimoire_ai.__version__


@pytest.mark.parametrize("name,text,reason", [
    ("Bad_Name.added.md", "# x\n\ny", "name must be"),
    ("thing.new.md", "# x\n\ny", "kind must be"),
    ("thing.added.md", "no title\n\ny", "first line"),
    ("thing.added.md", "# title only", "needs text"),
    ("thing.added.md", "# x\n\n## Sub\n\ny", "####"),
])
def test_invalid_fragments_are_rejected(tmp_path, name, text, reason):
    (tmp_path / name).write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        changelog.fragments(tmp_path)


@pytest.mark.parametrize("title,needed", [
    ("feat(eval): pinned baseline file (A1)", True),
    ("fix: loop guard misses templated repeats", True),
    ("perf(sampler): vectorize repetition penalty", True),
    ("docs(dev): roadmap row", False),
    ("chore(release): 3.1.0", False),
    ("refactor!: rename checkpoint keys", True),
    ("test: more cases", False),
])
def test_title_types(title, needed):
    assert changelog.needs_fragment(title) is needed


@pytest.mark.parametrize("title", [
    "Add baseline file", "feat baseline file", "feat(): x", "Feat: x", "feat(A1): x", "feat: ",
])
def test_non_conventional_titles_are_rejected(title):
    with pytest.raises(ValueError, match="not '<type>"):
        changelog.needs_fragment(title)


def _release_tree(tmp_path, version="1.0.0"):
    changes = tmp_path / "changes"
    changes.mkdir()
    (changes / "README.md").write_text("kept", encoding="utf-8")
    log = tmp_path / "CHANGELOG.md"
    log.write_text(
        "# Changelog\n\n## Unreleased\n\nSee changes/.\n\n## 1.0.0 (2026-01-01)\n\nOld.\n",
        encoding="utf-8",
    )
    init = tmp_path / "__init__.py"
    init.write_text(f'"""Doc."""\n\n__version__ = "{version}"\n', encoding="utf-8")
    return changes, log, init


def test_build_writes_section_in_kind_order_sets_version_and_deletes_fragments(tmp_path):
    changes, log, init = _release_tree(tmp_path)
    (changes / "b-thing.added.md").write_text("# b thing\n\nBody b.\n", encoding="utf-8")
    (changes / "a-thing.fixed.md").write_text("# a fix\n\nBody a.\n", encoding="utf-8")
    (changes / "d-ckpt.model.md").write_text("# d checkpoint\n\nDeltas.\n", encoding="utf-8")
    (changes / "c-thing.breaking.md").write_text("# c break\n\n- item\n", encoding="utf-8")

    assert changelog.build("1.1.0", "2026-12-19", log, changes, init) == 4
    assert log.read_text(encoding="utf-8") == (
        "# Changelog\n\n## Unreleased\n\nSee changes/.\n\n"
        "## 1.1.0 (2026-12-19)\n\n"
        "### Breaking: c break\n\n- item\n\n"
        "### New production checkpoint: d checkpoint\n\nDeltas.\n\n"
        "### Added: b thing\n\nBody b.\n\n"
        "### Fixed: a fix\n\nBody a.\n\n"
        "## 1.0.0 (2026-01-01)\n\nOld.\n"
    )
    assert [p.name for p in changes.iterdir()] == ["README.md"]
    assert changelog.current_version(init) == "1.1.0"


def test_build_without_fragments_refuses(tmp_path):
    changes, log, init = _release_tree(tmp_path)
    with pytest.raises(ValueError, match="nothing to release"):
        changelog.build("1.1.0", "2026-12-19", log, changes, init)


@pytest.mark.parametrize("version,reason", [
    ("1.0.0", "not above"),
    ("0.9.9", "not above"),
    ("1.1", "MAJOR.MINOR.PATCH"),
    ("v1.1.0", "MAJOR.MINOR.PATCH"),
])
def test_build_refuses_a_version_that_is_not_higher(tmp_path, version, reason):
    changes, log, init = _release_tree(tmp_path)
    (changes / "a-thing.fixed.md").write_text("# a fix\n\nBody a.\n", encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        changelog.build(version, "2026-12-19", log, changes, init)
    assert (changes / "a-thing.fixed.md").exists()
    assert changelog.current_version(init) == "1.0.0"
