"""The package version has one source: ``grimoire_ai.__version__``.

``pyproject.toml`` declares the version dynamic and reads it from that
literal, so the two can never disagree. Releases are tagged
``vMAJOR.MINOR.PATCH`` (docs/roadmap.md, item E1).
"""

import re
from pathlib import Path

import pytest

import grimoire_ai

ROOT = Path(__file__).resolve().parent.parent
SEMVER = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


def test_version_is_major_minor_patch():
    assert SEMVER.match(grimoire_ai.__version__), grimoire_ai.__version__


def test_pyproject_reads_version_from_package():
    tomllib = pytest.importorskip("tomllib")
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert "version" not in project, "set the version in grimoire_ai/__init__.py only"
    assert "version" in project.get("dynamic", [])
    dynamic = data["tool"]["setuptools"]["dynamic"]["version"]
    assert dynamic == {"attr": "grimoire_ai.__version__"}


def test_version_is_set_in_exactly_one_place():
    hits = [
        path
        for path in (ROOT / "grimoire_ai").rglob("*.py")
        if re.search(r"^__version__\s*=", path.read_text(encoding="utf-8"), re.M)
    ]
    assert hits == [ROOT / "grimoire_ai" / "__init__.py"]
