"""
Changelog fragments: check them, and build a release section from them.

Every pull request with a user-visible change adds one file to ``changes/``
(see changes/README.md). At release time ``build`` turns the fragments into
a section of CHANGELOG.md, deletes them and sets the package version, so the
release notes are written as the work lands.

Usage:
  python tools/changelog.py check
      Validate every fragment (name, kind, title line).
  python tools/changelog.py check --base origin/main --title "feat(x): ..."
      Also require a new or changed fragment in the diff from --base, unless
      the pull-request title's type needs none (see NO_FRAGMENT_TYPES).
      Fails when the title is not a conventional title.
  python tools/changelog.py build 3.1.0 [--date 2026-12-19]
      Write "## 3.1.0 (date)" under "## Unreleased", delete the fragments and
      set __version__ in grimoire_ai/__init__.py.
"""

from __future__ import annotations

import argparse
import datetime
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
CHANGES = ROOT / "changes"
CHANGELOG = ROOT / "CHANGELOG.md"
INIT = ROOT / "grimoire_ai" / "__init__.py"

# Fragment kinds, in the order a release section lists them, with the
# heading each one gets. "model" is a new production checkpoint.
KINDS = {
    "breaking": "Breaking",
    "removed": "Removed",
    "model": "New production checkpoint",
    "changed": "Changed",
    "deprecated": "Deprecated",
    "added": "Added",
    "fixed": "Fixed",
}

TITLE_TYPES = (
    "feat", "fix", "perf", "revert", "docs", "refactor", "test", "ci",
    "build", "chore", "style",
)
# Title types that need no fragment (one may still be added, e.g. for a docs
# change users should hear about). A "!" (breaking) always needs one.
NO_FRAGMENT_TYPES = {"docs", "refactor", "test", "ci", "build", "chore", "style"}

TITLE_RE = re.compile(
    r"^(?P<type>" + "|".join(TITLE_TYPES) + r")(\([a-z0-9][a-z0-9./-]*\))?(?P<bang>!)?: \S.*$"
)
NAME_RE = re.compile(r"^(?P<slug>[a-z0-9][a-z0-9-]*)\.(?P<kind>[a-z]+)\.md$")
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
VERSION_LINE_RE = re.compile(r'^__version__ = "([^"]*)"$', re.M)
IGNORED = {"README.md", ".gitkeep"}


@dataclass(frozen=True)
class Fragment:
    path: Path
    slug: str
    kind: str
    title: str
    body: str


def parse_fragment(path: Path) -> Fragment:
    """Reads one fragment; raises ValueError with the reason when invalid."""
    m = NAME_RE.match(path.name)
    if not m:
        raise ValueError(
            f"{path.name}: name must be <slug>.<kind>.md, slug in lowercase "
            "letters, digits and hyphens."
        )
    if m["kind"] not in KINDS:
        raise ValueError(f"{path.name}: kind must be one of {', '.join(KINDS)}.")
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    if not lines or not lines[0].startswith("# ") or not lines[0][2:].strip():
        raise ValueError(f"{path.name}: first line must be '# <title>'.")
    body = "\n".join(lines[1:]).strip()
    if not body:
        raise ValueError(f"{path.name}: needs text below the title.")
    if re.search(r"^#{1,3} ", body, re.M):
        raise ValueError(f"{path.name}: use #### or lower for headings in the body.")
    return Fragment(path, m["slug"], m["kind"], lines[0][2:].strip(), body)


def fragments(directory: Path = CHANGES) -> List[Fragment]:
    """Every fragment in ``directory``, in release order (kind, then name)."""
    if not directory.is_dir():
        return []
    found = [
        parse_fragment(p) for p in sorted(directory.iterdir())
        if p.is_file() and p.name not in IGNORED
    ]
    order = list(KINDS)
    return sorted(found, key=lambda f: (order.index(f.kind), f.slug))


def render(version: str, date: str, frags: Sequence[Fragment]) -> str:
    """The release section for ``frags``."""
    parts = [f"## {version} ({date})"]
    for f in frags:
        parts.append(f"### {KINDS[f.kind]}: {f.title}\n\n{f.body}")
    return "\n\n".join(parts) + "\n"


def needs_fragment(title: str) -> bool:
    """
    Whether a pull request with this conventional title needs a fragment.

    Raises:
        ValueError: If the title is not a conventional title.
    """
    m = TITLE_RE.match(title.strip())
    if not m:
        raise ValueError(
            f"Title {title!r} is not '<type>(<scope>): <summary>' with type one "
            f"of {', '.join(TITLE_TYPES)} (scope optional, '!' before ':' if breaking)."
        )
    return bool(m["bang"]) or m["type"] not in NO_FRAGMENT_TYPES


def changed_fragments(base: str) -> List[str]:
    """Fragment files added or changed since the merge base with ``base``."""
    out = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=AM", f"{base}...HEAD", "--", "changes/"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.split()
    return [p for p in out if Path(p).name not in IGNORED]


def _version_tuple(version: str) -> Tuple[int, int, int]:
    if not VERSION_RE.match(version):
        raise ValueError(f"Version {version!r} is not MAJOR.MINOR.PATCH.")
    return tuple(int(x) for x in version.split("."))  # type: ignore[return-value]


def current_version(init: Path = INIT) -> str:
    """The ``__version__`` literal in ``init``."""
    m = VERSION_LINE_RE.search(init.read_text(encoding="utf-8"))
    if not m:
        raise ValueError(f"{init.name} has no '__version__ = \"X.Y.Z\"' line.")
    return m[1]


def build(
    version: str,
    date: str,
    changelog: Path = CHANGELOG,
    directory: Path = CHANGES,
    init: Path = INIT,
) -> int:
    """
    Writes the release section under '## Unreleased', deletes the fragments
    and sets ``__version__`` in ``init``. Returns the number of fragments.
    """
    old = current_version(init)
    if _version_tuple(version) <= _version_tuple(old):
        raise ValueError(f"Version {version} is not above the current {old}.")
    frags = fragments(directory)
    if not frags:
        raise ValueError("No fragments in changes/: nothing to release.")
    text = changelog.read_text(encoding="utf-8")
    marker = "## Unreleased\n"
    i = text.find(marker)
    if i < 0:
        raise ValueError(f"{changelog.name} has no '## Unreleased' heading.")
    j = text.find("\n## ", i + len(marker))
    j = len(text) if j < 0 else j + 1
    unreleased = text[i:j].rstrip() + "\n\n"
    text = text[:i] + unreleased + render(version, date, frags) + "\n" + text[j:]
    changelog.write_text(text, encoding="utf-8")
    init_text = init.read_text(encoding="utf-8")
    init.write_text(
        VERSION_LINE_RE.sub(f'__version__ = "{version}"', init_text, count=1),
        encoding="utf-8",
    )
    for f in frags:
        f.path.unlink()
    return len(frags)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("--base")
    check.add_argument("--title")
    release = sub.add_parser("build")
    release.add_argument("version")
    release.add_argument("--date", default=datetime.date.today().isoformat())
    args = parser.parse_args(argv)

    try:
        if args.command == "build":
            n = build(args.version, args.date)
            print(
                f"Wrote {args.version} from {n} fragment(s); fragments deleted; "
                f"__version__ set to {args.version}."
            )
            return 0
        frags = fragments()
        print(f"{len(frags)} fragment(s) valid.")
        if args.title is not None:
            required = needs_fragment(args.title)
            if required and args.base and not changed_fragments(args.base):
                print(
                    "This pull request needs a changelog fragment in changes/ "
                    "(see changes/README.md), or a title type that needs none: "
                    f"{', '.join(sorted(NO_FRAGMENT_TYPES))}."
                )
                return 1
    except ValueError as e:
        print(e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
