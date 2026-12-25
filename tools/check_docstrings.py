"""
Fail on docstrings the API docs cannot parse cleanly.

`zensical build --strict` catches broken links and cross-references, but not
griffe's docstring warnings (a documented parameter missing from the
signature, a parameter without a type annotation, bad indentation). This
script parses every docstring in ``grimoire_ai`` the way the docs build does
and exits non-zero if any of them warns.

Usage: python tools/check_docstrings.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import griffe

ROOT = Path(__file__).resolve().parent.parent


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _parse_all(obj: griffe.Object, seen: set[str]) -> None:
    if obj.path in seen:
        return
    seen.add(obj.path)
    if obj.docstring is not None:
        obj.docstring.parsed  # parsing is lazy; this triggers the warnings
    for member in obj.members.values():
        if not member.is_alias:
            _parse_all(member, seen)


def main() -> int:
    handler = _Collect()
    logging.getLogger("griffe").addHandler(handler)

    package = griffe.load(
        "grimoire_ai",
        search_paths=[str(ROOT)],
        docstring_parser="google",
    )
    _parse_all(package, set())

    for message in handler.messages:
        print(message)
    if handler.messages:
        print(f"\n{len(handler.messages)} docstring warning(s).")
        return 1
    print("Docstrings OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
