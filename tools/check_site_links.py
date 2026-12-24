"""
Fail on broken internal links in the built docs site.

`zensical build --strict` checks links between Markdown pages, but not links
inside snippet-included files (the README on the home page, the changelog),
links to files outside ``docs/`` (``../../grimoire_ai/...``), or absolute links
to the site itself (``https://baslinders.github.io/grimoire/roadmap/``, which
the README uses so its links work on GitHub too). This script reads the HTML
that the build wrote to ``site/`` and checks every relative link and every
link under ``SITE_URL``: the target page or file must exist, and so must the
``#anchor`` if one is given.

Usage (after ``zensical build``): python tools/check_site_links.py [site_dir]
"""

from __future__ import annotations

import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

SITE_URL = "https://baslinders.github.io/grimoire/"
_LOCAL = "http://site.invalid/"  # stand-in base for resolving relative links
_SITE_PATH = urlsplit(SITE_URL).path  # "/grimoire/"


class _Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[str] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if value is None:
                continue
            if name in ("id", "name"):
                self.ids.add(value)
            elif name == "href" and tag == "a":
                self.links.append(value)


def _target_file(site: Path, path: str) -> Path | None:
    """Map a site-relative URL path to the file the server would return."""
    candidate = site / unquote(path).lstrip("/")
    if candidate.is_dir():
        candidate = candidate / "index.html"
    return candidate if candidate.is_file() else None


def main() -> int:
    site = Path(sys.argv[1] if len(sys.argv) > 1 else "site").resolve()
    if not (site / "index.html").is_file():
        print(f"No built site at {site}; run `zensical build` first.")
        return 2

    pages: dict[Path, _Page] = {}

    def parse(file: Path) -> _Page:
        if file not in pages:
            parser = _Page()
            parser.feed(file.read_text(encoding="utf-8", errors="replace"))
            pages[file] = parser
        return pages[file]

    errors: list[str] = []
    for html in sorted(site.rglob("*.html")):
        page_url = _LOCAL + html.relative_to(site).as_posix()
        for original in parse(html).links:
            href = original
            if href.startswith(SITE_URL):
                href = _LOCAL + href[len(SITE_URL):]
            elif href.startswith(_SITE_PATH):  # root-relative, as in 404.html
                href = _LOCAL + href[len(_SITE_PATH):]
            resolved = urlsplit(urljoin(page_url, href))
            if f"{resolved.scheme}://{resolved.netloc}/" != _LOCAL:
                continue  # external link or mailto:, not ours to check
            target = _target_file(site, resolved.path)
            where = html.relative_to(site).as_posix()
            if target is None:
                errors.append(f"{where}: missing page or file: {original}")
                continue
            anchor = unquote(resolved.fragment)
            if anchor and target.suffix == ".html" and anchor not in parse(target).ids:
                errors.append(f"{where}: missing anchor: {original}")

    for error in errors:
        print(error)
    if errors:
        print(f"\n{len(errors)} broken link(s).")
        return 1
    print(f"Links OK ({len(pages)} pages).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
