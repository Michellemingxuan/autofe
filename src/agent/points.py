"""Knowledge points: the wiki's knowledge as itemised bullets, as in ACE's playbook.

A point is one bullet of a page, with an id the harness gives it and two counts
the evaluations keep - how often a feature drawn from it held up (helpful) and
how often one failed (harmful):

    - [kp-0042] (+2/-1) **Revolving pay-rate collapse** - a sudden, severe fall in
      the revolving payment rate: a cliff, not a slope.

Continuation lines are indented two spaces; a new point shows no counts until it
has some. Points live on a domain's or a subdomain's pages, in a case's Key
points and Patterns (its Findings are facts, not points) and on a model's
``experiments/<model>/lessons`` page. Index pages are navigation and hold none.

Updates are deltas, merged by code, not rewritten by a model: a point is added -
refused when one like it is in the same area already (grow-and-refine) - updated,
merged into another (their counts summed) or removed; an evaluation adds to its
counts. Ideas cite the points they draw on, so the counts follow the features.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

__all__ = ["Point", "POINT", "holds_points", "parse", "render", "points", "next_id",
           "similar", "to_points", "count", "SIMILAR", "plain_bullets", "replace", "span"]

POINT = re.compile(r"^- \[(kp-\d{4,})\](?: \(\+(\d+)/-(\d+)\))? (.*)$")
_BULLET = re.compile(r"^(?:[-*]|\d+[.)])\s+(?!\[kp-)(.*)$")
_WORD = re.compile(r"[a-z0-9]+")
SIMILAR = 0.6                   # word overlap (Jaccard) at which two points say the same
_CASE_SECTIONS = ("Key points", "Patterns")


@dataclass
class Point:
    id: str
    page: str                   # the page's id
    area: str | None            # its domain or subdomain; an experiment page's model
    section: str                # the ## heading it sits under, "" before any
    text: str                   # one line: continuation lines joined
    helpful: int = 0
    harmful: int = 0

    def entry(self) -> dict[str, Any]:
        return {"id": self.id, "page": self.page, "area": self.area, "section": self.section,
                "text": self.text, "helpful": self.helpful, "harmful": self.harmful}


def holds_points(kind: str, page_id: str = "") -> bool:
    """Whether a page of this kind holds points: subpages, cases, a model's lessons."""
    return kind in ("page", "case") or (kind == "experiment" and page_id.endswith("/lessons"))


def _point_section(kind: str, section: str) -> bool:
    return kind != "case" or section in _CASE_SECTIONS


def render(p: Point, width: int = 88) -> str:
    """A point as its bullet, wrapped with two-space continuation lines."""
    head = f"- [{p.id}]" + (f" (+{p.helpful}/-{p.harmful})" if p.helpful or p.harmful else "")
    lines, line = [], head
    for word in p.text.split():
        if len(line) + 1 + len(word) > width and line.strip() not in (head.strip(),):
            lines.append(line)
            line = "  " + word
        else:
            line += " " + word
    return "\n".join([*lines, line])


def parse(page_id: str, kind: str, area: str | None, body: str) -> list[Point]:
    """The points of a page's body, in order."""
    out, section, current = [], "", None
    for line in body.splitlines():
        if line.startswith("## "):
            section, current = line[3:].strip(), None
            continue
        m = POINT.match(line)
        if m:
            current = Point(m.group(1), page_id, area, section, m.group(4).strip(),
                            int(m.group(2) or 0), int(m.group(3) or 0))
            out.append(current)
        elif current is not None and line.startswith("  ") and line.strip():
            current.text += " " + line.strip()
        else:
            current = None
    return out if holds_points(kind, page_id) else []


def points(root: Path, all_pages: dict[str, Any] | None = None) -> dict[str, Point]:
    """Every point of the wiki, by id."""
    from agent.wiki import pages

    out: dict[str, Point] = {}
    for page in (all_pages or pages(root)).values():
        for p in parse(page.id, page.kind, page.domain, page.body):
            out[p.id] = p
    return out


def next_id(root: Path, taken: Iterable[str] = ()) -> str:
    """The next free point id - past every id in the wiki, and in `taken`."""
    ids = [*points(root), *taken]
    n = max((int(i.split("-")[1]) for i in ids), default=0)
    return f"kp-{n + 1:04d}"


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2}


def similar(text: str, others: Iterable[Point], at: float = SIMILAR) -> Point | None:
    """The point among `others` that says what `text` says, if one does."""
    mine = _words(text)
    best, score = None, 0.0
    for p in others:
        theirs = _words(p.text)
        if mine and theirs:
            s = len(mine & theirs) / len(mine | theirs)
            if s > score:
                best, score = p, s
    return best if score >= at else None


def plain_bullets(page_id: str, kind: str, body: str) -> list[str]:
    """Bullets of a page that should be points and are not: in its point sections."""
    out, section = [], ""
    if not holds_points(kind, page_id):
        return out
    for line in body.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        elif (m := _BULLET.match(line)) and _point_section(kind, section):
            out.append(m.group(1).strip())
    return out


def to_points(page_id: str, kind: str, body: str, start: int) -> tuple[str, list[str]]:
    """A body with its plain bullets made points, from id ``kp-<start>`` on - in the
    sections that hold points; continuation lines kept. Returns it and the new ids."""
    out, new, section, n = [], [], "", start
    lines = body.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("## "):
            section = line[3:].strip()
        m = _BULLET.match(line)
        if m and holds_points(kind, page_id) and _point_section(kind, section):
            text, i = m.group(1).strip(), i + 1
            while i < len(lines) and lines[i].startswith((" ", "\t")) and lines[i].strip() \
                    and not _BULLET.match(lines[i].strip()):
                text += " " + lines[i].strip()
                i += 1
            pid = f"kp-{n:04d}"
            n += 1
            new.append(pid)
            out.append(render(Point(pid, page_id, None, section, text)))
            continue
        out.append(line)
        i += 1
    return "\n".join(out), new


def count(root: Path, deltas: dict[str, tuple[int, int]]) -> dict[str, tuple[int, int]]:
    """Add to points' counts - ``{id: (helpful, harmful)}`` - in their pages; the
    counts after, of the points found."""
    from agent.wiki import frontmatter

    found = points(root)
    done: dict[str, tuple[int, int]] = {}
    by_page: dict[str, list[str]] = {}
    for pid in deltas:
        if pid in found:
            by_page.setdefault(found[pid].page, []).append(pid)
    for page, ids in by_page.items():
        path = root / f"{page}.md"
        text = path.read_text()
        for pid in ids:
            p = found[pid]
            p.helpful += deltas[pid][0]
            p.harmful += deltas[pid][1]
            text = replace(text, pid, render(p))
            done[pid] = (p.helpful, p.harmful)
        path.write_text(text)
    return done


def span(text: str, pid: str) -> tuple[int, int] | None:
    """Where a point's bullet - its continuation lines too - is in a page's text."""
    m = re.search(rf"^- \[{re.escape(pid)}\][^\n]*(?:\n  [^\n]*\S[^\n]*)*", text, re.M)
    return (m.start(), m.end()) if m else None


def replace(text: str, pid: str, new: str) -> str:
    """A page's text with one point's bullet replaced - by "" to remove it."""
    where = span(text, pid)
    if where is None:
        return text
    a, b = where
    if not new and b < len(text) and text[b] == "\n":
        b += 1
    return text[:a] + new + text[b:]
