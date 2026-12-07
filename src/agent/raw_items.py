"""A raw file's items: what developers drop in ``wiki/raw/``, tagged with where it
belongs.

    ---
    source: fraud operations review, Q3        (optional: who or what it comes from)
    ---
    ## KB [customer_management/cdss_us_sbs]
    - knowledge points, one per bullet
    ## KB [fraud, customer_management/cdss_us_sbs]
    - a point that bears on both
    ## Case CR-30412 [customer_management/cdss_us_sbs]
    the case review: what happened, the facts, the patterns

An item is a ``## KB`` or a ``## Case <id>`` heading and what follows it; its tags
- domains or domain/subdomain - in brackets. Text before the first heading, or a
file with no such heading, is one untagged note: the keeper files it where it
fits. The keeper accounts for every tagged item before it finishes: an edit in
its tagged area, or a reason to skip it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from agent.wiki import DOMAINS, frontmatter

__all__ = ["Item", "items", "describe"]

_HEAD = re.compile(r"^##\s+(KB|Case\s+(\S+?))\s*(?:\[([^\]]*)\])?\s*$", re.I | re.M)


@dataclass
class Item:
    n: int
    kind: str                       # kb | case | note
    tags: list[str] = field(default_factory=list)
    case_id: str | None = None
    text: str = ""

    def problems(self) -> list[str]:
        """Tags that name no domain."""
        return [t for t in self.tags if t.split("/")[0] not in DOMAINS]


def items(text: str) -> tuple[dict[str, str], list[Item]]:
    """A raw file's frontmatter and its items, in order."""
    meta, body = frontmatter(text)
    heads = list(_HEAD.finditer(body))
    out: list[Item] = []
    first = body[: heads[0].start()] if heads else body
    if first.strip():
        out.append(Item(1, "note", text=first.strip()))
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(body)
        tags = [t.strip().strip("/") for t in (m.group(3) or "").split(",") if t.strip()]
        out.append(Item(len(out) + 1, "case" if m.group(2) else "kb", tags, m.group(2),
                        body[m.end():end].strip()))
    return meta, out


def describe(item: Item) -> str:
    """One item as the keeper is told it."""
    what = f"case {item.case_id}" if item.kind == "case" else item.kind.upper() if item.kind == "kb" else "note"
    where = (f" - tagged {', '.join(item.tags)}" if item.tags else " - untagged: file it where it fits")
    bad = item.problems()
    warn = f" (not a domain: {', '.join(bad)} - file it where it fits)" if bad else ""
    return f"### Item {item.n}: {what}{where}{warn}\n\n{item.text}"


def handled(item: Item, edits: list[dict[str, Any]]) -> bool:
    """Whether the keeper's edits touch the item: a page in one of its tagged areas
    - for a case, its own case page, created or updated, wherever it went. An edit
    made for another item does not count for this one."""
    pages = {e["page"] for e in edits if "," not in e["page"] and e.get("item") in (None, item.n)}
    if item.kind == "case" and item.case_id:
        return any(p.split("/")[-2:-1] == ["cases"] and p.rsplit("/", 1)[-1].lower() == item.case_id.lower()
                   for p in pages)
    return any(p.startswith(f"domains/{t}/") for p in pages for t in item.tags if t not in item.problems())
