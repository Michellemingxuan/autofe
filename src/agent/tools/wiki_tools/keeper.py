"""The keeper's state for one raw file, and the checks every edit goes through."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from agent.points import next_id, parse, plain_bullets
from agent.wiki import CASE_SECTIONS, DOMAINS, _kind, frontmatter, pages, sections

__all__ = ["Keeper"]

_DOMAIN = re.compile(r"[a-z][a-z0-9_]{0,40}")
_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
_CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")     # a case page's name


def one_line(text: str) -> str:
    return " ".join(str(text).split())


def _case_problem(body: str) -> str | None:
    """Why a case's body lacks its sections - Key points, Findings, Patterns, in that
    order, each written, the patterns as bullets - or None."""
    have = [h for h in sections(body) if h in CASE_SECTIONS]
    if have != list(CASE_SECTIONS):
        return ("a case has three sections, in this order: "
                + ", ".join(f"## {h}" for h in CASE_SECTIONS) + f" (it has: {', '.join(have) or 'none'})")
    empty = [h for h in CASE_SECTIONS if not sections(body)[h]]
    if empty:
        return f"write its {', '.join(empty)}"
    if not re.search(r"^\s*[-*]\s+\S", sections(body)["Patterns"], re.M):
        return "write its Patterns as bullets: * **<a short name>** - how it shows in the domain"
    return None


class Keeper:
    """One raw file's work on the wiki: where the wiki is, what was changed, and the
    commit message once the keeper finishes."""

    def __init__(self, root: Path, raw_name: str):
        self.root, self.raw_name = Path(root), raw_name
        self.edits: list[dict[str, str]] = []
        self.message: str | None = None
        self.items: list[Any] = []           # the raw file's tagged items (agent.raw_items)
        self.skipped: dict[int, str] = {}    # items left out, and why
        self.item: int | None = None         # the raw item the edit under way folds in
        # A consolidation (agent.wiki_ingest.consolidate): the subdomain whose topic
        # pages and index alone it may change - its cases are what it reads.
        self.only: str | None = None

    def path(self, pid: str) -> Path:
        return self.root / f"{pid}.md"

    def editable(self, page: str) -> tuple[str, str | None]:
        """The page's id, and why the keeper may not write it (None when it may)."""
        pid = str(page).strip().strip("/").removesuffix(".md")
        parts = tuple(pid.split("/"))
        kind = _kind(parts) if parts and parts[0] == "domains" else None
        if kind is None:
            return pid, (f"{pid!r} is not a domain page: domains/<domain>/index or <page>, "
                         "domains/<domain>/<subdomain>/index or <page>, or "
                         "domains/<domain>/<subdomain>/cases/<case id>")
        if parts[1] not in DOMAINS:
            return pid, (f"{pid!r}: the domains are {', '.join(DOMAINS)} - file it in a "
                         "subdomain of the one it belongs to")
        if kind[0] == "cases_summary":
            return pid, f"{pid} is made from the subdomain's cases - edit the cases instead"
        if len(parts) > 3 and not _DOMAIN.fullmatch(parts[2]):
            return pid, f"{pid!r}: use a snake_case name for the subdomain"
        if kind[0] == "case":
            if not _CASE_ID.fullmatch(parts[-1]):
                return pid, (f"{pid!r}: a case page is named by its case id - the reviewed customer "
                             "or account, e.g. domains/customer_management/cdss_us_sbs/cases/CR-20931")
        elif not _NAME.fullmatch(parts[-1]):
            return pid, f"{pid!r}: use snake_case names"
        if self.only and (kind[0] not in ("page", "subdomain") or kind[1] != self.only):
            return pid, (f"{pid}: this consolidation changes the topic pages and the index of "
                         f"{self.only} only - its cases are what it reads")
        return pid, None

    def case_elsewhere(self, pid: str, but: str = "") -> str | None:
        """The page another domain has for this case id, if any - a case has one page."""
        name = pid.rsplit("/", 1)[-1].lower()
        return next((p.id for p in pages(self.root).values() if p.kind == "case"
                     and p.id not in (pid, but) and p.case_id.lower() == name), None)

    def existing(self, page: str) -> tuple[str, str | None, str]:
        """An editable page that exists: its id, why not, and its text."""
        pid, problem = self.editable(page)
        if not problem and not self.path(pid).exists():
            problem = f"no page {pid} - create_page makes one"
        return pid, problem, ("" if problem else self.path(pid).read_text())

    def record(self, op: str, pid: str, note: str = "") -> None:
        self.edits.append({"op": op, "page": pid, **({"note": note} if note else {}),
                           **({"item": self.item} if self.item else {})})

    def on(self, item: int, call: Any) -> dict[str, Any]:
        """Run one edit for a raw item - its number, as listed; 0 for an edit of the
        keeper's own (a link, tidying) - so the edits it records name their item."""
        known = [i.n for i in self.items]
        if item and known and item not in known:
            return {"ok": False, "error": f"no item {item} - the items are {', '.join(map(str, known))}; "
                                          "0 for an edit of your own"}
        self.item = item or None
        try:
            return call()
        finally:
            self.item = None

    def new_point_id(self) -> str:
        return next_id(self.root)

    def save(self, pid: str, text: str, op: str, note: str = "",
             points_ok: bool = False) -> dict[str, Any]:
        """Write a page, if it keeps its title and body - and a case, its three sections.
        Its points change only through the point tools (``points_ok``), so their ids and
        counts are the harness's."""
        meta, body = frontmatter(text)
        if not meta.get("title") or not body.strip():
            return {"ok": False, "error": f"{pid} would lose its title or its body - not saved"}
        kind = _kind(tuple(pid.split("/")))[0]
        if kind == "case" and (problem := _case_problem(body)):
            return {"ok": False, "error": f"{pid}: {problem} - not saved"}
        if not points_ok:
            old = self.path(pid).read_text() if self.path(pid).exists() else ""
            was = {p.id: (p.text, p.helpful, p.harmful) for p in parse(pid, kind, None, frontmatter(old)[1])}
            now = {p.id: (p.text, p.helpful, p.harmful) for p in parse(pid, kind, None, body)}
            if was != now:
                changed = sorted(set(was) ^ set(now) | {i for i in was if i in now and was[i] != now[i]})
                return {"ok": False, "error": (
                    f"this edit changes the points {', '.join(changed)} of {pid} - points change "
                    "only through add_point, update_point, merge_points and remove_point")}
            if (plain := plain_bullets(pid, kind, body)):
                return {"ok": False, "error": (
                    f"a bullet on {pid} is a knowledge point: add it with add_point (with its "
                    f"section) - not as text: \"{plain[0][:120]}\"")}
        path = self.path(pid)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.rstrip() + "\n")
        self.record(op, pid, note)
        return {"ok": True, "page": pid, op: True}
