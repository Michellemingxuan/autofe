"""Knowledge points as deltas (agent.points): add one, update one, merge some into
one, remove one, move some to another page. The harness gives the ids and keeps the
counts; a point like one already in its area is refused, so the keeper updates that
one instead. A page grown past LONG_POINTS points or LONG_CHARS characters is said
to be long, for the keeper to split it."""

from __future__ import annotations

from typing import Any

from agent.points import Point, holds_points, parse, points, render, replace, similar
from agent.tools.wiki_tools.keeper import Keeper, one_line
from agent.wiki import _kind, frontmatter

__all__ = ["add_point", "update_point", "merge_points", "remove_point", "move_points", "too_long",
           "LONG_POINTS", "LONG_CHARS"]

LONG_POINTS = 30             # a page with more points than this is long: split it
LONG_CHARS = 8_000           # likewise its length - well under what one read returns


def _area(pid: str) -> str:
    kind = _kind(tuple(pid.split("/")))
    return kind[1] if kind else ""


def _like(keeper: Keeper, text: str, area: str, but: set[str] = frozenset()) -> Point | None:
    """A point of the same area that says what `text` says."""
    same = [p for p in points(keeper.root).values() if p.id not in but and p.area
            and (p.area == area or within_area(p.area, area))]
    return similar(text, same)


def within_area(a: str, b: str) -> bool:
    """Whether two areas overlap: one is the other, or holds it."""
    return a == b or a.startswith(f"{b}/") or b.startswith(f"{a}/")


def too_long(pid: str, text: str) -> str:
    """Why a page is long enough to split, or ''."""
    kind = _kind(tuple(pid.split("/")))[0]
    body = frontmatter(text)[1]
    n = len(parse(pid, kind, None, body))
    if n <= LONG_POINTS and len(body) <= LONG_CHARS:
        return ""
    return (f"{pid} is long ({n} points, {len(body):,} characters; split past {LONG_POINTS} "
            f"points or {LONG_CHARS:,}) - split it by concept: create_page a subpage, "
            f"move_points to it, link it")


def _insert(current: str, section: str, bullet: str) -> str:
    """A page with a bullet added at the end of a section (made if missing), or of the body."""
    # The frontmatter as written, and the body after it - split exactly, not by length
    # (frontmatter() strips the body).
    end = current.find("\n---", 3) if current.startswith("---") else -1
    cut = current.find("\n", end + 1) + 1 if end >= 0 else 0
    head, body = current[:cut], current[cut:]
    if section:
        lines = body.rstrip("\n").splitlines()
        at = next((i for i, line in enumerate(lines) if line.strip() == f"## {section}"), None)
        if at is None:
            body = body.rstrip() + f"\n\n## {section}\n\n{bullet}\n"
        else:
            end = next((i for i in range(at + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
            while end > at + 1 and not lines[end - 1].strip():
                end -= 1
            lines[end:end] = ([""] if end == at + 1 else []) + bullet.splitlines()
            body = "\n".join(lines) + "\n"
    else:
        body = body.rstrip() + f"\n\n{bullet}\n"
    return head + body


def add_point(keeper: Keeper, page: str, text: str, section: str = "") -> dict[str, Any]:
    pid, problem, current = keeper.existing(page)
    if problem:
        return {"ok": False, "error": problem}
    kind = _kind(tuple(pid.split("/")))[0]
    if not holds_points(kind, pid):
        return {"ok": False, "error": f"{pid} is an index: points go on its subpages"}
    text = one_line(text).removeprefix("- ").removeprefix("* ")
    if not text:
        return {"ok": False, "error": "nothing to add"}
    if kind == "case" and section not in ("Key points", "Patterns"):
        return {"ok": False, "error": "a case's points go in its Key points or its Patterns "
                                      "- its Findings are facts, edited as passages"}
    if (twin := _like(keeper, text, _area(pid))):
        return {"ok": False, "error": f"{twin.id} on {twin.page} says this already: "
                                      f"\"{twin.text[:160]}\" - update_point it, or say what is new",
                "like": twin.id}
    new = keeper.new_point_id()
    text_ = _insert(current, section, render(Point(new, pid, None, section, text)))
    out = keeper.save(pid, text_, "point_added", new, points_ok=True)
    if out.get("ok") and (long := too_long(pid, text_)):
        out["long"] = long
    return {**out, "point": new} if out.get("ok") else out


def _find(keeper: Keeper, point: str) -> tuple[Point | None, str | None]:
    found = points(keeper.root).get(point.strip())
    if found is None:
        return None, f"no point {point!r} - wiki_read a page to see its points' ids"
    _, problem = keeper.editable(found.page)
    return (None, problem) if problem else (found, None)


def update_point(keeper: Keeper, point: str, text: str) -> dict[str, Any]:
    found, problem = _find(keeper, point)
    if problem:
        return {"ok": False, "error": problem}
    text = one_line(text).removeprefix("- ").removeprefix("* ")
    if not text:
        return {"ok": False, "error": "to take a point out, use remove_point"}
    if (twin := _like(keeper, text, found.area or "", but={found.id})):
        return {"ok": False, "error": f"{twin.id} on {twin.page} says this already - merge_points "
                                      "them instead", "like": twin.id}
    found.text = text
    path = keeper.path(found.page)
    out = keeper.save(found.page, replace(path.read_text(), found.id, render(found)),
                      "point_updated", found.id, points_ok=True)
    return {**out, "point": found.id} if out.get("ok") else out


def merge_points(keeper: Keeper, into: str, points_: list[str], text: str = "") -> dict[str, Any]:
    """Points that say one thing, made one: `into` keeps its id, takes the others'
    counts and, if given, a new text; the others go."""
    keep, problem = _find(keeper, into)
    if problem:
        return {"ok": False, "error": problem}
    others = []
    for pid in points_:
        if pid.strip() == keep.id:
            continue
        other, problem = _find(keeper, pid)
        if problem:
            return {"ok": False, "error": problem}
        others.append(other)
    if not others:
        return {"ok": False, "error": "name the points to merge into it"}
    keep.helpful += sum(o.helpful for o in others)
    keep.harmful += sum(o.harmful for o in others)
    if text.strip():
        keep.text = one_line(text)
    texts = {keep.page: keeper.path(keep.page).read_text()}
    for o in others:
        texts.setdefault(o.page, keeper.path(o.page).read_text())
        texts[o.page] = replace(texts[o.page], o.id, "")
    texts[keep.page] = replace(texts[keep.page], keep.id, render(keep))
    for page, text_ in texts.items():
        out = keeper.save(page, text_, "points_merged", f"{', '.join(o.id for o in others)} "
                                                        f"into {keep.id}", points_ok=True)
        if not out.get("ok"):
            return out
    return {"ok": True, "point": keep.id, "merged": [o.id for o in others],
            "helpful": keep.helpful, "harmful": keep.harmful}


def remove_point(keeper: Keeper, point: str, reason: str) -> dict[str, Any]:
    found, problem = _find(keeper, point)
    if problem:
        return {"ok": False, "error": problem}
    out = keeper.save(found.page, replace(keeper.path(found.page).read_text(), found.id, ""),
                      "point_removed", f"{found.id}: {one_line(reason)}", points_ok=True)
    return {**out, "point": found.id} if out.get("ok") else out


def move_points(keeper: Keeper, points_: list[str], page: str, section: str = "") -> dict[str, Any]:
    """Points moved to another page as they are - ids, texts and counts kept: to split
    a long page, or to file a point where it belongs."""
    pid, problem, current = keeper.existing(page)
    if problem:
        return {"ok": False, "error": problem}
    kind = _kind(tuple(pid.split("/")))[0]
    if not holds_points(kind, pid):
        return {"ok": False, "error": f"{pid} is an index: points go on its subpages"}
    if kind == "case" and section not in ("Key points", "Patterns"):
        return {"ok": False, "error": "a case's points go in its Key points or its Patterns"}
    moving = []
    for name in dict.fromkeys(p.strip() for p in points_):
        found, problem = _find(keeper, name)
        if problem:
            return {"ok": False, "error": problem}
        if found.page == pid:
            return {"ok": False, "error": f"{found.id} is on {pid} already"}
        if (twin := _like(keeper, found.text, _area(pid), but={found.id})) and twin.page != found.page:
            return {"ok": False, "error": f"{twin.id} on {twin.page} says what {found.id} says - "
                                          "merge_points them instead", "like": twin.id}
        moving.append(found)
    if not moving:
        return {"ok": False, "error": "name the points to move"}
    texts = {pid: current}
    for p in moving:
        texts.setdefault(p.page, keeper.path(p.page).read_text())
        texts[p.page] = replace(texts[p.page], p.id, "")
        p.section = section
        texts[pid] = _insert(texts[pid], section, render(p))
    # Every page checked before any is written: a refusal leaves no point on two pages.
    for page_, text_ in texts.items():
        if not frontmatter(text_)[1].strip():
            return {"ok": False, "error": f"{page_} would be left empty - move its points and "
                                          "delete_page it, or keep some there"}
    ids = ", ".join(p.id for p in moving)
    for page_, text_ in [(pid, texts.pop(pid)), *texts.items()]:
        out = keeper.save(page_, text_, "points_moved", f"{ids} to {pid}", points_ok=True)
        if not out.get("ok"):
            return out
    return {"ok": True, "page": pid, "moved": [p.id for p in moving]}

