"""The theme pool: directions to start from when the user gives none.

Once the task is described, one model call reads what the agent will read - the
task description and context, the column descriptions, the sources and the
scopes, and what the wiki knows (its home area's pages and points, the other
domains' pages in a line each) - and lists short themes worth a direction each:
behaviours, risk mechanisms, data that could carry them. The pool is kept in
``<agent.run_dir>/themes.json`` with a fingerprint of that context, and made
again only when the context changes.

The reviewed cases give themes too: each pattern a case page of the wiki names
under **Patterns** (agent.wiki) is a theme. They are read from the wiki as it is,
so a new case is in the pool at once, and each keeps the case it came from.

The made themes are examples: the form shows them to say what a direction can
be. A run started with no direction and no cases is an auto-discovery (an open
exploration); what it draws depends on the mode (agent.modes), from the reviewed
cases of the use case's subdomain (agent.wiki.case_domain):

    model      the points of what the cases teach together (their cases summary)
               and each case's patterns - and, while those are few (under
               POOL_SIZE), the made themes too
    no model   the cases' patterns - a case at random each round

A run from chosen cases (no model) draws their patterns only. The pool is the
agent's tool: each round it draws a theme (``draw_theme``) - one the fewest runs
have explored, an unexplored one first; the wiki's before a made theme, then at
random among equals - and builds that round's ideas around it, reading the page
it came from. A run walks across the pool round by
round, and successive runs walk on from where the earlier ones stopped.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agent.workspace import Workspace

__all__ = ["OPEN", "POOL_SIZE", "case_list", "case_themes", "summary_points", "area_case_themes", "wiki_digest", "context_of", "draw_theme", "generate", "pick",
           "pool", "save"]

POOL_SIZE = 10
WIKI_CHARS = 12_000                     # the wiki's share of what the themes read
OPEN = "Open exploration"                 # the direction of a run the user left empty


class Themes(BaseModel):
    themes: list[str] = Field(description=f"{POOL_SIZE} distinct themes, each 3 to 10 words")


def _path(ws: Workspace) -> Path:
    return Path(ws.cfg.agent.run_dir) / "themes.json"


def context_of(ws: Workspace, limit: int = 6000) -> str:
    """What the themes are drawn from - the task as the agent sees it."""
    d = ws.cfg.discovery
    columns = "; ".join(f"{c}: {ws.descriptions.get(c, '')}"[:90] for c in ws.base_features)
    parts = [f"Task: {d.task_description.strip()}",
             f"Context:\n{ws.task_context.strip()[:limit]}",
             f"Model columns ({len(ws.base_features)}): {columns[:limit]}",
             "Additional sources: " + (", ".join(
                 f"{s.name} ({', '.join(list(s.columns)[:12])})" for s in ws.sources().values())
                 or "none"),
             "Scopes data may be requested from: " + (", ".join(ws.scopes) or "none")]
    if known := wiki_digest(ws, WIKI_CHARS):
        parts.append(f"What the wiki knows:\n{known}")
    return "\n\n".join(parts)


def wiki_digest(ws: Workspace, limit: int = 12_000) -> str:
    """The wiki as the themes read it: every page under the use case's domain and
    subdomain (agent.wiki.case_domain, else its home) - the domain's and the
    subdomain's overviews, their topic pages with their points, what the cases
    teach together, and the reviewed cases' key points and patterns - then the
    other areas' pages in a line each. With more cases than fit, the cases summary
    and a sample of the cases, drawn at random but fixed while the cases stay the
    same. No ids or counts: they change with every evaluation, and the pool is made
    again only when what it reads changes."""
    from agent import wiki

    try:
        found = wiki.pages(wiki.WIKI_DIR)
    except OSError:
        return ""
    area = wiki.case_domain(ws.cfg) or ""
    top = area.split("/")[0]
    mine = lambda p: bool(area) and (wiki.within(p, area) or p.domain == top)   # noqa: E731
    near, cases, far = [], [], []
    for p in sorted(found.values(), key=lambda p: p.id):
        if p.kind in ("cognitive", "experiment"):
            continue
        if not mine(p):
            if p.kind not in ("case", "domain", "subdomain"):
                far.append(f"* {p.title} ({p.domain}): {p.summary}")
        elif p.kind == "case":
            if wiki.patterns(p):
                cases.append(p)
        else:
            near.append(_page_digest(p))
    text = "\n".join(near)[: limit // 2]
    if cases:
        budget = max(0, limit - len(text)) * 3 // 4
        written = [_case_digest(p) for p in cases]
        if sum(len(c) + 1 for c in written) > budget:
            # Too many to read: a sample, fixed by the cases there are (the summary is above).
            seed = hashlib.sha256(",".join(p.id for p in cases).encode()).hexdigest()
            order = random.Random(seed).sample(range(len(written)), len(written))
            kept, used = [], 0
            for i in order:
                if used + len(written[i]) + 1 > budget:
                    break
                kept.append(i)
                used += len(written[i]) + 1
            text += (f"\n\nReviewed cases ({len(kept)} of {len(cases)}, at random):\n"
                     + "\n".join(written[i] for i in sorted(kept)))
        else:
            text += "\n\nReviewed cases:\n" + "\n".join(written)
    rest = "\n".join(far)[:max(0, limit - len(text)) // 2]
    return (text + ("\n\nOther areas, to borrow from:\n" + rest if rest else "")).strip()


def _page_digest(page: Any) -> str:
    """A page in a few lines: its title, area and summary, and its bullet points."""
    import re

    bullets = [re.sub(r"^\s*[-*] (\[kp-\d+\] (\(\+\d+/-\d+\) )?)?", "* ", ln).replace("**", "")
               for ln in page.body.splitlines() if re.match(r"^\s*[-*] ", ln)]
    return f"{page.title} ({page.domain}): {page.summary}" + "".join(f"\n  {b.strip()}" for b in bullets[:20])


def _case_digest(page: Any) -> str:
    """A reviewed case in a few lines: its key points and its patterns - not its
    findings, nor its id."""
    from agent import wiki

    key = " ".join(wiki.sections(page.body).get("Key points", "").split())[:400]
    named = "; ".join(i["pattern"][:200] for i in wiki.patterns(page))
    return f"* {page.title}: {key}" + (f"\n  Patterns: {named}" if named else "")


def _fingerprint(ws: Workspace) -> str:
    return hashlib.sha256(context_of(ws).encode()).hexdigest()[:16]


def case_themes(ws: Workspace, cases: list[str] | None = None) -> list[dict[str, str]]:
    """The patterns of the wiki's cases this model may read - of a run's chosen
    cases, when it has them: theme, pattern, case."""
    from agent import wiki

    try:
        found = wiki.pages(wiki.WIKI_DIR)
        access = wiki.access_for(ws.cfg, cases, wiki.WIKI_DIR)
    except (OSError, ValueError):
        return []
    chosen = access.cases
    out: dict[str, dict[str, str]] = {}
    for page in found.values():
        if page.kind == "case" and access.refusal(page) is None \
                and (chosen is None or (page.case_id or "").lower() in chosen):
            for item in wiki.patterns(page):
                out.setdefault(item["theme"].lower(), item)
    return list(out.values())


def case_list(area: str | None = None) -> list[dict[str, Any]]:
    """The wiki's reviewed cases a run can be drawn from - those with patterns, within
    ``area`` (agent.wiki.case_domain) when one is set - by area: each with its id,
    title, summary and the themes of its patterns."""
    from agent import wiki

    try:
        found = wiki.pages(wiki.WIKI_DIR)
    except OSError:
        return []
    out = [{"case_id": p.case_id, "page": p.id, "area": p.domain, "title": p.title,
            "summary": p.summary, "patterns": [i["theme"] for i in wiki.patterns(p)]}
           for p in found.values() if p.kind == "case" and p.case_id and wiki.in_domain(p.domain, area)]
    return sorted((c for c in out if c["patterns"]), key=lambda c: (c["area"], c["case_id"]))


def summary_points(ws: Workspace) -> list[dict[str, str]]:
    """The points of what the subdomain's reviewed cases teach together - each bullet
    of its cases summary: theme (its bold name, or its first words), pattern (the
    point) and page."""
    import re

    from agent import wiki

    area = wiki.case_domain(ws.cfg)
    try:
        page = wiki.pages(wiki.WIKI_DIR).get(f"domains/{area}/cases/summary") if area else None
    except OSError:
        return []
    if page is None:
        return []
    out = []
    for item in re.split(r"^\s*[-*]\s+", page.body, flags=re.M)[1:]:
        item = " ".join(item.split()).split(" # ")[0]
        item = re.sub(r"^\[kp-\d+\](?: \(\+\d+/-\d+\))? ", "", item)
        if not item:
            continue
        named = re.match(r"\*\*(.+?)\*\*", item)
        name = named.group(1) if named else re.split(r"(?<=[.!?])\s", item)[0]
        name = " ".join(name.split()[:10]).strip(" .:-")
        out.append({"theme": name, "pattern": item.replace("**", ""), "page": page.id})
    return out


def area_case_themes(ws: Workspace) -> list[dict[str, str]]:
    """The patterns of every reviewed case of the use case's subdomain."""
    from agent import wiki

    area = wiki.case_domain(ws.cfg)
    try:
        ids = [p.case_id for p in wiki.cases_of(area)] if area else []
    except OSError:
        return []
    return case_themes(ws, ids) if ids else []


def pool(ws: Workspace, chosen: list[str] | None = None) -> dict[str, Any]:
    """The pool an auto-discovery draws from, by the mode (see above) - each theme with
    how many runs explored it - and the made themes, the form's examples, with
    whether the task or the wiki has changed since they were made (``stale``). A run
    from chosen cases draws their patterns only."""
    path = _path(ws)
    saved = json.loads(path.read_text()) if path.exists() else {}
    made = saved.get("themes", [])
    runs = explored(ws)
    if chosen:
        found = case_themes(ws, chosen)
    elif ws.mode.screened:
        found = summary_points(ws) + area_case_themes(ws)
    else:
        found = area_case_themes(ws)
    seen: dict[str, dict[str, Any]] = {}
    for item in found:
        seen.setdefault(item["theme"].lower(), item)
    if not chosen and ws.mode.screened and len(seen) < POOL_SIZE:   # few cases: the made themes too
        for theme in made:
            seen.setdefault(theme.lower(), {"theme": theme})
    themes = [{**item, "runs": runs.get(key, 0)} for key, item in seen.items()]
    ready = bool(ws.cfg.discovery.task_description.strip())
    return {"themes": themes, "examples": made, "made": saved.get("made"),
            "stale": ready and saved.get("fingerprint") != _fingerprint(ws),
            "ready": ready}


def explored(ws: Workspace) -> dict[str, int]:
    """Runs per theme: the explorations that drew it, and the runs whose direction
    the user wrote as it."""
    from agent.memory import _direction, _runs

    out: dict[str, int] = {}
    for folder in _runs(ws):
        said = _direction(folder).strip().lower()
        seen = set() if said.startswith(("cases: ", "cases of ")) else {said} - {"", OPEN.lower()}
        events = folder / "events.jsonl"
        if events.exists():
            seen |= {json.loads(line)["theme"].strip().lower()
                     for line in open(events) if '"theme_drawn"' in line}
        for theme in seen:
            out[theme] = out.get(theme, 0) + 1
    return out


def save(ws: Workspace, themes: list[str]) -> list[str]:
    clean = list(dict.fromkeys(t.strip().rstrip(".") for t in themes if t and t.strip()))
    path = _path(ws)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"themes": clean, "fingerprint": _fingerprint(ws),
                                "made": round(time.time(), 3)}, indent=2))
    return clean


def generate(ws: Workspace) -> list[str]:
    """Ask the model for the themes, and save them."""
    from agents import Agent

    from agent.agent import FirstAnswer
    from agent.llm import build_model, model_settings

    agent = Agent(
        name="themes",
        instructions=(
            "You plan feature discovery for a credit-risk use case. From the task below - and "
            "what the wiki knows of its domain and subdomain, if given (its pages, and its "
            "reviewed cases' key points and patterns), as inspiration rather than a boundary: "
            "build on its mechanisms, signals and the patterns the cases show, and give at "
            "least half the themes to what it does not cover yet - list "
            f"{POOL_SIZE} distinct themes, each a starting direction for one discovery run: "
            "a customer behaviour, a risk mechanism, or a kind of data that could reveal "
            "default risk the model may miss. Each theme is 3 to 10 plain words, specific "
            "to this task - not a feature formula. Cover different behaviours, horizons "
            "and data: the model columns, the additional sources, the scopes data may be "
            "requested from, and data beyond them. No two themes may say the same thing."),
        model=build_model(ws.cfg.agent.llm, log_dir=Path(ws.cfg.agent.run_dir) / "llm_logs"),
        model_settings=model_settings(ws.cfg.agent.llm),
        output_type=FirstAnswer(Themes))
    from agent.llm_trace import TraceHooks, store_for

    hooks = TraceHooks(store_for(ws.cfg), f"themes_{time.strftime('%Y%m%d_%H%M%S')}", "themes",
                       kind="themes")
    from agent.llm import run_sync

    result = run_sync(agent, context_of(ws), max_turns=2, hooks=hooks)
    return save(ws, result.final_output.themes)


def pick(ws: Workspace, rng: random.Random | None = None,
         skip: set[str] | frozenset[str] = frozenset(),
         chosen: list[str] | None = None) -> dict[str, Any] | None:
    """A theme the fewest runs explored - the wiki's (a case's pattern, a summary's
    point) before a made theme, at random among equals - and not in `skip`; None
    when none is left. From `chosen` cases' patterns only, when given."""
    themes = [t for t in pool(ws, chosen)["themes"] if t["theme"] not in skip]
    if not themes:
        return None
    least = min(t["runs"] for t in themes)
    first = [t for t in themes if t["runs"] == least]
    first = [t for t in first if t.get("case") or t.get("page")] or first
    return (rng or random).choice(first)


def draw_theme(session: Any) -> dict[str, Any]:
    """An exploration's theme for its next round of ideas - the agent's tool."""
    if not session.explore:
        return {"ok": False, "error": "this run has a direction from the user: follow it"}
    upcoming = session.round + 1
    if upcoming in session.themes_drawn:
        return {"ok": True, "theme": session.themes_drawn[upcoming],
                "note": "already drawn for this round - give its ideas"}
    drawn = pick(session.ws, skip=set(session.themes_drawn.values()), chosen=session.params.cases)
    if drawn is None:
        return {"ok": False, "error": "every theme in the pool is drawn in this run - report "
                                      "your findings"}
    theme, case, page = drawn["theme"], drawn.get("case"), drawn.get("page")
    before = explored(session.ws).get(theme.lower(), 0)
    session.themes_drawn[upcoming] = theme
    session.emit("theme_drawn", theme=theme, round=upcoming, explored_before=before,
                 **({"case": case} if case else {}), **({"page": page} if page else {}))
    if page:
        return {"ok": True, "theme": theme, "round": upcoming, "explored_before": before,
                "pattern": drawn["pattern"], "page": page,
                "next": f"a point the reviewed cases teach together: read it in its page ({page}, "
                        "wiki_read) and a case or two that show it, look at the data it needs, then "
                        "give this round's ideas - each one about the point, through different lenses"}
    if case:
        return {"ok": True, "theme": theme, "round": upcoming, "explored_before": before,
                "pattern": drawn["pattern"], "case": case,
                "next": f"a pattern a reviewed case showed: read the case ({case}, wiki_read) "
                        "for its findings, look at the data the pattern needs, then give this "
                        "round's ideas - each one about the pattern, through different lenses"}
    return {"ok": True, "theme": theme, "round": upcoming, "explored_before": before,
            "next": "look at the data this theme needs, then give this round's ideas - "
                    "each one about the theme, through different lenses"}
