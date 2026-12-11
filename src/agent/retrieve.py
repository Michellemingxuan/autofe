"""Engine-based retrieval: what the wiki knows that an idea engine can use.

    query + engine ──► the engine's reach ──► LLM routing ──► expanded keyword search ──► hits
                       (where it may look)    (areas, words)   (BM25 over points and text,
                                                                weighed by their counts)

Each engine looks in its own place:

    mechanism       in-domain: the home subdomain, its domain's own pages, the lessons -
                    how defaulters get there, here
    contrastive     the home subdomain's cases and the lessons - what separates the
                    customers who default from those who do not, and what the model missed
    analogy         cross-domain: every other domain and subdomain, their pages and
                    their cases' summaries - shapes proven elsewhere
    morphological   the lessons and the home subdomain - what was tried, to find the gaps
    others          everything the model may read

A model call routes the query: it picks the areas within the engine's reach that
bear on it, each with why, and expands the query with the words the wiki would
use for it (synonyms, mechanisms, signals). A keyword search (BM25) then ranks
the units of those areas - knowledge points, and paragraphs of text - by the
query's words and, at less weight, the expansions; a point's counts move it up
(features from it held up) or down (they failed). The whole path is returned and
recorded, so an idea can cite the points it draws on (``sources``).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from agent.points import parse
from agent import wiki as _wiki
from agent.wiki import WIKI_DIR, Access, Page, _words, pages, within

__all__ = ["REACH", "Route", "Unit", "reach", "units", "retrieve", "ROUTER", "propose", "PROPOSER", "refs"]

REACH = {
    "mechanism": "in-domain: the home subdomain, its domain's own pages and the lessons",
    "contrastive": "the home subdomain's cases and the lessons",
    "analogy": "cross-domain: every other domain and subdomain, their pages and cases' summaries",
    "morphological": "the lessons and the home subdomain: what was tried",
    "others": "everything the model may read",
}
EXPANSION_WEIGHT = 0.6        # an expansion word counts this much of a query word
HITS = 8
MIN_WORDS = 8                 # a paragraph shorter than this is not a unit


class RouteArea(BaseModel):
    area: str = Field(description="one of the areas offered, exactly as written")
    why: str = Field(description="a few words: what it may hold for the query")


class Route(BaseModel):
    areas: list[RouteArea] = Field(description="1 to 4 areas to search, most promising first")
    keywords: list[str] = Field(description="5 to 12 words or short phrases the wiki would use "
                                            "for what the query is after - synonyms, the "
                                            "mechanism, the signals, the data - not in the query")


ROUTE = """You route a query to a wiki of domain knowledge for credit default models.
The idea engine `{engine}` asks it - {question}. It may look in: {reach}.

Pick the areas below that may hold what the query is after (1 to 4, most
promising first, each with why), and give the words the wiki would use for it
that the query does not: synonyms, the mechanism behind it, its signals, the
data that would show it.

Query: {query}

Areas:
{areas}
"""

ROUTER: Callable[[str, Any], Route] | None = None     # tests: stands in for the model call


@dataclass
class Unit:
    id: str                    # a point's id, or <page>#<n> for a paragraph of text
    kind: str                  # point | text
    page: str
    area: str                  # domain, domain/subdomain, or experiments/<model>
    text: str
    helpful: int = 0
    harmful: int = 0


def _area_of(page: Page) -> str:
    return f"experiments/{page.domain}" if page.kind == "experiment" else page.domain or ""


def reach(engine: str, access: Access, all_pages: dict[str, Page]) -> list[dict[str, str]]:
    """The areas an engine may look in, for one model, each with its title and summary."""
    home = access.home or ""
    home_domain = home.split("/")[0] if home else ""
    areas: dict[str, dict[str, str]] = {}
    for p in all_pages.values():
        if p.kind in ("domain", "subdomain"):
            areas[p.domain] = {"area": p.domain, "title": p.title, "summary": p.summary}
    lessons = f"experiments/{access.model}" if access.model else None
    if lessons and f"{lessons}/lessons" in all_pages:
        areas[lessons] = {"area": lessons, "title": "Lessons of this model's runs",
                          "summary": "what earlier runs' evaluations showed"}
    in_home = [a for a in areas if home and a == home]
    if engine == "mechanism":
        keep = in_home + [a for a in areas if a == home_domain] + ([lessons] if lessons in areas else [])
    elif engine == "contrastive":
        keep = in_home + ([lessons] if lessons in areas else [])
    elif engine == "analogy":
        keep = [a for a in areas if not a.startswith("experiments/") and a != home_domain
                and not (home and (a == home or a.startswith(f"{home}/")))]
    elif engine == "morphological":
        keep = ([lessons] if lessons in areas else []) + in_home
    else:
        keep = list(areas)
    return [areas[a] for a in dict.fromkeys(keep) if a in areas]


def units(areas: list[str], engine: str, access: Access, all_pages: dict[str, Page]) -> list[Unit]:
    """What may be retrieved in the areas: points, and paragraphs of text - those the
    model may read; for contrastive, the cases alone (and the lessons)."""
    out: list[Unit] = []
    for page in all_pages.values():
        area = _area_of(page)
        if area not in areas or access.refusal(page) or page.kind == "cognitive":
            continue
        if engine == "contrastive" and page.kind not in ("case", "cases_summary") \
                and not area.startswith("experiments/"):
            continue
        if page.kind == "experiment" and not page.id.endswith("/lessons"):
            continue
        found = parse(page.id, page.kind, page.domain, page.body)
        out += [Unit(p.id, "point", page.id, area, p.text, p.helpful, p.harmful) for p in found]
        text = re.sub(r"^- \[kp-\d+\][^\n]*(?:\n  [^\n]*)*", "", page.body, flags=re.M)
        for n, para in enumerate(re.split(r"\n\s*\n", text)):
            para = " ".join(para.split())
            if len(para.split()) >= MIN_WORDS and not para.startswith("#"):
                out.append(Unit(f"{page.id}#{n}", "text", page.id, area, para))
    return out


def _route(engine: str, query: str, offered: list[dict[str, str]], cfg: Any,
           router: Callable[[str, Any], Route] | None = None) -> Route:
    from agent.engines import engines

    text = ROUTE.format(engine=engine, question=engines().get(engine, {}).get("question", ""),
                        reach=REACH.get(engine, REACH["others"]), query=query,
                        areas="\n".join(f"* {a['area']} - {a['title']}: {a['summary']}" for a in offered))
    if (router or ROUTER) is not None:
        return (router or ROUTER)(text, cfg)
    from agent.wiki_ingest import _ask

    return _ask(cfg, "wiki_route", text, Route)


def retrieve(query: str, engine: str, access: Access, cfg: Any = None, root: Path | None = None,
             limit: int = HITS, router: Callable[[str, Any], Route] | None = None) -> dict[str, Any]:
    """The retrieval path for one query and engine: where the engine may look, where
    the routing sent it and with which words, and what it found."""
    root = root or _wiki.WIKI_DIR
    from agent.engines import ORDER

    if engine not in ORDER:
        return {"ok": False, "error": f"no engine {engine!r} - the engines are {list(ORDER)}"}
    if not _words(query):
        return {"ok": False, "error": "give the query in words, e.g. \"payments falling behind spend\""}
    all_pages = pages(root)
    offered = reach(engine, access, all_pages)
    if not offered:
        return {"ok": True, "engine": engine, "query": query, "offered": [], "route": [],
                "keywords": [], "hits": [], "note": f"nothing in the wiki within {engine}'s "
                                                     f"reach ({REACH.get(engine)})"}
    names = [a["area"] for a in offered]
    note = None
    try:
        route = _route(engine, query, offered, cfg, router)
        chosen = [r for r in route.areas if r.area in names]
        keywords = [k.strip() for k in route.keywords if k.strip()][:12]
    except Exception as exc:  # noqa: BLE001 - the search runs all the same, unrouted
        chosen, keywords = [], []
        note = f"routing failed ({type(exc).__name__}): every area searched, the query's words alone"
    if not chosen:
        chosen = [RouteArea(area=a, why="within reach") for a in names]
    found = units([r.area for r in chosen], engine, access, all_pages)
    terms = Counter({w: 1.0 for w in _words(query)})
    for k in keywords:
        for w in _words(k):
            terms[w] = max(terms[w], EXPANSION_WEIGHT)
    docs = [Counter(_words(u.text)) for u in found]
    hits = []
    if docs:
        avg = sum(sum(d.values()) for d in docs) / len(docs)
        df = {t: sum(t in d for d in docs) for t in terms}
        for u, doc in zip(found, docs):
            size = sum(doc.values())
            score = sum(w * math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5))
                        * doc[t] * 2.2 / (doc[t] + 1.2 * (0.25 + 0.75 * size / avg))
                        for t, w in terms.items() if doc[t])
            if score > 0:
                score *= (1 + 0.2 * u.helpful) / (1 + 0.3 * u.harmful)
                hits.append((score, u))
    hits.sort(key=lambda h: -h[0])
    return {"ok": True, "engine": engine, "query": query,
            "offered": names, "route": [r.model_dump() for r in chosen], "keywords": keywords,
            "hits": [{"id": u.id, "kind": u.kind, "page": u.page, "area": u.area,
                      "text": u.text[:400], "helpful": u.helpful, "harmful": u.harmful,
                      "score": round(s, 3)} for s, u in hits[:limit]],
            **({"note": note} if note else {}),
            "next": "take these as sparks, not the list of what to build: extend, combine or "
                    "turn them, and keep ideas the wiki does not hold. Cite the points you draw "
                    "on in the idea's sources (kp-...); wiki_read a page for the whole of it"}


# ------------------------------------------------------------ the ideas from it
class Proposal(BaseModel):
    name: str = Field(description="snake_case concept")
    title: str = Field(description="at most 8 plain words")
    summary: str = Field(description="one sentence: who does what, and why it means risk")
    reasoning: str = Field(description="2 to 4 sentences: how the engine's move takes what the wiki "
                                       "returned to this idea - what it says, what the idea borrows "
                                       "or contrasts, why that bears on default here. Refer to what "
                                       "you draw on by its ref in brackets, e.g. [kp-0033] or [T2]; "
                                       "never by page names or paths")
    sources: list[str] = Field(description="the refs (kp-... or T...) of what it draws on")


class Proposals(BaseModel):
    ideas: list[Proposal] = Field(description="the feature ideas")


PROPOSE = """You invent features for a credit default model, in the area `{home}`, with
the `{engine}` engine - {question}

The engine's guide:
{guide}

The query: {query}

What the wiki returned for it, each with its ref in brackets - knowledge points
(kp-...) with how features drawn from them fared (+helpful/-harmful), and passages
of text (T...):
{found}

Propose {n} feature ideas drawn from what the wiki returned, through the engine's
move. For each, reason from what it stands on to the idea, referring to it by its
ref in brackets, and list those refs in its sources. Prefer points that held up;
an idea may stand on one point alone."""

PROPOSER: Callable[[str, Any], Proposals] | None = None   # tests: stands in for the model call


def refs(hits: list[dict[str, Any]]) -> dict[str, str]:
    """A short ref for each hit, by its id: a point's own id, a passage T1, T2 ..."""
    out, n = {}, 0
    for h in hits:
        if h.get("kind") == "point":
            out[h["id"]] = h["id"]
        else:
            n += 1
            out[h["id"]] = f"T{n}"
    return out


def propose(query: str, engine: str, hits: list[dict[str, Any]], cfg: Any, home: str = "",
            n: int = 2, proposer: Callable[[str, Any], Proposals] | None = None) -> dict[str, Any]:
    """Ideas from a retrieval's hits, by the model reasoning through the engine: the
    ideas, each with its reasoning and the hits it stands on (their ids - a ref not
    among the hits dropped), the refs the model knew them by, and its prompt."""
    from agent.engines import engine_guide, engines

    ref = refs(hits)
    found = "\n".join(
        f"* [{ref[h['id']]}] ({h.get('page', '')}"
        + (f", +{h.get('helpful', 0)}/-{h.get('harmful', 0)}" if h.get("kind") == "point" else "")
        + f"): {h['text']}" for h in hits) or "(nothing found)"
    prompt = PROPOSE.format(home=home or "the model's", engine=engine,
                            question=engines().get(engine, {}).get("question", ""),
                            guide=engine_guide(engine).get("guide", "")[:3000], query=query,
                            found=found, n=n)
    ask = proposer or PROPOSER
    if ask is not None:
        made = ask(prompt, cfg)
    else:
        from agent.wiki_ingest import _ask

        made = _ask(cfg, "wiki_ideate", prompt, Proposals)
    back = {**{h: h for h in ref}, **{r: h for h, r in ref.items()}}   # a ref or an id -> the id
    ideas = [{**i.model_dump(), "sources": list(dict.fromkeys(back[s.strip("[] ")] for s in i.sources
                                                               if s.strip("[] ") in back))}
             for i in made.ideas]
    return {"ok": True, "engine": engine, "query": query, "ideas": ideas, "refs": ref, "prompt": prompt}
