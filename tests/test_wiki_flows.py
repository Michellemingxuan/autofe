"""The wiki's three flows, end to end, with stand-ins for the model calls - each one
the wiki updates also read back as the viewer shows them (/wiki in the trace viewer):

1. raw -> wiki         a developer's tagged raw file -> the keeper's deltas -> points
                       with ids, a case, one commit
2. results -> wiki     an evaluation -> the points behind its features counted, the
                       run's experiment page revised, the model's lessons curated
3. query -> hits       a query and an engine -> its reach -> the routing -> the hits,
                       recorded in the run
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

HOME = "customer_management/cards"
MODEL = "cards_model"


def _page(root: Path, pid: str, title: str, body: str, summary: str = "s") -> None:
    path = root / f"{pid}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\ntitle: {title}\nsummary: {summary}\n---\n# {title}\n\n{body}\n")


@pytest.fixture
def wiki(tmp_path):
    """A seeded wiki: the home subdomain with a page of points and a case, a fraud
    subdomain with a page of points."""
    from agent.wiki import ensure_wiki

    root = tmp_path / "wiki"
    root.mkdir()
    _page(root, f"domains/{HOME}/index", "Cards", "The cards book. See [[signals]].", "Card accounts.")
    _page(root, f"domains/{HOME}/signals", "Signals", "## Payments\n\n"
          "- [kp-0001] **Pay-rate cliff** - a sudden fall in the revolving payment rate.\n"
          "- [kp-0002] (+2/-0) **Minimum-pay slide** - payments slide from full to the minimum.\n"
          "- [kp-0003] (+0/-3) **Minimum-pay share** - the share of months paid at the minimum.\n"
          "- [kp-0004] **Cash advance burst** - cash drawn on the card in quick succession.")
    _page(root, "domains/fraud/takeover/index", "Account takeover", "Who takes an account over.")
    _page(root, "domains/fraud/takeover/signals", "Takeover signals", "## Signs\n\n"
          "- [kp-0005] **Contact details changed** - a new phone or email just before spend.\n"
          "- [kp-0006] **Dormant then maxed** - a quiet account maxed out in days.")
    ensure_wiki(root)
    return root


# ------------------------------------------------------------- 1. raw -> wiki
RAW = """---
source: collections team, case reviews Q3
---
## KB [customer_management/cards]
- Cash advances taken week after week, each larger than the last.
- A sudden fall in the revolving payment rate - a cliff, not a slope.

## KB [fraud]
- Contact details changed days before the first large spend.

## Case C-9 [customer_management/cards]
A customer slid to minimum payments, then drew cash advances weekly.
"""


def test_a_tagged_raw_file_becomes_points_and_a_case_in_one_commit(wiki):
    from agent.points import points
    from agent.tools.wiki_tools import change_in_page, create_page, finish, update_point
    from agent.tools.wiki_tools.kb import add_point
    from agent.wiki import git
    from agent.wiki_ingest import CasesSummary, ingest
    from agent.wiki_viewer import commits

    (wiki / "raw" / "q3_reviews.md").write_text(RAW)
    seen = {}

    def keep(k, prompt):
        # The keeper is told each item and its tags.
        seen["prompt"] = prompt
        assert "source: collections team" in prompt and "4 item(s)" not in prompt
        assert "Item 1: KB - tagged customer_management/cards" in prompt
        assert "Item 3: case C-9 - tagged customer_management/cards" in prompt
        # A case with no page yet: the page to create.
        assert f"item 3, case C-9: no page yet - create `domains/{HOME}/cases/C-9`" in prompt
        # A new point gets the next id; one the wiki has already is refused, with its id.
        # Each edit names the item it folds in.
        seen["new"] = k.on(1, lambda: add_point(k, f"domains/{HOME}/signals", "Cash advances taken "
                                                "week after week, each larger than the last.", "Payments"))
        seen["twin"] = k.on(1, lambda: add_point(k, f"domains/{HOME}/signals", "A sudden fall in the "
                                                 "revolving payment rate: a cliff.", "Payments"))
        k.on(1, lambda: update_point(k, seen["twin"]["like"], "**Pay-rate cliff** - a sudden fall in "
                                                             "the revolving payment rate: a cliff, not a slope."))
        assert not k.on(7, lambda: None)["ok"]                            # no item 7
        # finish is refused while a tagged item has no edit in its tagged area.
        seen["early"] = finish(k, "too soon")
        k.on(2, lambda: create_page(k, "domains/fraud/contact_changes", "Contact changes",
                                    "Changed details before spend.",
                                    "# Contact changes\n\n- Contact details changed days before the first large spend."))
        k.on(3, lambda: create_page(k, f"domains/{HOME}/cases/C-9", "Minimum then cash", "A slide, then cash.",
                    "# Minimum then cash\n\n## Key points\n\n- Slid to the minimum, then drew cash.\n\n"
                    "## Findings\n\nMinimum payments for four months; weekly cash advances.\n\n"
                    "## Patterns\n\n- **Cash after the slide** - cash advances follow a minimum-pay slide."))
        finish(k, "Q3 reviews: cash advance escalation, a takeover sign, case C-9")

    done = ingest(None, wiki, keep, lambda d, c, cs: CasesSummary(summary="s", body="# What they teach\n\n* x"))
    assert "error" not in done[0], done[0]
    assert seen["new"]["ok"] and seen["new"]["point"] == "kp-0007"
    assert not seen["twin"]["ok"] and seen["twin"]["like"] == "kp-0001"
    assert "item 3 (C-9)" in seen["early"]["error"]                    # the case first

    now = points(wiki)
    assert "\n# Signals\n" in (wiki / f"domains/{HOME}/signals.md").read_text()   # its heading kept
    assert now["kp-0001"].text.endswith("a cliff, not a slope.")       # updated in place, same id
    assert now["kp-0007"].page == f"domains/{HOME}/signals" and now["kp-0007"].section == "Payments"
    assert now["kp-0008"].area == "fraud"                              # its bullet made a point
    case_points = [p for p in now.values() if p.page == f"domains/{HOME}/cases/C-9"]
    assert [p.section for p in case_points] == ["Key points", "Patterns"]   # Findings stay facts

    # One commit for the raw file, its source in the trailer - as the viewer lists it.
    # The same case again: its page is updated, never made twice, and never skipped.
    (wiki / "raw" / "q4_reviews.md").write_text(
        "## Case C-9 [customer_management/cards]\nIn Q4 the cash advances stopped; the account rolled.\n")
    again = {}

    def keep_again(k, prompt):
        again["prompt"] = prompt
        again["skip"] = finish(k, "nothing new", skipped="1: already known")
        again["twin"] = k.on(1, lambda: create_page(
            k, "domains/fraud/takeover/cases/C-9", "Again", "s",
            "# Again\n\n## Key points\n\n- x\n\n## Findings\n\nx\n\n## Patterns\n\n- **x** - x"))
        k.on(1, lambda: change_in_page(k, f"domains/{HOME}/cases/C-9",
                                       "Minimum payments for four months; weekly cash advances.",
                                       "Minimum payments for four months; weekly cash advances, "
                                       "which stopped in Q4 as the account rolled."))
        finish(k, "Case C-9: rolled in Q4")

    [second] = ingest(None, wiki, keep_again,
                      lambda d, c, cs: CasesSummary(summary="s", body="# What they teach\n\n* x"))
    assert "error" not in second, second
    assert f"item 1, case C-9: update its page `domains/{HOME}/cases/C-9`" in again["prompt"]
    assert "cases without their page yet: item 1 (C-9)" in again["skip"]["error"]
    assert not again["twin"]["ok"] and "has its page already" in again["twin"]["error"]
    assert "rolled" in (wiki / f"domains/{HOME}/cases/C-9.md").read_text()
    assert not (wiki / "domains/fraud/takeover/cases/C-9.md").exists()

    [last] = commits(wiki)[1:2]
    assert last["kind"] == "raw" and last["source"] == "q3_reviews.md"
    assert last["subject"].startswith("Q3 reviews")
    assert git(wiki, "status", "--porcelain") == ""

    from agent.trace_viewer import create_viewer

    viewer = create_viewer(wiki / "none.db", wiki.parent / "runs", wiki).test_client()
    page = viewer.get(f"/wiki/commit/{last['rev']}").get_data(as_text=True)
    # The update as a figure: the raw file's items on the left, with their tags; a card
    # per page it changed on the right; a line from each item to each page, labelled
    # with the keeper's operation; each card its counts and its diff.
    assert "Raw material · wiki/raw/q3_reviews.md" in page and "collections team" in page
    assert "<span class='badge t-a'>CASE · C-9</span>" in page and "KB_POINT · fraud" in page
    edges = json.loads(html.unescape(re.search(r"data-edges='([^']*)'", page).group(1)))
    cards = re.findall(r"<div class='pg[^']*' data-j='(\d+)'>.*?<span class='path'>([^<]+)</span>", page)
    path = {int(j): p for j, p in cards}
    labels = {(e["s"], path[e["d"]], e["label"]) for e in edges}
    assert any(p_.endswith("cards/cases/C-9.md") and l_ == "+ create_page" for _, p_, l_ in labels)
    assert any(p_ == "fraud/contact_changes.md" for _, p_, _ in labels)
    # Each line from the item the keeper named: item 1 (index 0) to the signals page only.
    assert all(e.get("exact") for e in edges if not e.get("regen")) and "predates" not in page
    assert {path[e["d"]] for e in edges if e["s"] == 0 and not e.get("regen")} == {f"{HOME}/signals.md"}
    assert {(s_, l_) for s_, p_, l_ in labels if p_ == "fraud/contact_changes.md"} == {(1, "+ create_page")}
    assert "point_added `domains/customer_management/cards/signals` - kp-0007 (item 1)" in (wiki / "log.md").read_text()
    assert any(l_ == "+ add_point" or l_ == "✎ update_point" for _, _, l_ in labels)
    assert re.search(r"<div class='chg'><table class='diff'>.*?<tr class='a'><td class='n'></td><td class='n'>\d+</td>"
                     r"<td class='c'>\+- \[kp-0007\]", page) and "Full diff" not in page
    assert re.search(r"signals\.md</span><span class='nb'><span class='add'>\+\d+</span> <span class='del'>−\d+</span>", page)
    assert "<h1>Ingested raw/q3_reviews.md" in page and "The keeper's message" not in page
    records = viewer.get("/wiki").get_data(as_text=True)
    assert "Wiki Update Records" in records and "<span class='badge t-g'>Committed</span>" in records
    assert f"href='/wiki/commit/{last['rev']}'" in records and "raw/q3_reviews.md" in records


# --------------------------------------------------------- 2. results -> wiki
def _case(root: Path, case_id: str, patterns: list[str]) -> None:
    _page(root, f"domains/{HOME}/cases/{case_id}", f"Case {case_id}",
          "## Key points\n\n- Slid to the minimum, then missed.\n\n## Findings\n\nFour months of minimums.\n\n"
          "## Patterns\n\n" + "\n".join(f"- {p}" for p in patterns))


def test_patterns_that_recur_across_cases_become_points_on_topic_pages(wiki):
    """After cases come in, the keeper reads the subdomain's cases and makes what recurs
    a point on a topic page, naming the cases - allowed the topic pages and index only."""
    from agent.points import points
    from agent.tools.wiki_tools import add_to_page, create_page, finish, wiki_revert
    from agent.tools.wiki_tools.kb import add_point
    from agent.wiki import git
    from agent.wiki_ingest import CasesSummary, consolidate, ingest
    from agent.wiki_viewer import commits

    _case(wiki, "C-1", ["**Refinancing under strain** - a balance moved out after a limit cut.",
                        "**Cash after the slide** - cash advances follow a minimum-pay slide."])
    seen = {}

    def gather(k, prompt):
        seen.setdefault("prompts", []).append(prompt)
        seen["cases"] = prompt
        assert f"Consolidate the cases of `{HOME}`" in prompt and "### [[C-1]]" in prompt
        assert f"`domains/{HOME}/signals` - Signals" in prompt           # the topic pages now
        # Its cases are what it reads: a case page, another subdomain, a revert - refused.
        seen["case"] = k.on(0, lambda: add_point(k, f"domains/{HOME}/cases/C-2", "x", "Patterns"))
        seen["fraud"] = k.on(0, lambda: add_point(k, "domains/fraud/takeover/signals", "y z w"))
        seen["revert"] = wiki_revert(k, "HEAD")
        seen["new"] = k.on(0, lambda: create_page(
            k, f"domains/{HOME}/refinancing", "Refinancing under strain", "Moving debt out when squeezed.",
            "# Refinancing under strain\n\n- **Refinancing under strain** - a balance transferred out "
            "after a limit cut (seen in [[C-1]], [[C-2]])."))
        k.on(0, lambda: add_to_page(k, f"domains/{HOME}/index", "See [[refinancing]]."))
        finish(k, "Refinancing under strain: a topic of its own, from two cases")

    # One case is too few to recur: no consolidation yet.
    [one] = consolidate(None, HOME, wiki, gather)
    assert one["skipped"].startswith("1 case(s)") and "prompts" not in seen

    # A raw file brings a second case: ingested, then the subdomain is consolidated.
    (wiki / "raw" / "q4.md").write_text(
        f"## Case C-2 [{HOME}]\nMoved the balance to another card after a limit cut, then minimums.\n")

    def keep(k, prompt):
        _case(wiki, "C-2", ["**Refinancing under strain** - transferred the balance out after a cut."])
        k.record("created", f"domains/{HOME}/cases/C-2")
        finish(k, "Case C-2")

    ingested, merged = ingest(None, wiki, keep, lambda d, c, cs: CasesSummary(summary="s", body="# T\n\n* x"),
                              gather)
    assert "error" not in ingested and "error" not in merged, merged
    assert merged["consolidated"] == HOME and merged["cases"] == 2 and "### [[C-2]]" in seen["cases"]
    assert "only" in seen["case"]["error"] and "only" in seen["fraud"]["error"]
    assert not seen["revert"]["ok"] and seen["new"]["ok"]
    made = [p for p in points(wiki).values() if p.page == f"domains/{HOME}/refinancing"]
    assert len(made) == 1 and "[[C-1]], [[C-2]]" in made[0].text
    assert "[[refinancing]]" in (wiki / f"domains/{HOME}/index.md").read_text()
    # Its own commit, after the raw file's - as the viewer lists it.
    last = commits(wiki)[0]
    assert last["kind"] == "consolidate" and last["source"] == HOME
    assert last["subject"].startswith("Refinancing under strain")
    assert git(wiki, "status", "--porcelain") == ""

    # Nothing new to fold in: no commit.
    [again] = consolidate(None, HOME, wiki, lambda k, prompt: finish(k, "nothing recurs that the pages lack"))
    assert again.get("unchanged") and commits(wiki)[0]["rev"] == last["rev"]


def _run(runs: Path, run_id: str, features: list[tuple[str, str, list[str]]]) -> None:
    """A finished discovery run: its ideas (with the points they cite) and its features."""
    folder = runs / run_id
    folder.mkdir(parents=True)
    (folder / "events.jsonl").write_text(
        json.dumps({"seq": 1, "event": "run_started", "ts": 1.7e9, "direction": "payments",
                    "K": 2, "params": {"model": "m", "levels": ["L1"]}}) + "\n"
        + json.dumps({"seq": 2, "event": "run_done", "summary": "done", "stopped_because": ""}) + "\n")
    (folder / "ideas.json").write_text(json.dumps(
        [{"name": idea, "title": idea.replace("_", " "), "engine": "mechanism", "sources": cited}
         for _, idea, cited in features]))
    (folder / "ledger.json").write_text(json.dumps(
        [{"name": name, "idea": idea, "level": "L1", "delta": 0.01, "verified": True}
         for name, idea, _ in features]))
    (folder / "process.md").write_text("# Process\n\nTwo features kept.")


def _evaluation(runs: Path, eval_id: str, run_id: str, verdicts: dict[str, str]):
    folder = runs / "evaluations" / eval_id
    folder.mkdir(parents=True)
    (folder / "events.jsonl").write_text(
        json.dumps({"seq": 1, "event": "eval_started", "features": [
            {"run_id": run_id, "column": n} for n in verdicts]}) + "\n"
        + json.dumps({"seq": 2, "event": "eval_done"}) + "\n")
    return [{"eval_id": eval_id, "evaluated": 1.7e9, "variant": f"loi__{n}", "kind": "feature",
             "name": n, "members": [], "member_keys": [], "run_id": run_id, "verdict": v,
             "reason": "" if v == "PASS" else "gain below the gate", "gini_gain": 0.02 if v == "PASS" else -0.001,
             "capture_gain": {"top10": 0.01}, "shap": [{"feature": n, "rank": 3, "of": 40}]}
            for n, v in verdicts.items()]


def test_an_evaluation_counts_the_points_behind_its_features_and_curates_lessons(wiki, tmp_path,
                                                                                 monkeypatch):
    from agent import evaluate, experiments
    from agent.points import points

    runs = tmp_path / "runs"
    run = "20261101_100000_aaaa"
    _run(runs, run, [("pay_cliff_3m", "pay_rate_cliff", ["kp-0001", "kp-0002"]),
                     ("min_share_6m", "minimum_pay_share", ["kp-0003"])])
    rows = _evaluation(runs, "ev1", run, {"pay_cliff_3m": "PASS", "min_share_6m": "FAIL"})
    monkeypatch.setattr(evaluate, "evaluation_results", lambda ws: rows)
    ws = SimpleNamespace(cfg=SimpleNamespace(run=SimpleNamespace(name=MODEL),
                                             agent=SimpleNamespace(run_dir=str(runs))))
    prompts = []

    def reflect(prompt):
        prompts.append(prompt)
        lessons = []
        if "The model's lessons" in prompt:
            lessons = [experiments.Lesson(op="add", text="Payment-rate cliffs held up on test; "
                                                         "shares of minimum-pay months did not."),
                       experiments.Lesson(op="add", text="Payment-rate cliffs held up on test, "
                                                         "shares of minimum-pay months did not")]
        return experiments.Reflection(title="Payment cliffs", summary="cliffs held up",
                                      helped="* the cliff", did_not="* the share", why="* -",
                                      next="* more cliffs", lessons=lessons)

    out = experiments.after_evaluation(ws, "ev1", reflect, wiki)
    # The verdicts follow the ideas to the points they cite.
    now = points(wiki)
    assert (now["kp-0001"].helpful, now["kp-0001"].harmful) == (1, 0)
    assert (now["kp-0002"].helpful, now["kp-0002"].harmful) == (3, 0)
    assert (now["kp-0003"].helpful, now["kp-0003"].harmful) == (0, 4)
    assert out[0]["counted"][0].startswith("`pay_cliff_3m` PASS (idea pay_rate_cliff): +1 helpful")
    # The run's page, written then revised with the evaluation; the reflection saw the facts.
    page = (wiki / f"experiments/{MODEL}/{run}.md").read_text()
    assert "### Evaluation ev1" in page and "| `min_share_6m` | FAIL |" in page
    assert "The page as it is now" in prompts[-1] and "(none yet)" in prompts[-1]
    # Lessons: deltas merged by code - the second said the first again, and was left out.
    lessons = [p for p in now.values() if p.page == f"experiments/{MODEL}/lessons"]
    assert len(lessons) == 1 and lessons[0].text.startswith("Payment-rate cliffs held up")
    assert any("left out" in line for line in out[0]["lessons"])
    # Counted once: the same evaluation again changes no count.
    experiments.after_evaluation(ws, "ev1", reflect, wiki)
    assert points(wiki)["kp-0002"].helpful == 3

    from agent.trace_viewer import create_viewer
    from agent.wiki_viewer import commits

    ev_commit = [c for c in commits(wiki) if c["kind"] == "eval"][-1]     # the first, not the repeat
    assert ev_commit["source"] == "ev1"
    viewer = create_viewer(wiki / "none.db", runs, wiki).test_client()
    shown = viewer.get(f"/wiki/commit/{ev_commit['rev']}").get_data(as_text=True)
    assert "<td class='c'>+- [kp-0003] (+0/-4)" in shown              # counted, in the diff
    assert f"experiments/{MODEL}/lessons.md" in shown                 # the lesson
    assert "Evaluation ev1 of run" in shown and "FAIL · feature" in shown and "it cited kp-0003" in shown
    edges = json.loads(html.unescape(re.search(r"data-edges='([^']*)'", shown).group(1)))
    assert {"+1 harmful", "+ lessons"} <= {e["label"] for e in edges}
    assert "<span class='badge t-b'>Counts updated</span>" in shown
    assert "<span class='badge t-p'>Evaluation</span>" in viewer.get("/wiki").get_data(as_text=True)


# --------------------------------------------------------- 3. query -> ideas
def _access():
    from agent.wiki import Access

    return Access(home=HOME, model=MODEL)


def test_each_engine_has_its_reach_and_the_routing_narrows_and_expands_it(wiki):
    from agent.retrieve import Route, RouteArea, reach, retrieve
    from agent.wiki import pages

    (wiki / f"experiments/{MODEL}").mkdir(parents=True)
    _page(wiki, f"experiments/{MODEL}/lessons", "Lessons", "- [kp-0009] Payment cliffs held up.")
    all_pages = pages(wiki)
    areas = {e: [a["area"] for a in reach(e, _access(), all_pages)] for e in
             ("mechanism", "contrastive", "analogy", "morphological", "others")}
    assert areas["mechanism"] == [HOME, "customer_management", f"experiments/{MODEL}"]   # in-domain
    assert areas["contrastive"] == [HOME, f"experiments/{MODEL}"]
    assert set(areas["analogy"]) == {"fraud", "fraud/takeover", "marketing", "underwriting"}  # cross
    assert HOME not in areas["analogy"]

    asked = []

    def router(prompt, cfg):
        asked.append(prompt)
        return Route(areas=[RouteArea(area="fraud/takeover", why="dormancy then a burst"),
                            RouteArea(area=HOME, why="not in analogy's reach - dropped")],
                     keywords=["dormant", "maxed out"])

    out = retrieve("an account that wakes and spends all at once", "analogy", _access(), None, wiki,
                   router=router)
    assert "Query: an account that wakes" in asked[0] and "* fraud/takeover - Account takeover" in asked[0]
    assert [r["area"] for r in out["route"]] == ["fraud/takeover"]          # the reach holds
    assert out["keywords"] == ["dormant", "maxed out"]
    # The expansion finds what the query's own words would not.
    assert out["hits"][0]["id"] == "kp-0006" and out["hits"][0]["area"] == "fraud/takeover"


def test_counts_weigh_the_hits_and_a_failed_routing_still_searches(wiki):
    from agent.retrieve import Route, retrieve

    out = retrieve("minimum payments slide share", "mechanism", _access(), None, wiki,
                   router=lambda prompt, cfg: Route(areas=[], keywords=[]))
    ids = [h["id"] for h in out["hits"]]
    assert ids.index("kp-0002") < ids.index("kp-0003")      # held up twice, against failed three times

    def broken(prompt, cfg):
        raise TimeoutError("no model")

    out = retrieve("cash advance burst", "mechanism", _access(), None, wiki, router=broken)
    assert out["ok"] and "routing failed" in out["note"] and out["hits"][0]["id"] == "kp-0004"


def test_the_retrieve_tool_records_the_path_in_the_run(wiki, monkeypatch):
    import asyncio

    from agent import retrieve as retrieval
    from agent import wiki as wiki_module
    from agent.tools import for_agent

    monkeypatch.setattr(wiki_module, "WIKI_DIR", wiki)
    monkeypatch.setattr(retrieval, "ROUTER", lambda prompt, cfg: retrieval.Route(
        areas=[retrieval.RouteArea(area=HOME, why="payments")], keywords=["revolving"]))
    events = []
    cfg = SimpleNamespace(run=SimpleNamespace(name=MODEL),
                          agent=SimpleNamespace(wiki=SimpleNamespace(domain=HOME, cross_domain_cases="summary")))
    session = SimpleNamespace(ws=SimpleNamespace(cfg=cfg), round=0, kind="direction", l3_only=False,
                              explore=False, emit=lambda event, **kw: events.append({"event": event, **kw}),
                              access=lambda: wiki_module.access_for(cfg))
    tool = next(t for t in for_agent(session, "ideas") if t.name == "wiki_retrieve")
    out = json.loads(asyncio.run(tool.on_invoke_tool(None, json.dumps(
        {"engine": "mechanism", "query": "payment rate falling"}))))
    assert out["ok"] and out["hits"][0]["id"] == "kp-0001"
    [event] = events
    assert event["event"] == "wiki_retrieved" and event["round"] == 1
    assert event["route"] == [{"area": HOME, "why": "payments"}] and event["keywords"] == ["revolving"]


def test_ideation_runs_the_engine_the_routing_the_search_and_the_reasoning(wiki, tmp_path, monkeypatch):
    """/wiki/ideate: a query and an engine -> the reach, the routing, the hits -> the
    model's ideas, each citing the points it stands on (none it was not shown)."""
    from agent import retrieve as r
    from agent.trace_viewer import create_viewer

    monkeypatch.setattr(r, "ROUTER", lambda prompt, cfg: r.Route(
        areas=[r.RouteArea(area=HOME, why="payments")], keywords=["minimum"]))
    asked = []

    def proposer(prompt, cfg):
        asked.append(prompt)
        return r.Proposals(ideas=[r.Proposal(name="min_pay_run", title="Months at the minimum",
                                             reasoning="kp-0002 says the slide comes first.",
                                             summary="Customers paying the minimum for months.",
                                             sources=["kp-0002", "kp-9999"])])

    monkeypatch.setattr(r, "PROPOSER", proposer)
    cfg = SimpleNamespace(run=SimpleNamespace(name=MODEL),
                          agent=SimpleNamespace(wiki=SimpleNamespace(domain=HOME, cross_domain_cases="summary"),
                                                llm=SimpleNamespace(model="stand-in")))
    client = create_viewer(tmp_path / "none.db", tmp_path / "runs", wiki, cfg).test_client()
    page = client.get("/wiki/ideate").get_data(as_text=True)
    assert "Ideation" in page and "In-domain simulation" in page and f">{HOME}</option>" in page
    got = client.post("/wiki/api/retrieve", json={"engine": "mechanism", "query": "minimum payments"}).get_json()
    assert got["ok"] and [a["area"] for a in got["route"]] == [HOME] and got["keywords"] == ["minimum"]
    assert got["hits"] and got["hits"][0]["id"].startswith("kp-")
    made = client.post("/wiki/api/propose", json={"engine": "mechanism", "query": "minimum payments",
                                                  "hits": got["hits"]}).get_json()
    assert made["ok"] and made["ideas"][0]["reasoning"].startswith("kp-0002")
    assert made["ideas"][0]["sources"] == ["kp-0002"]                  # a point it was not shown: dropped
    assert "kp-0002" in asked[0] and "`mechanism` engine" in asked[0]   # the hits and the engine, asked


def test_ideas_name_what_they_stand_on_by_short_refs():
    """The model sees each hit by a short ref - a point's id, a passage T1, T2 - and
    the ideas come back with the hits' ids; the count asked for is passed on."""
    from agent import retrieve as r

    hits = [{"id": "kp-0002", "kind": "point", "page": "p", "text": "a point", "helpful": 1, "harmful": 0},
            {"id": "domains/x/cases/summary#3", "kind": "text", "page": "domains/x/cases/summary",
             "text": "a passage"}]
    asked = []

    def proposer(prompt, cfg):
        asked.append(prompt)
        return r.Proposals(ideas=[r.Proposal(name="a", title="A", summary="s",
                                             reasoning="From [T1] and [kp-0002].",
                                             sources=["[T1]", "kp-0002", "T9"])])

    out = r.propose("q", "mechanism", hits, None, n=4, proposer=proposer)
    assert "* [T1] (domains/x/cases/summary): a passage" in asked[0] and "Propose 4 feature ideas" in asked[0]
    assert out["ideas"][0]["sources"] == ["domains/x/cases/summary#3", "kp-0002"]     # T9: not a hit
    assert out["refs"] == {"kp-0002": "kp-0002", "domains/x/cases/summary#3": "T1"}


def test_an_edit_counts_for_the_item_it_names_only():
    """finish asks each tagged item for an edit in its area: an edit the keeper made
    for another item does not count, one it named no item for does."""
    from agent.raw_items import handled, items

    _, (kb_cards, kb_fraud, case) = items(RAW)
    fraud_edit = {"op": "point_added", "page": "domains/fraud/takeover/signals"}
    assert not handled(kb_fraud, [{**fraud_edit, "item": 1}])            # made for item 1
    assert handled(kb_fraud, [{**fraud_edit, "item": 2}]) and handled(kb_fraud, [fraud_edit])
    assert handled(case, [{"op": "created", "page": f"domains/{HOME}/cases/C-9", "item": 3}])
