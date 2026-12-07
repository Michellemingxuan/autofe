"""The wiki's three flows on a demo wiki, with the real model - then the viewer on it.

    PYTHONPATH=src python -m agent.wiki_demo -c configs/synthetic_agent.yaml
    -> http://127.0.0.1:49021/wiki   (/wiki/ideate to try ideation, /trace the model calls)

It builds a wiki of its own (``outputs/wiki_demo``: the seed and a small cards
subdomain, made-up material only - never your wiki), then:

1. raw -> wiki       a developer's tagged raw file, ingested by the keeper
2. query -> ideas    one query per engine: the routing, the hits, and two ideas
                     proposed from them that cite the points they draw on
3. results -> wiki   an evaluation of features built from those ideas - made up:
                     the first passes, the second fails - reflected into the wiki:
                     the points counted, the run's page, the model's lessons

Every model call is in the viewer's Model calls; every change in Wiki history.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

__all__ = ["main"]

HOME = "customer_management/cards"
MODEL = "demo_model"
QUERIES = {"mechanism": "payments falling behind spend before default",
           "analogy": "an account that goes quiet, then spends everything at once",
           "contrastive": "what separates a slide to the minimum that recovers from one that defaults"}

SIGNALS = """## Payments

- **Pay-rate cliff** - a sudden fall in the revolving payment rate: a cliff, not a slope.
- **Minimum-pay slide** - payments slide from paying in full to the minimum over months.
- **Payments behind spend** - monthly payments fall short of new spend, so the balance ratchets up.

## Credit seeking

- **Inquiry spikes** - bureau inquiries spike when liquidity runs short.
- **Cash advance burst** - cash drawn on the card in quick succession."""

RAW = """---
source: collections team, case reviews (made up for the demo)
---
## KB [customer_management/cards]
- Cash advances taken week after week, each larger than the last, precede charge-off.
- A sudden fall in the revolving payment rate is a cliff, not a slope - and a stronger signal than a slow slide.
- Customers who recover from a minimum-pay slide usually keep paying more than the minimum on at least one other card.

## KB [fraud]
- In account takeover, contact details change days before the first large spend.

## Case C-9001 [customer_management/cards]
Long-tenured customer. Paid in full for years, slid to the minimum over five months,
then drew cash advances weekly and charged off. The model's score stayed low until the
first missed payment: it reads utilisation and delinquency, not the cash pattern.
Patterns: cash advances escalating after a minimum-pay slide; a pay-rate cliff.
"""


def build(config: str, out: Path) -> tuple[Any, Path, Path]:
    from agent import at_project_root, experiments
    from agent import evaluate
    from agent.retrieve import propose, retrieve
    from agent.wiki import Access, ensure_wiki
    from agent.wiki_ingest import ingest
    from validation.config import load_config

    cfg = load_config(at_project_root(config))
    shutil.rmtree(out, ignore_errors=True)
    wiki, runs = out / "wiki", out / "runs"
    runs.mkdir(parents=True)
    cfg.run.name, cfg.agent.run_dir = MODEL, str(runs)
    cfg.agent.wiki.domain = HOME
    for pid, title, summary, body in [
            (f"domains/{HOME}/index", "Cards", "A card book: who stops paying, and how it shows.",
             "Card accounts on the book. See [[signals]]."),
            (f"domains/{HOME}/signals", "Signals of card default", "Payment and credit-seeking "
             "signals before default.", SIGNALS)]:
        path = wiki / f"{pid}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"---\ntitle: {title}\nsummary: {summary}\n---\n# {title}\n\n{body}\n")
    from agent.points import to_points

    path = wiki / f"domains/{HOME}/signals.md"
    path.write_text(to_points(f"domains/{HOME}/signals", "page", path.read_text(), 1)[0] + "\n")
    ensure_wiki(wiki)

    print("1. raw -> wiki: the keeper ingests raw/collections_q3.md ...")
    (wiki / "raw" / "collections_q3.md").write_text(RAW)
    for item in ingest(cfg, wiki):
        print("  ", item.get("error") or [f"{e['op']} {e['page']}" for e in item["edits"]])

    print("2. query -> retrieval -> ideas ...")
    run = time.strftime("%Y%m%d_%H%M%S") + "_demo"
    folder = runs / run
    folder.mkdir()
    access = Access(home=HOME, model=MODEL)
    events = [{"seq": 1, "event": "run_started", "ts": time.time(), "direction": "demo: one query "
               "per engine", "K": 2, "params": {"model": cfg.agent.llm.model, "levels": ["L1"]}}]
    ideas: list[dict[str, Any]] = []
    for n, (engine, query) in enumerate(QUERIES.items(), start=1):
        out_ = retrieve(query, engine, access, cfg, wiki)
        events.append({"seq": len(events) + 1, "event": "wiki_retrieved", "ts": time.time(),
                       "engine": engine, "query": query, "round": n, "offered": out_["offered"],
                       "route": out_["route"], "keywords": out_["keywords"],
                       "hits": [{k: h[k] for k in ("id", "kind", "page", "score", "helpful", "harmful", "text")}
                                for h in out_["hits"]], **({"note": out_["note"]} if out_.get("note") else {})})
        for idea in propose(query, engine, out_["hits"], cfg, HOME)["ideas"]:
            ideas.append({**idea, "engine": engine, "round": n})
        print(f"   {engine}: routed to {[r['area'] for r in out_['route']]}, "
              f"{len(out_['hits'])} hits, {len(ideas)} ideas so far")
    events.append({"seq": len(events) + 1, "event": "run_done", "summary": "demo", "stopped_because": ""})
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (folder / "ideas.json").write_text(json.dumps(ideas, indent=2))
    built = ideas[:2]
    (folder / "ledger.json").write_text(json.dumps(
        [{"name": f"{i['name']}_f", "idea": i["name"], "level": "L1", "delta": 0.01, "verified": True,
          "description": i["summary"]} for i in built]))
    (folder / "process.md").write_text("# Demo run\n\nThree retrievals, one per engine; two "
                                       "features built from the first two ideas.")

    print("3. results -> wiki: a made-up evaluation, reflected ...")
    rows = [{"eval_id": "demo_eval", "evaluated": time.time(), "variant": f"loi__{i['name']}_f",
             "kind": "feature", "name": f"{i['name']}_f", "members": [], "member_keys": [],
             "run_id": run, "verdict": v, "reason": "" if v == "PASS" else "gain below the gate",
             "gini_gain": g, "capture_gain": {"top10": g / 2}, "shap": []}
            for i, v, g in zip(built, ["PASS", "FAIL"], [0.012, -0.002])]
    ev = runs / "evaluations" / "demo_eval"
    ev.mkdir(parents=True)
    (ev / "events.jsonl").write_text(json.dumps({"seq": 1, "event": "eval_started", "features": [
        {"run_id": run, "column": r["name"]} for r in rows]}) + "\n" + json.dumps(
        {"seq": 2, "event": "eval_done"}) + "\n")
    held = evaluate.evaluation_results
    evaluate.evaluation_results = lambda ws: rows
    try:
        from types import SimpleNamespace

        for r in experiments.after_evaluation(SimpleNamespace(cfg=cfg), "demo_eval", root=wiki):
            print("  ", r["page"], *r["counted"], *r["lessons"], sep="\n     ")
    finally:
        evaluate.evaluation_results = held
    return cfg, wiki, runs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--out", default=None,
                        help="where the demo is built (default: outputs/wiki_demo at the project root)")
    parser.add_argument("--port", type=int, default=49021)
    parser.add_argument("--no-serve", action="store_true")
    args = parser.parse_args(argv)
    from agent import PROJECT_ROOT, at_project_root

    # A path you give is from where you are; the default is the project's outputs/,
    # wherever the demo is started (from src/ it once made a second outputs/ there).
    out = Path(args.out).resolve() if args.out else PROJECT_ROOT / "outputs" / "wiki_demo"
    cfg, wiki, runs = build(at_project_root(args.config), out)
    if args.no_serve:
        return
    from agent.llm_trace import trace_path
    from agent.trace_viewer import create_viewer

    print(f"the viewer: http://127.0.0.1:{args.port}/wiki  (and /wiki/ideate, /trace)")
    create_viewer(trace_path(cfg), runs, wiki, cfg).run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
