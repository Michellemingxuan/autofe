"""The viewer of the model-call trace (agent.llm_trace) and of the wiki - plain
HTML, read-only, a navigation panel on the left:

    /trace                   the runs - direction, calls, tokens, when
    /trace/run/<run_id>      the run as one conversation: each brief once, then every
                             message once, in order - on the left the user turns (the
                             runner's messages), on the right the assistant's words and
                             tool calls, each call followed by its tool result; a
                             marker per model call
    /trace/prompt/<sha>      a brief (system prompt) in full
    /wiki ...                the wiki's update records, each update, and ideation
                             (agent.wiki_viewer)

    PYTHONPATH=src python -m agent.trace_viewer
    PYTHONPATH=src python -m agent.trace_viewer --db outputs/agent/llm_traces.db --port 49020 \
        -c configs/agent.yaml      (the config: for ideation, which calls the model)

It needs nothing of the app: run it beside a live run, or on a copied file.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from flask import Flask, abort, redirect

from agent.viewer_shell import shell

__all__ = ["create_viewer", "main"]

_CSS = """
pre { white-space: pre-wrap; overflow-wrap: anywhere; font: 11.5px/1.5 var(--mono); margin: 4px 0 0; color: var(--ink2); }
details.more > summary { cursor: pointer; color: var(--accent); font-size: 11.5px; }
.bad { color: var(--r); } .ok { color: var(--g); font-weight: 600; } .no { color: var(--r); font-weight: 600; } .na { color: var(--muted); }
.step-k { font-size: 11px; color: var(--muted); margin-bottom: 4px; }
.say { white-space: pre-wrap; overflow-wrap: anywhere; margin: 4px 0; }
.idea { border-left: 3px solid var(--p); background: var(--pbg); padding: 6px 10px; margin: 4px 0; font-size: 12.5px; border-radius: 0 8px 8px 0; }
.idea ul { margin: 2px 0 0 16px; padding: 0; color: var(--ink2); }
.legend { font-size: 12px; color: var(--muted); margin: 0 0 14px; display: flex; gap: 18px; flex-wrap: wrap; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
.stats { display: flex; gap: 10px; margin: 6px 0 18px; flex-wrap: wrap; }
.stat { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 8px 14px; }
.stat b { display: block; font-size: 16px; } .stat span { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }
.conv { display: flex; flex-direction: column; gap: 6px; }
.turn { border-radius: 12px; padding: 9px 13px; font-size: 13px; min-width: 0; background: var(--panel); border: 1px solid var(--line); }
.turn .who { font-size: 10.5px; font-weight: 650; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); margin-bottom: 3px; }
.turn details > summary { cursor: pointer; }
.t-system { background: var(--soft); }
.t-user { align-self: flex-start; width: min(78%, 1150px); border-left: 3px solid var(--b); }
.t-assistant, .t-call, .t-result { align-self: flex-end; width: min(78%, 1150px); }
.t-assistant { border-right: 3px solid var(--g); }
.t-call { border-right: 3px solid var(--p); background: #fcfbff; }
.t-result { border-right: 3px solid var(--a); background: #fffdf7; width: min(74%, 1100px); }
.divider { display: flex; align-items: center; gap: 10px; color: var(--muted); font-size: 11.5px; margin: 16px 0 4px; }
.divider::before, .divider::after { content: ""; flex: 1; border-top: 1px dashed var(--line); }
@media (max-width: 900px) { .t-user, .t-assistant, .t-call, .t-result { width: 94%; } }
"""


def _when(ts: float | None) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else ""


def _num(v: Any) -> str:
    return f"{int(v):,}" if v is not None else ""


def _secs(ms: Any) -> str:
    return "" if ms is None else f"{ms / 1000:.1f} s"


def _text_of(item: dict[str, Any]) -> tuple[str, str, str]:
    """A message as (css class, label, text)."""
    kind = item.get("type") or ("message" if item.get("role") else "item")
    if kind == "function_call":
        args = item.get("arguments") or ""
        try:
            args = json.dumps(json.loads(args), indent=2)
        except (TypeError, ValueError):
            pass
        return "call_", f"call · {item.get('name', '')}", args
    if kind == "function_call_output":
        out = item.get("output")
        return "tool", "tool result", out if isinstance(out, str) else json.dumps(out, indent=2)
    content = item.get("content")
    if isinstance(content, list):
        content = "\n".join(str(c.get("text") or c.get("content") or json.dumps(c))
                            if isinstance(c, dict) else str(c) for c in content)
    role = item.get("role") or kind
    return role, role, content if isinstance(content, str) else json.dumps(item, indent=2)


def _items(raw: str | None) -> list[Any]:
    try:
        items = json.loads(raw) if raw else []
    except ValueError:
        return []
    return items if isinstance(items, list) else []


def _tool_results(run_dir: Path | None, run_id: str) -> dict[str, dict[str, Any]]:
    """Each tool call's input and result, by call id, from the run's events."""
    events = run_dir / run_id / "events.jsonl" if run_dir else None
    out: dict[str, dict[str, Any]] = {}
    if not events or not events.exists():
        return out
    for line in open(events):
        if '"tool_started"' not in line and '"tool_completed"' not in line:
            continue
        e = json.loads(line)
        slot = out.setdefault(e.get("call_id") or "", {"tool": e.get("tool")})
        if e["event"] == "tool_started":
            slot["args"] = e.get("args") or ""
        else:
            slot["output"] = e.get("output") or ""
    return out


def _verdict(tool: str, output: str) -> tuple[str, str]:
    """A tool result in a few words, and its tone (ok, no, na)."""
    try:
        r = json.loads(output)
    except (TypeError, ValueError):
        return ("ran", "na") if output else ("no result recorded", "na")
    if not isinstance(r, dict):
        return "ran", "na"
    if r.get("ok") is False:
        return "refused - " + str(r.get("error", ""))[:140], "no"
    if tool == "screen_feature":
        if r.get("verified"):
            return f"verified · Gini {r.get('gini_gain', 0):+.4f}", "ok"
        return "failed - " + str(r.get("reason", "")).splitlines()[0][:140] if r.get("reason") else "failed", "no"
    if tool in ("screen_request", "propose_new_data") and r.get("recorded"):
        return f"recorded {r.get('intent', '')}", "ok"
    if tool == "challenge_request":
        return str(r.get("status", "")), "ok" if r.get("status") == "kept" else "no"
    if tool == "report_findings":
        return "run ended", "ok"
    return "ran", "na"


def _said(text: str) -> str:
    """What the model said, as it reads best: a structured ideas answer as a list of
    ideas; long text collapsed after its opening."""
    try:
        answer = json.loads(text)
    except (TypeError, ValueError):
        answer = None
    if isinstance(answer, dict) and isinstance(answer.get("ideas"), list):
        out = [f"<div class='step-k'>answered with {len(answer['ideas'])} ideas</div>"]
        for i in answer["ideas"]:
            if not isinstance(i, dict):
                continue
            measures = "".join(f"<li>{escape(str(m))}</li>" for m in i.get("measures") or [])
            out.append(f"<div class='idea'><code>{escape(str(i.get('name', '')))}</code> · "
                       f"{escape(str(i.get('engine', '')))} · {escape(str(i.get('level', '')))} · "
                       f"{escape(str(i.get('lens', '')))}<div>{escape(str(i.get('description', '')))}</div>"
                       + (f"<ul>{measures}</ul>" if measures else "") + "</div>")
        return "".join(out)
    if len(text) <= 700:
        return f"<div class='say'>{escape(text)}</div>"
    return (f"<div class='say'>{escape(text[:700])}…</div><details class='more'><summary>all "
            f"{len(text):,} chars</summary><div class='say'>{escape(text)}</div></details>")


def _long(text: str, limit: int = 1500) -> str:
    """Text in a <pre>, collapsed after its opening when long."""
    text = text or ""
    if len(text) <= limit:
        return f"<pre>{escape(text)}</pre>"
    return (f"<pre>{escape(text[:limit])}…</pre><details class='more'><summary>all "
            f"{len(text):,} chars</summary><pre>{escape(text)}</pre></details>")


def _pretty(text: str) -> str:
    try:
        return json.dumps(json.loads(text), indent=2)
    except (TypeError, ValueError):
        return text or ""


def _call_args(arguments: str) -> str:
    """A tool call's arguments as they read best: the short ones listed, the code (or
    SQL) as code - not an escaped string."""
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        return _long(arguments)
    if not isinstance(args, dict):
        return _long(_pretty(arguments))
    code = {k: args.pop(k) for k in ("code", "sql") if isinstance(args.get(k), str) and args.get(k)}
    rest = "".join(f"<div><span class='na'>{escape(k)}</span> {escape(v if isinstance(v, str) else json.dumps(v))}</div>"
                   for k, v in args.items())
    return rest + "".join(_long(v, 2500) for v in code.values())


def _result_body(output: str) -> str:
    """A tool result as it reads best: printed output and errors as text, the other
    fields as a short JSON, collapsed when long."""
    try:
        r = json.loads(output)
    except (TypeError, ValueError):
        return _long(output or "(no result recorded)", 800)
    if not isinstance(r, dict):
        return _long(_pretty(output), 800)
    texts = {k: r.pop(k) for k in ("stdout", "error", "guide") if isinstance(r.get(k), str) and r.get(k)}
    shown = "".join(f"<div class='na'>{escape(k)}</div>{_long(v, 1200)}" for k, v in texts.items())
    return shown + (_long(json.dumps(r, indent=2), 800) if r else "")


def _conversation(rows: list[Any], prompts: dict[str, str],
                  results: dict[str, dict[str, Any]]) -> str:
    """The run as one transcript: each brief once, then every message once, in order -
    the runner's turns, a marker per model call, the agent's words and tool calls,
    each call followed by its result. A call's input is the conversation so far, so
    only what is new in it (past the last call's input and output) is shown."""
    # Every tool result by call id, in its first - full - form: later calls may have
    # seen it trimmed. The events fill in the ones no later call saw (the last).
    outputs: dict[str, str] = {k: v.get("output", "") for k, v in results.items() if v.get("output")}
    for r in rows:
        for i in _items(r["input_json"]):
            if isinstance(i, dict) and i.get("type") == "function_call_output":
                cid = i.get("call_id") or ""
                if cid and (cid not in outputs or len(str(i.get("output"))) > len(outputs[cid])):
                    outputs[cid] = i.get("output") if isinstance(i.get("output"), str) else json.dumps(i.get("output"))
    html, seen, brief = [], 0, None
    for r in rows:
        inputs, out = _items(r["input_json"]), _items(r["output_json"])
        if r["system_sha"] != brief:
            brief = r["system_sha"]
            text = prompts.get(brief or "", "")
            html.append(f"<div class='turn t-system'><details><summary class='who'>system · the "
                        f"{escape(r['stage'])} brief · {len(text):,} chars</summary>"
                        f"<pre>{escape(text)}</pre></details></div>")
        new = inputs[seen:] if len(inputs) >= seen else inputs
        seen = len(inputs) + len(out)
        for i in new:
            if not isinstance(i, dict) or i.get("type") == "function_call_output":
                continue                          # shown beside its call
            if i.get("role") == "user":
                html.append(f"<div class='turn t-user'><div class='who'>Runner (user message)</div>"
                            f"{_long(_text_of(i)[2])}</div>")
        html.append(f"<div class='divider'>model call {r['call']} · {escape(r['stage'])}"
                    f"{' · round ' + str(r['round']) if r['round'] else ''} · {_when(r['started_at'])} · "
                    f"{_secs(r['duration_ms'])} · {_num(r['input_tokens'])} → {_num(r['output_tokens'])} "
                    f"tokens{' (est.)' if r['tokens_estimated'] else ''}</div>")
        if r["outcome"] != "ok":
            html.append("<div class='turn t-assistant'><div class='who bad'>LLM model - no answer: the call "
                        "never returned</div></div>")
        for i in out:
            if not isinstance(i, dict):
                continue
            if i.get("type") == "function_call":
                cid, name = i.get("call_id") or "", i.get("name", "")
                got = outputs.get(cid, "")
                verdict, tone = _verdict(name, got)
                html.append(f"<div class='turn t-call'><div class='who'>LLM model (assistant message) → tool call · {escape(name)}</div>"
                            f"{_call_args(i.get('arguments') or '')}</div>"
                            f"<div class='turn t-result'><div class='who'>Tool (run by the runner) · {escape(name)} → "
                            f"<span class='{tone}'>{escape(verdict)}</span></div>"
                            f"{_result_body(got)}</div>")
            else:
                html.append(f"<div class='turn t-assistant'><div class='who'>LLM model (assistant message)</div>"
                            f"{_said(_text_of(i)[2] or '')}</div>")
    return "<div class='conv'>" + "".join(html) + "</div>"


def _direction(run_dir: Path | None, run_id: str) -> str:
    events = run_dir / run_id / "events.jsonl" if run_dir else None
    if events and events.exists():
        for line in open(events):
            if '"run_started"' in line:
                return json.loads(line).get("direction", "")
    return ""


def create_viewer(db: str | Path, run_dir: str | Path | None = None,
                  wiki: str | Path | None = None, cfg: Any = None) -> Flask:
    """The viewer: the model calls under /trace; with `wiki`, the wiki under /wiki
    (agent.wiki_viewer) - one navigation panel on the left of both."""
    db = Path(db)
    runs_dir = Path(run_dir) if run_dir else db.parent
    app = Flask(__name__)

    def conn() -> sqlite3.Connection:
        if not db.exists():
            abort(404, f"no trace file at {db}")
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        c.row_factory = sqlite3.Row
        return c

    def latest(n: int = 14) -> list[str]:
        if not db.exists():
            return []
        try:                                   # the runs - not the wiki's one-off calls
            return [r[0] for r in conn().execute(
                "SELECT run_id FROM llm_call WHERE run_id NOT LIKE 'wiki\\_%' ESCAPE '\\' "
                "GROUP BY run_id ORDER BY MIN(started_at) DESC LIMIT ?", (n,))]
        except sqlite3.Error:
            return []

    def page(title: str, body: str, active: str = "", run: str = "") -> str:
        return shell(title, f"<style>{_CSS}</style>{body}", active, latest(), run)

    if wiki is not None:
        from agent.wiki_viewer import register

        register(app, page, Path(wiki), runs_dir, cfg)

    @app.get("/")
    def home():
        return redirect("/trace")

    @app.get("/run/<run_id>")                  # links made before /trace
    def old_run(run_id: str):
        return redirect(f"/trace/run/{run_id}")

    @app.get("/trace")
    def index():
        rows = conn().execute(
            "SELECT run_id, COUNT(*) n, SUM(input_tokens) tin, SUM(output_tokens) tout, "
            "SUM(duration_ms) ms, MIN(started_at) first, MAX(started_at) last, "
            "MAX(tokens_estimated) est, SUM(outcome != 'ok') bad, GROUP_CONCAT(DISTINCT stage) stages "
            "FROM llm_call GROUP BY run_id ORDER BY first DESC").fetchall()
        body = [f"<div class='head'><div><div class='eyebrow'>{escape(str(db))}</div><h1>Model calls</h1>"
                f"<div class='muted'>{len(rows)} runs · every call to the model, by run</div></div>"
                "<input class='search' placeholder='Search run, direction, stage…' "
                "oninput=\"for(const r of document.querySelectorAll('tr.row'))r.style.display="
                "r.textContent.toLowerCase().includes(this.value.toLowerCase())?'':'none'\"></div>",
                "<div class='card'><table class='tbl'><thead><tr><th>Run</th><th>Direction</th><th>Stages</th>"
                "<th class='n'>Calls</th><th class='n'>Input tokens</th><th class='n'>Output tokens</th>"
                "<th class='n'>In the model</th><th>Started</th></tr></thead><tbody>"]
        for r in rows:
            bad = f" <span class='bad'>({r['bad']} unfinished)</span>" if r["bad"] else ""
            stages = "".join(f"<span class='chip'>{escape(x)}</span>" for x in (r["stages"] or "").split(",") if x)
            body.append(
                f"<tr class='row'><td><a class='mono' href='/trace/run/{escape(r['run_id'])}'>{escape(r['run_id'])}</a></td>"
                f"<td>{escape(_direction(runs_dir, r['run_id'])[:90])}</td><td>{stages}</td>"
                f"<td class='n'>{r['n']}{bad}</td><td class='n'>{_num(r['tin'])}</td>"
                f"<td class='n'>{_num(r['tout'])}{' est.' if r['est'] else ''}</td>"
                f"<td class='n'>{_secs(r['ms'])}</td><td class='mono muted'>{_when(r['first'])}</td></tr>")
        body.append("</tbody></table></div>")
        return page("Model calls", "".join(body), "/trace")

    def _header(run_id: str, rows: list[Any]) -> list[str]:
        tin = sum(r["input_tokens"] or 0 for r in rows)
        tout = sum(r["output_tokens"] or 0 for r in rows)
        direction = _direction(runs_dir, run_id)
        stats = [(len(rows), "model calls"), (f"{tin:,}", "input tokens"), (f"{tout:,}", "output tokens"),
                 (_secs(sum(r["duration_ms"] or 0 for r in rows)), "in the model"),
                 (_when(rows[0]["started_at"]), "started")]
        return [f"<div class='eyebrow'><a href='/trace'>Model calls</a> / run</div>",
                f"<h1 class='mono' style='font-size:19px'>{escape(run_id)}</h1>",
                f"<div class='muted'>{escape(direction)}</div>" if direction else "",
                "<div class='stats'>" + "".join(f"<div class='stat'><b>{v}</b><span>{k}</span></div>"
                                                for v, k in stats) + "</div>"]

    @app.get("/trace/run/<run_id>")
    def conversation(run_id: str):
        c = conn()
        rows = c.execute("SELECT * FROM llm_call WHERE run_id = ? ORDER BY call", (run_id,)).fetchall()
        if not rows:
            abort(404, f"no calls for {run_id}")
        prompts = {r["sha"]: r["text"] for r in c.execute("SELECT sha, text FROM prompts")}
        body = _header(run_id, rows)
        body.append("<div class='legend'><span><i style='background:var(--b)'></i><b>Runner</b> - the code "
                    "driving the run, writing the user messages (your direction is the first)</span>"
                    "<span><i style='background:var(--g)'></i><b>LLM model</b> - its words</span>"
                    "<span><i style='background:var(--p)'></i>its <b>tool calls</b></span>"
                    "<span><i style='background:var(--a)'></i>each <b>tool result</b>, run by the runner "
                    "and sent back to the model</span></div>")
        body.append(_conversation(rows, prompts, _tool_results(runs_dir, run_id)))
        return page(run_id, "".join(body), "/trace", run_id)

    @app.get("/trace/prompt/<sha>")
    def prompt(sha: str):
        row = conn().execute("SELECT text FROM prompts WHERE sha = ?", (sha,)).fetchone()
        if not row:
            abort(404, f"no prompt {sha}")
        return page(f"prompt {sha}", f"<div class='eyebrow'><a href='javascript:history.back()'>← back</a></div>"
                                     f"<h1>Instructions <code>{escape(sha)}</code></h1>"
                                     f"<div class='sub'>{len(row['text']):,} chars</div>"
                                     f"<div class='card' style='padding:14px 18px'><pre>{escape(row['text'])}</pre></div>",
                    "/trace")

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default="outputs/agent/llm_traces.db")
    parser.add_argument("--runs", default=None, help="the run folder, for directions; "
                                                     "default: beside the trace file")
    parser.add_argument("--wiki", default="wiki", help="the wiki, for its pages; '' for none")
    parser.add_argument("--port", type=int, default=49020)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("-c", "--config", default=None, help="the config, for ideation's model calls")
    args = parser.parse_args(argv)
    cfg = None
    if args.config:
        from agent import at_project_root
        from validation.config import load_config

        cfg = load_config(at_project_root(args.config))
    print(f"viewer on http://{args.host}:{args.port}/trace and /wiki  ({args.db})")
    create_viewer(args.db, args.runs, args.wiki or None, cfg).run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
