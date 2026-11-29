"""The wiki in the viewer (agent.trace_viewer): its update records, each update,
and ideation on it.

    /wiki                 the update records - one per commit of the wiki's own
                          repository: its status (committed, manual edit, skipped,
                          failed ...), its raw file or source, the pages it touched
    /wiki/commit/<rev>    one update as a figure: the raw material on the left, item
                          by item with its tags; the wiki pages it changed on the
                          right, a card each with the change; a line from each item
                          to each page, labelled with the keeper's operation - then
                          the full diff
    /wiki/ideate          how an idea comes out of an engine, the wiki and the
                          model's reasoning: the engine's reach, the routing, the
                          search, the ideas with the points they stand on

Plain HTML over the wiki's git repository; only ideation calls the model.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Callable

from flask import Flask, abort, jsonify, request

__all__ = ["register", "commits", "headline", "status"]


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return done.stdout if done.returncode == 0 else ""


def _kind(subject: str, body: str) -> tuple[str, str]:
    """What made a commit, and its source: a raw file, a run, an evaluation."""
    for kind, prefix in (("raw", "raw"), ("eval", "evaluation"), ("run", "run")):
        if (m := re.search(rf"^{prefix}/(\S+)", body, re.M)):
            return kind, m.group(1)
    if subject.startswith("Edits by hand"):
        return "hand", ""
    if subject.startswith(("Seed the wiki", "Update from the seed")):
        return "seed", ""
    return "other", ""


def commits(root: Path, n: int = 500) -> list[dict[str, Any]]:
    """The wiki's commits, newest first: what made each, its files and line counts."""
    out = []
    raw = _git(root, "log", f"-n{n}", "--format=\x1e%H\x1f%h\x1f%an\x1f%ct\x1f%P\x1f%s\x1f%b\x1f",
               "--numstat")
    for chunk in raw.split("\x1e")[1:]:
        full, rev, author, ts, parents, subject, body, stats = (chunk.split("\x1f") + [""] * 8)[:8]
        kind, source = _kind(subject, body)
        files = []
        for line in stats.strip().splitlines():
            parts = line.split("\t")
            if len(parts) == 3:
                a, d, name = parts
                files.append({"name": name, "add": int(a) if a.isdigit() else 0,
                              "del": int(d) if d.isdigit() else 0})
        out.append({"full": full, "rev": rev, "author": author, "ts": int(ts or 0),
                    "parent": parents.split()[0][:7] if parents.strip() else "", "subject": subject,
                    "body": body.strip(), "kind": kind, "source": source, "files": files,
                    "add": sum(f["add"] for f in files), "del": sum(f["del"] for f in files)})
    return out


def _bookkeeping(name: str) -> bool:
    """A file the harness keeps beside the pages: the catalog, the log, raw records."""
    return name in ("index.json", "log.md") or name.startswith("raw/") or name.endswith("feedback.json")


def _diff_files(diff: str) -> list[dict[str, Any]]:
    """A unified diff, file by file: its name, counts and rows - each row a hunk
    header or a line with its old and new numbers."""
    files = []
    for block in re.split(r"(?m)^diff --git ", diff)[1:]:
        lines = block.splitlines()
        name = re.search(r" b/(.+)$", lines[0])
        f = {"name": name.group(1) if name else lines[0], "rows": [], "add": 0, "del": 0, "note": ""}
        old = new = 0
        for line in lines[1:]:
            if line.startswith("@@"):
                m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)", line)
                old, new = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
                f["rows"].append(("h", "", "", line))
            elif line.startswith(("new file", "deleted file", "rename from", "rename to", "similarity")):
                f["note"] = (f["note"] + " " + line).strip()
            elif line.startswith(("index ", "--- ", "+++ ", "Binary")):
                continue
            elif line.startswith("+"):
                f["rows"].append(("a", "", new, line[1:]))
                new += 1
                f["add"] += 1
            elif line.startswith("-"):
                f["rows"].append(("d", old, "", line[1:]))
                old += 1
                f["del"] += 1
            elif line.startswith("\\"):
                continue
            else:
                f["rows"].append(("", old, new, line[1:] if line.startswith(" ") else line))
                old += 1
                new += 1
        files.append(f)
    return files


# ------------------------------------------------------------ what a commit was
_EVAL = re.compile(r"Experiment (\S+), evaluated in (\S+): (.*)", re.S)
_RUN = re.compile(r"Experiment (\S+): (.*)", re.S)


def headline(c: dict[str, Any]) -> tuple[str, str]:
    """A commit's title - what went in and what it did - and, apart, the summary
    the keeper or the reflection wrote."""
    s, src = c["subject"], c["source"]
    s = s + "…" if len(s) >= 200 else s          # cut at 200 when committed
    if c["kind"] == "raw":
        if s.startswith("Could not") or s.endswith("skipped"):
            return s, ""
        return f"Ingested raw/{src}", s
    if c["kind"] == "eval":
        m = _EVAL.match(s)
        return (f"Evaluation {src}" + (f" of run {m.group(1)}" if m else "") + " reflected into the wiki",
                m.group(3) if m else s)
    if c["kind"] == "run":
        m = _RUN.match(s)
        return f"Discovery run {src} written up", m.group(2) if m else s
    return s, ""


def status(c: dict[str, Any]) -> tuple[str, str]:
    """A commit's status in the records, and its tone."""
    if c["kind"] == "raw":
        if c["subject"].startswith("Could not"):
            return "Failed", "t-r"
        if c["subject"].endswith("skipped"):
            return "Skipped", "t-a"
        return "Committed", "t-g"
    return {"run": ("Run write-up", "t-p"), "eval": ("Evaluation", "t-p"), "hand": ("Manual Edit", "t-b"),
            "seed": ("Seed", ""), "other": ("Committed", "t-g")}[c["kind"]]


def _source(c: dict[str, Any]) -> str:
    if c["kind"] == "raw":
        return f"raw/{c['source']}"
    if c["kind"] == "eval":
        m = _EVAL.match(c["subject"])
        return f"evaluation {c['source']}" + (f" · run {m.group(1)}" if m else "")
    return {"run": f"run {c['source']}", "hand": "Hand edit outside raw/",
            "seed": "The seed in the code"}.get(c["kind"], c["subject"][:60])


def _pages(c: dict[str, Any]) -> list[str]:
    return [f["name"] for f in c["files"] if not _bookkeeping(f["name"])]


# ------------------------------------------------------------ the figure's parts
_OPS = {"point_added": "+ add_point", "points_merged": "⇄ merge_points", "point_updated": "✎ update_point",
        "point_removed": "− remove_point", "created": "+ create_page", "added": "+ add_to_page",
        "changed": "✎ change_in_page", "deleted": "− delete_from_page", "moved": "→ move_page",
        "removed": "− delete_page"}
_RANK = ["created", "points_merged", "point_updated", "point_removed", "point_added", "changed", "added",
         "deleted", "moved", "removed"]
_HEX = {"t-g": "#16a34a", "t-p": "#7c3aed", "t-a": "#ea580c", "t-b": "#2563eb", "t-r": "#dc2626", "": "#94a3b8"}
_FRONT = re.compile(r"^(---\s*$|[a-z_]+:\s)")
_KP = re.compile(r"^(\s*)- \[(kp-\d+)\](?: \((\+\d+/-\d+)\))? ?")


def _plain(line: str) -> str:
    """A diff line as a card shows it: a point's id and counts up front, no bullet."""
    line = _KP.sub(lambda m: m.group(2) + (f" ({m.group(3)})" if m.group(3) else "") + " · ", line)
    return re.sub(r"^\s*[-*] ", "• ", line).replace("**", "").strip()


def _added(f: dict[str, Any]) -> str:
    return "\n".join(t for k, _, _, t in f["rows"] if k == "a")


def _close(item_words: set[str], f: dict[str, Any]) -> bool:
    """Whether a file's added lines carry an item's words: half a line's words, or more."""
    from agent.wiki import _words

    for line in _added(f).splitlines():
        w = set(_words(line))
        if len(w) >= 3 and len(w & item_words) / len(w) >= 0.5:
            return True
    return False


def _snippet(f: dict[str, Any], case: bool) -> tuple[list[tuple[str, str]], int]:
    """What a page card shows of its change - (kind, line) pairs, kind '', 'a', 'd'
    or a label - and how many changed lines it leaves out."""
    if "new file" in f["note"]:
        text = _added(f)
        body = text.split("\n---", 1)[-1] if text.startswith("---") else text
        if case:
            out = []
            for sec in ("Key points", "Patterns"):
                m = re.search(rf"^## {sec}\s*\n+((?:.+\n?)+?)(?:\n|$)", body, re.M)
                first = next((ln for ln in (m.group(1).splitlines() if m else []) if ln.strip()), "")
                if first:
                    out.append((sec, _plain(first)))
            if out:
                return out, 0
        lines: list[str] = []
        for ln in body.splitlines():
            if ln.startswith("  ") and lines:
                lines[-1] += " " + ln.strip()
            elif ln.strip() and not ln.startswith("#"):
                lines.append(ln)
        return [("a", _plain(ln)) for ln in lines[:3]], max(0, len(lines) - 3)
    rows: list[tuple[str, str]] = []
    for k, _, _, t in f["rows"]:
        if k == "h" or not t.strip() or _FRONT.match(t):
            continue
        if t.startswith("  ") and rows and rows[-1][0] == k:       # a point's next line: one line
            rows[-1] = (k, rows[-1][1] + " " + t.strip())
        else:
            rows.append((k, t))
    changed = [i for i, (k, _) in enumerate(rows) if k in ("a", "d")]
    if not changed:
        return [], 0
    first = changed[0]
    out = [("", _plain(rows[first - 1][1]))] if first > 0 and rows[first - 1][0] == "" else []
    shown = changed[:4]
    out += [(rows[i][0], _plain(rows[i][1])) for i in shown]
    return out, len(changed) - len(shown)


def update(wiki: Path, c: dict[str, Any], files: list[dict[str, Any]]) -> dict[str, Any]:
    """One update as the figure draws it: the source (its items), the page cards, and
    the edges between them - each with its tone and label."""
    from agent.wiki import frontmatter

    pages = [f for f in files if not _bookkeeping(f["name"])]
    items: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    head: dict[str, str] = {}
    ops: dict[str, list[str]] = {}
    _, summary = headline(c)
    if c["kind"] == "raw":
        from agent.raw_items import items as raw_items
        from agent.wiki import _words

        text = _git(wiki, "show", f"{c['full']}:raw/{c['source']}")
        meta, found = raw_items(text)
        state = json.loads(_git(wiki, "show", f"{c['full']}:raw/.ingested.json") or "{}")
        for e in state.get(c["source"], {}).get("edits", []):
            ops.setdefault(f"{e['page']}.md", []).append(e["op"])
        log = next((_added(f) for f in files if f["name"] == "log.md"), "")
        left_out = dict(re.findall(r"item (\d+) left out: (.*)", log))
        digest = hashlib.sha256(text.encode()).hexdigest()
        head = {"eyebrow": f"Raw material · wiki/raw/{c['source']}", "name": c["source"].rsplit("/", 1)[-1],
                "badge": f"sha256: {digest[:4]}…{digest[-4:]}", "origin": meta.get("source", "")}
        cycle = ["t-g", "t-p", "t-b"]
        for n, i in enumerate(found):
            tone = "t-a" if i.kind == "case" else "" if i.kind == "note" else cycle[n % 3]
            label = (f"CASE · {i.case_id}" if i.kind == "case" else "NOTE" if i.kind == "note"
                     else "KB_POINT · " + ", ".join(t.rsplit("/", 1)[-1] for t in i.tags))
            items.append({"badge": label, "tone": tone,
                          "text": " ".join(re.sub(r"(?m)^\s*[-*] ", "• ", i.text).split()),
                          "note": f"left out: {left_out[str(i.n)]}" if str(i.n) in left_out else ""})
            if i.kind == "case" and i.case_id:
                mine = [j for j, f in enumerate(pages)
                        if f["name"].rsplit("/", 1)[-1].lower() == f"{i.case_id.lower()}.md"]
            else:
                words = set(_words(i.text))
                area = [j for j, f in enumerate(pages) if "/cases/" not in f["name"]
                        and (not i.tags or any(f["name"].startswith(f"domains/{t}/") for t in i.tags))]
                mine = [j for j in area if _close(words, pages[j])] or (area if i.tags else [])
            for j in mine:
                these = ops.get(pages[j]["name"], [])
                op = min(these, key=lambda o: _RANK.index(o) if o in _RANK else 99) if these else (
                    "created" if "new file" in pages[j]["note"] else "changed")
                edges.append({"s": n, "d": j, "tone": tone, "label": _OPS.get(op, op)})
        # A cases summary is made again from its cases by code: from each case page beside it.
        for j, f in enumerate(pages):
            if f["name"].endswith("/cases/summary.md"):
                folder = f["name"].rsplit("/", 1)[0]
                edges += [{"s": k, "d": j, "tone": "t-a", "label": "↻ auto-regen", "regen": True}
                          for k, g in enumerate(pages) if k != j and g["name"].startswith(folder + "/")]
    elif c["kind"] == "eval":
        fb = next((f["name"] for f in files if f["name"].endswith("feedback.json")), None)
        new: dict[str, Any] = {}
        if fb:
            now = json.loads(_git(wiki, "show", f"{c['full']}:{fb}") or "{}")
            was = json.loads(_git(wiki, "show", f"{c['full']}^:{fb}") or "{}") if c["parent"] else {}
            new = {k: v for k, v in now.items() if k not in was}
        m = _EVAL.match(c["subject"])
        head = {"eyebrow": f"Evaluation · {c['source']}", "name": f"evaluation {c['source']}",
                "badge": f"run {m.group(1)}" if m else "", "origin": ""}
        for key, v in new.items():
            cited = v.get("points") or []
            good = v["verdict"] == "PASS"
            items.append({"badge": f"{v['verdict']} · feature", "tone": "t-g" if good else "t-r",
                          "text": f"{key.split(':', 2)[-1]} - from the idea {v.get('idea')}; "
                                  + (f"it cited {', '.join(cited)}" if cited else "it cited no points"),
                          "note": ""})
            edges += [{"s": len(items) - 1, "d": j, "tone": "t-g" if good else "t-r",
                       "label": "+1 helpful" if good else "+1 harmful"}
                      for j, f in enumerate(pages)
                      if any(f"[{p}]" in t for p in cited for k, _, _, t in f["rows"] if k in ("a", "d"))]
        items.append({"badge": "REFLECTION", "tone": "t-a", "text": summary, "note": ""})
        edges += [{"s": len(items) - 1, "d": j, "tone": "t-a",
                   "label": "+ lessons" if f["name"].endswith("/lessons.md") else "✎ revise"}
                  for j, f in enumerate(pages) if f["name"].startswith("experiments/")]
    else:
        head = {"eyebrow": {"run": "Discovery run", "hand": "Edits by hand", "seed": "The seed"}.get(c["kind"], "Commit"),
                "name": {"run": f"run {c['source']}", "hand": "outside raw/",
                         "seed": "agent/wiki_seed"}.get(c["kind"], c["rev"]),
                "badge": "", "origin": ""}
        tone = {"run": "t-p", "hand": "t-b"}.get(c["kind"], "")
        items.append({"badge": {"run": "RUN", "hand": "BY HAND", "seed": "SEED"}.get(c["kind"], "COMMIT"),
                      "tone": tone, "text": summary or c["subject"], "note": ""})
        edges += [{"s": 0, "d": j, "tone": tone, "label": "+ write-up" if c["kind"] == "run" else "✎ edit"}
                  for j in range(len(pages))]

    cards = []
    for j, f in enumerate(pages):
        name = f["name"]
        at = f"{c['full']}^" if "deleted" in f["note"] else c["full"]
        meta, _ = frontmatter(_git(wiki, "show", f"{at}:{name}"))
        case = "/cases/" in name and not name.endswith("/summary.md")
        these = ops.get(name, [])
        if "deleted" in f["note"]:
            badge = ("Deleted", "t-r")
        elif name.endswith("/cases/summary.md"):
            badge = ("Auto-Regenerated", "t-a")
        elif "new file" in f["note"]:
            badge = ("Created", "t-a")
        elif "points_merged" in these:
            badge = ("Merged", "t-p")
        elif c["kind"] == "eval" and not name.startswith("experiments/"):
            badge = ("Counts updated", "t-b")
        elif c["kind"] == "eval":
            badge = ("Revised", "t-p")
        else:
            badge = ("Modified", "t-g")
        lines, more = _snippet(f, case)
        cards.append({"path": name.removeprefix("domains/"), "title": meta.get("title") or name.rsplit("/", 1)[-1],
                      "badge": badge, "lines": lines, "more": more, "regen": name.endswith("/cases/summary.md"),
                      "linked": any(e["d"] == j for e in edges)})
    # Cards in the order of the items that reach them; a summary after its cases.
    first = {j: min((e["s"] for e in edges if e["d"] == j and not e.get("regen")), default=99)
             for j in range(len(pages))}
    for e in edges:                            # a regen edge's source is a case card: just below it
        if e.get("regen"):
            first[e["d"]] = min(first[e["d"]], first[e["s"]] + 0.5) if first[e["d"]] < 99 else first[e["s"]] + 0.5
    order = sorted(range(len(pages)), key=lambda j: (first[j], j))
    return {"head": head, "items": items, "cards": cards, "edges": edges, "order": order, "pages": pages}


# ------------------------------------------------------------ the pages' looks
CSS = """
.recs td.details { text-align: right; } .recs tr.more td { background: #fbfcfd; padding: 14px 20px 16px; }
.recs tr.more .log b { font-weight: 650; } .recs tr.more .files { margin-top: 8px; font-size: 12.5px; color: var(--muted); }
.recs tr.more .files a { margin-left: 10px; font-weight: 600; }
.recs .src { font: 12.5px var(--mono); color: var(--ink2); } .recs .ts { font: 12.5px var(--mono); color: var(--muted); }
.recs .rev { font: 600 12.5px var(--mono); color: var(--ink); }
.canvas { position: relative; border: 1px solid var(--line); border-radius: 14px; padding: 22px 26px 26px;
  background-color: #f8fafc; background-image: radial-gradient(#d5dde7 1px, transparent 1px); background-size: 16px 16px; }
.canvas .cols { display: grid; grid-template-columns: minmax(280px, 520px) minmax(380px, 1fr); column-gap: 150px; position: relative; z-index: 1; }
.canvas .eyebrow { margin-bottom: 10px; } .canvas .eyebrow small { text-transform: none; letter-spacing: 0; font-weight: 500; }
.srccard { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; box-shadow: 0 1px 3px rgba(15,23,42,.06); }
.srccard .top { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 13px 16px; border-bottom: 1px solid var(--line2); }
.srccard .top b { font: 600 13px var(--mono); } .srccard .origin { padding: 8px 16px 0; font-size: 12px; color: var(--muted); }
.srccard .its { padding: 14px 16px; display: flex; flex-direction: column; gap: 12px; }
.it { position: relative; background: #f8fafc; border: 1px solid var(--line); border-radius: 10px; padding: 11px 14px 12px; }
.it .badge { font: 600 11.5px var(--mono); border-radius: 6px; padding: 0 7px; margin-bottom: 6px; }
.it .tx { font-size: 13px; color: var(--ink2); display: -webkit-box; -webkit-line-clamp: 4; -webkit-box-orient: vertical; overflow: hidden; }
.it .nt { font-size: 12px; color: var(--a); margin-top: 4px; }
.dot { position: absolute; width: 12px; height: 12px; border-radius: 50%; background: #fff; border: 2px solid currentColor; top: 50%; margin-top: -6px; }
.dot::after { content: ""; position: absolute; inset: 2px; border-radius: 50%; background: currentColor; }
.it .dot { right: -7px; } .pg .dot.in { left: -7px; } .pg .dot.right { right: -7px; }
.pgs { display: flex; flex-direction: column; gap: 16px; }
.pg { position: relative; background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 13px 16px 14px;
  box-shadow: 0 1px 3px rgba(15,23,42,.06), 4px 4px 0 -1px #eef2f6; }
.pg.regen { border: 1.5px dashed #f0b27a; box-shadow: none; } .pg.unlinked { opacity: .82; }
.pg .p1 { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
.pg .path { font: 12px var(--mono); color: var(--muted); overflow-wrap: anywhere; }
.pg .badge { font-size: 11.5px; font-weight: 600; border-radius: 6px; }
.pg h3 { font-size: 15px; margin: 6px 0 10px; font-weight: 650; }
.pg .chg { background: #f8fafc; border: 1px solid var(--line); border-radius: 10px; padding: 8px 10px; display: flex; flex-direction: column; gap: 6px; }
.pg .ln { font: 12px/1.55 var(--mono); padding: 3px 8px; border-radius: 6px; color: var(--muted); overflow-wrap: anywhere; }
.pg .ln.a { background: var(--gbg); border: 1px solid var(--gbd); color: #14532d; }
.pg .ln.d { background: var(--rbg); border: 1px solid var(--rbd); color: var(--r); text-decoration: line-through; }
.pg .ln.k { font-family: var(--sans); font-size: 13px; color: var(--ink2); } .pg .ln.k b { font-weight: 650; }
.pg .ln.k b.kp { color: var(--b); } .pg .ln.k b.pt { color: #9a3412; }
.pg .more { font-size: 12px; color: var(--muted); padding: 0 8px; } .pg .lone { font-size: 12px; color: var(--muted); margin-top: 6px; }
svg.edges { position: absolute; inset: 0; pointer-events: none; z-index: 0; overflow: visible; }
.labels { position: absolute; inset: 0; pointer-events: none; z-index: 2; }
.elabel { position: absolute; transform: translate(-50%, -50%); font: 600 11.5px var(--mono); background: #fff;
  border: 1.5px solid currentColor; border-radius: 999px; padding: 2px 10px; white-space: nowrap; }
.fulldiff details.file { border: 1px solid var(--line); border-radius: 10px; margin: 0 0 10px; overflow: hidden; background: var(--panel); }
.fulldiff summary { list-style: none; cursor: pointer; display: flex; justify-content: space-between; padding: 9px 14px;
  background: #fbfcfd; font: 12px var(--mono); } .fulldiff summary::-webkit-details-marker { display: none; }
.fulldiff .add { color: var(--g); } .fulldiff .del { color: var(--r); }
table.diff { border-collapse: collapse; width: 100%; font: 12px/20px var(--mono); table-layout: fixed; border-top: 1px solid var(--line); }
table.diff td { padding: 0 10px; vertical-align: top; } table.diff td.n { width: 50px; text-align: right; color: var(--muted); user-select: none; }
table.diff td.c { white-space: pre-wrap; overflow-wrap: anywhere; }
table.diff tr.a td.c { background: #e6ffec; } table.diff tr.a td.n { background: #ccffd8; }
table.diff tr.d td.c { background: #ffebe9; } table.diff tr.d td.n { background: #ffd7d5; }
table.diff tr.h td { background: var(--bbg); color: var(--muted); }
.meta { display: flex; gap: 16px; flex-wrap: wrap; color: var(--muted); font-size: 12.5px; margin: 6px 0 18px; }
.meta .mono { color: var(--ink2); }
"""

_DRAW = """
<script>
(function () {
  const canvas = document.querySelector('.canvas');
  if (!canvas) return;
  const EDGES = JSON.parse(canvas.dataset.edges);
  const svg = canvas.querySelector('svg.edges'), labels = canvas.querySelector('.labels');
  function centre(el, box) {
    const r = el.getBoundingClientRect();
    return [r.left + r.width / 2 - box.left, r.top + r.height / 2 - box.top];
  }
  function draw() {
    const box = canvas.getBoundingClientRect();
    svg.setAttribute('width', box.width); svg.setAttribute('height', box.height);
    svg.innerHTML = ''; labels.innerHTML = '';
    for (const e of EDGES) {
      const a = canvas.querySelector(e.regen ? `.pg[data-j="${e.s}"] .dot.right` : `.it[data-n="${e.s}"] .dot`);
      const b = canvas.querySelector(e.regen ? `.pg[data-j="${e.d}"] .dot.right` : `.pg[data-j="${e.d}"] .dot.in`);
      if (!a || !b) continue;
      const [x1, y1] = centre(a, box), [x2, y2] = centre(b, box);
      const bend = e.regen ? 70 : (x2 - x1) / 2;
      const c1 = [x1 + bend, y1], c2 = e.regen ? [x2 + bend, y2] : [x2 - bend, y2];
      const p = document.createElementNS('http://www.w3.org/2000/svg', 'path');
      p.setAttribute('d', `M${x1},${y1} C${c1[0]},${c1[1]} ${c2[0]},${c2[1]} ${x2},${y2}`);
      p.setAttribute('fill', 'none'); p.setAttribute('stroke', e.color); p.setAttribute('stroke-width', '2');
      if (e.regen) p.setAttribute('stroke-dasharray', '6 5');
      svg.appendChild(p);
      const mx = (x1 + 3 * c1[0] + 3 * c2[0] + x2) / 8, my = (y1 + 3 * c1[1] + 3 * c2[1] + y2) / 8;
      const l = document.createElement('div');
      l.className = 'elabel'; l.textContent = e.label; l.style.color = e.color;
      l.style.left = mx + 'px'; l.style.top = my + 'px';
      labels.appendChild(l);
    }
  }
  draw(); addEventListener('resize', draw); document.fonts && document.fonts.ready.then(draw);
})();
</script>
"""

_RECORDS_JS = """
<script>
(function () {
  let on = 'All';
  const q = document.querySelector('.search');
  function apply() {
    const s = q.value.toLowerCase();
    for (const r of document.querySelectorAll('tr.row')) {
      const show = (on === 'All' || r.dataset.status === on)
        && (r.textContent.toLowerCase().includes(s) || r.dataset.find.includes(s));
      r.style.display = show ? '' : 'none';
      if (!show) { r.nextElementSibling.hidden = true; r.querySelector('.btn').textContent = 'Details ▾'; }
    }
  }
  for (const p of document.querySelectorAll('.pill')) p.onclick = () => {
    document.querySelectorAll('.pill').forEach(x => x.classList.remove('on'));
    p.classList.add('on'); on = p.dataset.s; apply();
  };
  q.oninput = apply;
  for (const b of document.querySelectorAll('tr.row .btn')) b.onclick = () => {
    const m = b.closest('tr').nextElementSibling;
    m.hidden = !m.hidden; b.textContent = m.hidden ? 'Details ▾' : 'Hide ▴';
  };
})();
</script>
"""


def register(app: Flask, page: Callable[..., str], wiki: Path, runs_dir: Path, cfg: Any = None) -> None:
    """The wiki's pages on the viewer app; `page(title, body, active)` wraps a body
    in the viewer's shell."""

    def badge(text: str, tone: str) -> str:
        return f"<span class='badge {tone}'>{escape(text)}</span>"

    @app.get("/wiki")
    def wiki_records():
        found = commits(wiki)
        state: dict[str, Any] = {}
        try:
            state = json.loads((wiki / "raw" / ".ingested.json").read_text())
        except (OSError, ValueError):
            pass
        statuses = [status(c)[0] for c in found]
        pills = ["All"] + [s for s in ("Committed", "Run write-up", "Evaluation", "Manual Edit", "Skipped",
                                       "Failed", "Seed") if s in statuses]
        rows = []
        for c in found:
            st, tone = status(c)
            pages = _pages(c)
            _, summary = headline(c)
            log = summary or c["subject"]
            if st == "Failed":
                log = state.get(c["source"], {}).get("error") or c["subject"]
            chips = "".join(f"<span class='chip' title='{escape(p)}'>{escape(p.rsplit('/', 1)[-1])}</span>"
                            for p in pages)
            link = (f"<a href='/wiki/commit/{c['rev']}'>Open in Wiki Updates →</a>"
                    if pages or c["kind"] == "raw" else "")
            find = " ".join([c["full"], c["subject"], *[f["name"] for f in c["files"]]]).lower()
            rows.append(
                f"<tr class='row' data-status='{escape(st)}' data-find='{escape(find)}'>"
                f"<td class='rev'>{c['rev'] if pages else '—'}</td><td>{badge(st, tone)}</td>"
                f"<td class='src'>{escape(_source(c))}</td>"
                f"<td>{f'{len(pages)} page' + ('s' if len(pages) != 1 else '') if pages else '—'}</td>"
                f"<td class='ts'>{datetime.fromtimestamp(c['ts']):%b %-d, %H:%M}</td>"
                f"<td class='details'><button class='btn'>Details ▾</button></td></tr>"
                f"<tr class='more' hidden><td colspan='6'><div class='log'><b>Commit Message / Log:</b> "
                f"{escape(log)}</div>"
                + (f"<div class='files'>Affected files: {chips} {link}</div>" if chips else
                   f"<div class='files'>No wiki page changed. {link}</div>")
                + "</td></tr>")
        body = (f"<div class='head'><div><div class='eyebrow'>wiki/log.md &amp; raw/.ingested.json</div>"
                f"<h1>Wiki Update Records</h1></div>"
                f"<input class='search' placeholder='Search hash, file, message…'></div>"
                "<div class='pills'>" + "".join(
                    f"<button class='pill{' on' if p == 'All' else ''}' data-s='{escape(p)}'>"
                    f"{escape(p)}{f' ({len(found)})' if p == 'All' else ''}</button>" for p in pills) + "</div>"
                "<div class='card recs'><table class='tbl'><thead><tr><th>Commit</th><th>Status</th>"
                "<th>Raw file / source</th><th>Affected pages</th><th>Timestamp</th>"
                "<th style='text-align:right'>Details</th></tr></thead><tbody>"
                + ("".join(rows) or "<tr><td colspan='6' class='muted'>No updates yet.</td></tr>")
                + "</tbody></table></div>" + _RECORDS_JS)
        return page("Wiki update records", f"<style>{CSS}</style>{body}", "/wiki")

    @app.get("/wiki/commit/<rev>")
    def wiki_commit(rev: str):
        if not re.fullmatch(r"[0-9a-f]{4,40}", rev):
            abort(404)
        c = next((c for c in commits(wiki) if c["full"].startswith(rev)), None)
        if c is None:
            abort(404, f"no commit {rev}")
        files = _diff_files(_git(wiki, "show", "--format=", "-M", "-U3", c["full"]))
        files.sort(key=lambda f: _bookkeeping(f["name"]))
        u = update(wiki, c, files)
        title, summary = headline(c)
        st, tone = status(c)
        said = {"raw": "The keeper's message", "run": "The reflection", "eval": "The reflection"}

        def item(n: int, i: dict[str, Any]) -> str:
            return (f"<div class='it' data-n='{n}'>{badge(i['badge'], i['tone'])}"
                    f"<div class='tx' title='{escape(i['text'])}'>{escape(i['text'])}</div>"
                    + (f"<div class='nt'>{escape(i['note'])}</div>" if i["note"] else "")
                    + f"<span class='dot' style='color:{_HEX[i['tone']]}'></span></div>")

        def card(j: int) -> str:
            k = u["cards"][j]
            regen_dot = any(e.get("regen") and j in (e["s"], e["d"]) for e in u["edges"])
            into = [e for e in u["edges"] if e["d"] == j and not e.get("regen")]
            tone = _HEX[into[0]["tone"]] if into else "#94a3b8"
            lines = "".join(
                f"<div class='ln k'><b class='{'kp' if kind == 'Key points' else 'pt'}'>{escape(kind)}:</b> "
                f"{escape(text)}</div>" if kind not in ("", "a", "d") else
                f"<div class='ln {kind}'>{'+ ' if kind == 'a' else '− ' if kind == 'd' else ''}{escape(text)}</div>"
                for kind, text in k["lines"])
            more = (f"<div class='more'>+{k['more']} more changed line{'s' if k['more'] != 1 else ''} · "
                    f"<a href='#f{escape(u['pages'][j]['name'])}'>full diff ↓</a></div>" if k["more"] else "")
            return (f"<div class='pg{' regen' if k['regen'] else ''}{'' if k['linked'] else ' unlinked'}' data-j='{j}'>"
                    + (f"<span class='dot in' style='color:{tone}'></span>" if into else "")
                    + (f"<span class='dot right' style='color:{_HEX['t-a']}'></span>" if regen_dot else "")
                    + f"<div class='p1'><span class='path'>{escape(k['path'])}</span>{badge(*k['badge'])}</div>"
                    f"<h3>{escape(k['title'])}</h3>"
                    + (f"<div class='chg'>{lines}{more}</div>" if lines else "")
                    + ("" if k["linked"] else "<div class='lone'>edited by the keeper alongside - links, index</div>")
                    + "</div>")

        h = u["head"]
        edges = [{**e, "color": _HEX[e["tone"]]} for e in u["edges"]]
        figure = (
            f"<div class='canvas' data-edges='{escape(json.dumps(edges))}'><svg class='edges'></svg>"
            f"<div class='labels'></div><div class='cols'><div>"
            f"<div class='eyebrow'>{escape(h['eyebrow'])}</div><div class='srccard'><div class='top'>"
            f"<b>{escape(h['name'])}</b>{badge(h['badge'], 't-g') if h['badge'] else ''}</div>"
            + (f"<div class='origin'>{escape(h['origin'])}</div>" if h.get("origin") else "")
            + "<div class='its'>" + "".join(item(n, i) for n, i in enumerate(u["items"])) + "</div></div></div>"
            f"<div><div class='eyebrow'>Affected wiki pages <small>(1 page = 1 card)</small></div><div class='pgs'>"
            + ("".join(card(j) for j in u["order"]) or "<div class='muted'>No wiki page changed.</div>")
            + "</div></div></div></div>")
        diffs = []
        for f in files:
            rows = "".join(
                f"<tr class='{k}'><td class='n'>{o}</td><td class='n'>{n}</td>"
                f"<td class='c'>{'+' if k == 'a' else '-' if k == 'd' else ' ' if k == '' else ''}"
                f"{escape(text)}</td></tr>" for k, o, n, text in f["rows"])
            diffs.append(f"<details class='file' id='f{escape(f['name'])}'><summary><span>{escape(f['name'])}"
                         f"{' · <span class=muted>bookkeeping</span>' if _bookkeeping(f['name']) else ''}</span>"
                         f"<span><span class='add'>+{f['add']}</span> <span class='del'>−{f['del']}</span></span>"
                         f"</summary><table class='diff'><colgroup><col style='width:50px'><col style='width:50px'>"
                         f"<col></colgroup>{rows}</table></details>")
        body = (f"<div class='eyebrow'><a href='/wiki'>Wiki update records</a> / update</div>"
                f"<h1>{escape(title)} {badge(st, tone)}</h1>"
                + (f"<div class='muted' style='max-width:980px'><b style='color:var(--ink2)'>"
                   f"{said.get(c['kind'], 'Message')}:</b> {escape(summary)}</div>" if summary else "")
                + f"<div class='meta'><span>{escape(c['author'])}</span>"
                  f"<span>{datetime.fromtimestamp(c['ts']):%b %-d, %Y, %H:%M}</span>"
                  f"<span>commit <span class='mono'>{c['rev']}</span></span>"
                + (f"<span>parent <a class='mono' href='/wiki/commit/{c['parent']}'>{c['parent']}</a></span>"
                   if c["parent"] else "") + "</div>"
                + figure
                + f"<h2>Full diff <span class='muted' style='font-weight:400;font-size:13px'>{len(files)} files · "
                  f"<span style='color:var(--g)'>+{sum(f['add'] for f in files)}</span> "
                  f"<span style='color:var(--r)'>−{sum(f['del'] for f in files)}</span></span></h2>"
                + f"<div class='fulldiff'>{''.join(diffs)}</div>" + _DRAW)
        return page(title[:60], f"<style>{CSS}</style>{body}", "/wiki")

    # ------------------------------------------------------------ ideation
    wiki_cfg = getattr(getattr(cfg, "agent", None), "wiki", None)

    def _home() -> str:
        return getattr(wiki_cfg, "domain", "") or ""

    def _access(home: str) -> Any:
        from agent.wiki import Access

        return Access(home=home or None, model=getattr(getattr(cfg, "run", None), "name", None),
                      cross_domain_cases=getattr(wiki_cfg, "cross_domain_cases", "summary"))

    @app.get("/wiki/ideate")
    def wiki_ideate():
        from agent.engines import engines
        from agent.retrieve import REACH
        from agent.wiki import pages

        areas = sorted({p.domain for p in pages(wiki).values() if p.kind == "subdomain"})
        home = _home()
        if home and home not in areas:
            areas.insert(0, home)
        info = {k: {"title": v.get("title", k), "question": v.get("question", ""),
                    "reach": REACH.get(k, REACH["others"])} for k, v in engines().items()}
        model = getattr(getattr(getattr(cfg, "agent", None), "llm", None), "model", "") \
            or "none - start the viewer with -c <config>"
        body = (f"<div class='head'><div><div class='eyebrow'>engine + wiki + model reasoning</div>"
                f"<h1>Ideation</h1><div class='muted' style='max-width:980px'>How an idea comes out: the "
                f"engine decides where in the wiki to look; the model routes the query and widens its "
                f"words; a keyword search ranks the knowledge points by them and by how features drawn "
                f"from them fared; the model reasons through the engine's move from those points to "
                f"ideas, each citing the points it stands on.</div></div></div>"
                + IDEATE_HTML.replace("__ENGINES__", escape(json.dumps(info)))
                             .replace("__AREAS__", "".join(f"<option{' selected' if a == home else ''}>"
                                                            f"{escape(a)}</option>" for a in areas))
                             .replace("__MODEL__", escape(model))
                + IDEATE_JS)
        return page("Ideation", f"<style>{CSS}{IDEATE_CSS}</style>{body}", "/wiki/ideate")

    @app.post("/wiki/api/retrieve")
    def api_retrieve():
        from agent.retrieve import retrieve

        q = request.get_json(force=True) or {}
        return jsonify(retrieve(str(q.get("query", "")), str(q.get("engine", "")),
                                _access(str(q.get("home") or _home())), cfg, wiki))

    @app.post("/wiki/api/propose")
    def api_propose():
        from agent import retrieve as r

        q = request.get_json(force=True) or {}
        if cfg is None and r.PROPOSER is None:
            return jsonify({"ok": False, "error": "no config: start the viewer with -c <config> (the "
                                                  "server does) for the model to reason"})
        try:
            return jsonify(r.propose(str(q.get("query", "")), str(q.get("engine", "")), q.get("hits") or [],
                                     cfg, str(q.get("home") or _home()), int(q.get("n") or 2)))
        except Exception as exc:  # noqa: BLE001 - shown on the page
            return jsonify({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


IDEATE_CSS = """
.flowstrip { display: flex; align-items: center; gap: 8px; margin: 4px 0 18px; flex-wrap: wrap; }
.flowstrip .st { background: var(--panel); border: 1px solid var(--line); border-radius: 999px; padding: 5px 13px;
  font-size: 12.5px; color: var(--muted); display: flex; align-items: center; gap: 7px; }
.flowstrip .st i { width: 8px; height: 8px; border-radius: 50%; background: #cbd5e1; }
.flowstrip .st.run i { background: var(--a); animation: pulse 1s infinite; } .flowstrip .st.done i { background: var(--g); }
.flowstrip .st.done, .flowstrip .st.run { color: var(--ink); } .flowstrip .ar { color: #cbd5e1; }
@keyframes pulse { 50% { opacity: .3; } }
.ide { display: grid; grid-template-columns: 340px minmax(0, 1fr); gap: 22px; align-items: start; }
.form { padding: 16px; position: sticky; top: 16px; }
.form label { display: block; font-size: 11px; font-weight: 600; color: var(--muted); letter-spacing: .06em;
  text-transform: uppercase; margin: 14px 0 6px; } .form label:first-child { margin-top: 0; }
.engs { display: flex; flex-direction: column; gap: 6px; }
.eng { border: 1px solid var(--line); border-radius: 10px; padding: 8px 11px; cursor: pointer; background: var(--panel); }
.eng b { font-size: 13px; } .eng div { font-size: 12px; color: var(--muted); }
.eng.on { border-color: var(--ink); box-shadow: inset 0 0 0 1px var(--ink); }
.form textarea, .form select { width: 100%; font: inherit; border: 1px solid var(--line); border-radius: 10px;
  padding: 8px 11px; background: var(--panel); } .form textarea { min-height: 76px; resize: vertical; }
.form .go { margin-top: 14px; width: 100%; } .form .model { font-size: 12px; color: var(--muted); margin-top: 8px; }
.steps { display: flex; flex-direction: column; gap: 14px; }
.step { padding: 14px 18px 16px; } .step.wait { opacity: .5; }
.step .sh { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
.step .num { width: 24px; height: 24px; border-radius: 50%; background: var(--soft); display: grid; place-items: center;
  font: 700 12px var(--sans); color: var(--ink2); } .step.done .num { background: var(--ink); color: #fff; }
.step .sh b { font-size: 14.5px; } .step .sh .who { margin-left: auto; }
.step .lead { font-size: 13px; color: var(--ink2); margin: 4px 0 8px; }
.areas { display: flex; flex-wrap: wrap; gap: 6px; } .area { font: 12px var(--mono); border: 1px solid var(--line);
  border-radius: 8px; padding: 3px 9px; color: var(--muted); background: var(--panel); }
.area.on { border-color: var(--b); color: var(--b); background: var(--bbg); font-weight: 600; }
.why { font-size: 13px; margin: 3px 0; } .why code { color: var(--b); }
.kw { display: inline-block; background: var(--pbg); color: var(--p); border: 1px solid var(--pbd); border-radius: 999px;
  padding: 1px 10px; font-size: 12px; margin: 3px 6px 0 0; }
table.hits td { font-size: 12.5px; padding: 8px 12px; } table.hits td.id { font: 600 12px var(--mono); white-space: nowrap; }
table.hits tr.cited td { background: #f5f9ff; } table.hits tr.cited td.id { color: var(--b); }
table.hits .pth { font: 11.5px var(--mono); color: var(--muted); }
.score { display: inline-block; height: 6px; border-radius: 3px; background: var(--b); vertical-align: middle; margin-right: 6px; }
.count { display: flex; align-items: center; gap: 6px; } .count .btn { width: 30px; padding: 5px 0; font-size: 15px; }
.count input { width: 52px; text-align: center; font: inherit; border: 1px solid var(--line); border-radius: 8px; padding: 5px 4px; }
.count .muted { font-size: 12px; margin-left: 4px; }
.ideas { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 14px; }
.idea { border: 1px solid var(--line); border-radius: 12px; background: var(--panel); border-top: 3px solid var(--p);
  padding: 14px 16px 12px; display: flex; flex-direction: column; gap: 10px; min-width: 0; }
.idea .ih { display: flex; gap: 10px; align-items: baseline; }
.idea .ix { font: 700 12px var(--mono); color: var(--p); background: var(--pbg); border-radius: 6px; padding: 1px 7px; flex: none; }
.idea h4 { margin: 0; font-size: 15px; line-height: 1.35; }
.idea .nm { font: 11.5px var(--mono); color: var(--muted); margin-top: 2px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.idea .sm { font-size: 13.5px; color: var(--ink); line-height: 1.5; }
.idea .lbl { font-size: 10.5px; font-weight: 650; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); margin-bottom: 3px; }
.idea .rs { font-size: 12.5px; color: var(--ink2); line-height: 1.6; border-left: 2px solid var(--line); padding-left: 10px; }
.ref { display: inline-block; font: 600 11px/1.5 var(--mono); padding: 0 6px; border-radius: 5px; margin: 0 1px;
  background: var(--bbg); color: var(--b); border: 1px solid var(--bbd); cursor: pointer; white-space: nowrap; }
.ref.t { background: var(--soft); color: var(--ink2); border-color: var(--line); }
.idea .src { display: flex; flex-direction: column; gap: 4px; border-top: 1px solid var(--line2); padding-top: 9px; }
.idea .srow { display: flex; gap: 8px; align-items: baseline; font-size: 12px; color: var(--ink2); min-width: 0; cursor: pointer; }
.idea .srow .tx { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; }
.idea .srow:hover .tx { color: var(--ink); }
table.hits tr.flash td { background: var(--abg) !important; transition: background .2s; }
.err { color: var(--r); font-size: 13px; } .note { color: var(--a); font-size: 12.5px; margin-top: 6px; }
"""

IDEATE_HTML = """
<div class='flowstrip'>
  <span class='st' data-s='1'><i></i>Engine → its reach in the wiki</span><span class='ar'>→</span>
  <span class='st' data-s='2'><i></i>Model routes the query</span><span class='ar'>→</span>
  <span class='st' data-s='3'><i></i>Keyword search</span><span class='ar'>→</span>
  <span class='st' data-s='4'><i></i>Model reasons to ideas</span>
</div>
<div class='ide' data-engines='__ENGINES__'>
  <div class='card form'>
    <label>Engine</label><div class='engs'></div>
    <label>Home area</label><select class='home'>__AREAS__</select>
    <label>Query</label><textarea class='q' placeholder='e.g. payments falling behind spend before default'></textarea>
    <label>Ideas</label><div class='count'><button class='btn' data-d='-1'>−</button><input class='n' type='number'
      min='1' max='6' value='2'><button class='btn' data-d='1'>+</button><span class='muted'>1 to 6</span></div>
    <button class='btn primary go'>Generate ideas</button>
    <div class='model'>model: __MODEL__</div>
  </div>
  <div class='steps'>
    <div class='card step wait' data-s='1'><div class='sh'><span class='num'>1</span><b>The engine and its reach</b>
      <span class='badge who'>code</span></div><div class='bd muted'>Pick an engine and give a query.</div></div>
    <div class='card step wait' data-s='2'><div class='sh'><span class='num'>2</span><b>Routing: where to look, in which words</b>
      <span class='badge t-p who'>model call</span></div><div class='bd'></div></div>
    <div class='card step wait' data-s='3'><div class='sh'><span class='num'>3</span><b>Search: what the wiki returns</b>
      <span class='badge who'>code · BM25 × counts</span></div><div class='bd'></div></div>
    <div class='card step wait' data-s='4'><div class='sh'><span class='num'>4</span><b>Reasoning: from the points to ideas</b>
      <span class='badge t-p who'>model call</span></div><div class='bd'></div></div>
  </div>
</div>
"""

IDEATE_JS = """
<script>
(function () {
  const root = document.querySelector('.ide'), ENG = JSON.parse(root.dataset.engines);
  const engs = root.querySelector('.engs'); let engine = Object.keys(ENG)[0];
  const plain = t => String(t).replace(/\*\*/g, '');       // markdown bold, as words
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text; return e; };
  for (const [k, v] of Object.entries(ENG)) {
    const c = el('div', 'eng' + (k === engine ? ' on' : '')); c.dataset.k = k;
    c.append(el('b', '', v.title), el('div', '', v.question));
    c.onclick = () => { engine = k; engs.querySelectorAll('.eng').forEach(x => x.classList.toggle('on', x === c)); };
    engs.append(c);
  }
  const nIn = root.querySelector('.n');
  root.querySelectorAll('.count .btn').forEach(b => b.onclick = () => {
    nIn.value = Math.min(6, Math.max(1, (+nIn.value || 2) + +b.dataset.d)); });
  function refsOf(hits) {          // as the server names them: a point by its id, a passage T1, T2 ...
    let t = 0; const out = {};
    for (const h of hits) out[h.id] = h.kind === 'point' ? h.id : 'T' + (++t);
    return out;
  }
  function flash(id) {
    const tr = root.querySelector(`table.hits tr[data-id="${CSS.escape(id)}"]`);
    if (!tr) return;
    tr.scrollIntoView({block: 'center', behavior: 'smooth'});
    tr.classList.add('flash'); setTimeout(() => tr.classList.remove('flash'), 1400);
  }
  const step = n => root.querySelector(`.step[data-s="${n}"]`);
  const strip = n => document.querySelector(`.flowstrip .st[data-s="${n}"]`);
  function mark(n, state) {
    const s = step(n); s.classList.toggle('wait', state === 'wait'); s.classList.toggle('done', state === 'done');
    strip(n).classList.toggle('run', state === 'run'); strip(n).classList.toggle('done', state === 'done');
  }
  function body(n) { const b = step(n).querySelector('.bd'); b.className = 'bd'; b.replaceChildren(); return b; }
  async function post(url, data) {
    const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
    return r.json();
  }
  root.querySelector('.go').onclick = async function () {
    const go = this, query = root.querySelector('.q').value.trim(), home = root.querySelector('.home').value;
    if (!query) { root.querySelector('.q').focus(); return; }
    const n = Math.min(6, Math.max(1, +nIn.value || 2)); nIn.value = n;
    go.disabled = true;
    [1, 2, 3, 4].forEach(n => { mark(n, 'wait'); body(n); });
    [1, 2, 3].forEach(n => mark(n, 'run'));
    body(1).append(el('div', 'muted', 'Routing and searching…'));
    try {
      const r = await post('/wiki/api/retrieve', {engine, query, home});
      if (!r.ok) { body(1).append(el('div', 'err', r.error)); [1, 2, 3].forEach(n => mark(n, 'wait')); return; }
      const v = ENG[engine], b1 = body(1);
      b1.append(el('div', 'lead', `${v.title}: ${v.question}`), el('div', 'muted', `Where it may look: ${v.reach}. Home: ${home || 'none'}.`));
      const chosen = new Set(r.route.map(x => x.area)), areas = el('div', 'areas'); areas.style.marginTop = '8px';
      for (const a of r.offered) areas.append(el('span', 'area' + (chosen.has(a) ? ' on' : ''), a));
      if (!r.offered.length) areas.append(el('span', 'muted', r.note || 'nothing within reach'));
      b1.append(areas); mark(1, 'done');
      const b2 = body(2);
      b2.append(el('div', 'lead', 'Of the areas within reach, the model picked:'));
      for (const x of r.route) { const w = el('div', 'why'); w.append(el('code', '', x.area), ' - ' + x.why); b2.append(w); }
      if (r.keywords.length) {
        b2.append(el('div', 'lead', 'and widened the query with the words the wiki would use:'));
        const k = el('div'); r.keywords.forEach(x => k.append(el('span', 'kw', x))); b2.append(k);
      }
      if (r.note) b2.append(el('div', 'note', r.note));
      mark(2, 'done');
      const b3 = body(3);
      if (!r.hits.length) b3.append(el('div', 'muted', 'Nothing matched in those areas.'));
      else {
        b3.append(el('div', 'lead', `${r.hits.length} hits: the query's words count 1, the widened words 0.6; a point's +helpful/-harmful moves it up or down.`));
        const t = el('table', 'tbl hits'), top = Math.max(...r.hits.map(h => h.score)), ref = refsOf(r.hits);
        t.innerHTML = '<thead><tr><th>Ref</th><th>Text</th><th>Counts</th><th>Score</th></tr></thead>';
        const tb = el('tbody');
        for (const h of r.hits) {
          const tr = el('tr', 'row'); tr.dataset.id = h.id;
          const c2 = el('td'); c2.append(el('div', '', plain(h.text)), el('div', 'pth', h.page));
          const bar = el('span', 'score'); bar.style.width = Math.max(4, Math.round(60 * h.score / top)) + 'px';
          const c4 = el('td'); c4.append(bar, String(h.score));
          tr.append(el('td', 'id', ref[h.id]), c2, el('td', 'mono', h.kind === 'point' ? `+${h.helpful}/-${h.harmful}` : '—'), c4);
          tb.append(tr);
        }
        t.append(tb); const wrap = el('div', 'card'); wrap.append(t); b3.append(wrap);
      }
      mark(3, 'done'); mark(4, 'run');
      body(4).append(el('div', 'muted', 'The model is reasoning…'));
      const p = await post('/wiki/api/propose', {engine, query, home, n, hits: r.hits});
      const b = body(4);
      if (!p.ok) { b.append(el('div', 'err', p.error)); mark(4, 'wait'); return; }
      const grid = el('div', 'ideas'), cited = new Set();
      const byRef = {}, byId = {};
      for (const h of r.hits) { byRef[p.refs[h.id]] = h; byId[h.id] = h; }
      const chip = (rf) => {
        const h = byRef[rf], c = el('span', 'ref' + (rf.startsWith('kp-') ? '' : ' t'), rf);
        if (h) { c.title = plain(h.text); c.onclick = () => flash(h.id); }
        return c;
      };
      p.ideas.forEach((i, k) => {
        const c = el('div', 'idea'), ih = el('div', 'ih'), hd = el('div');
        hd.append(el('h4', '', i.title), el('div', 'nm', i.name)); hd.querySelector('.nm').title = i.name;
        ih.append(el('span', 'ix', String(k + 1)), hd);
        const sm = el('div'); sm.append(el('div', 'lbl', 'The idea'), el('div', 'sm', i.summary));
        const rs = el('div'), tx = el('div', 'rs');
        for (const part of i.reasoning.split(/(\[[^\]]+\])/)) {
          const m = part.match(/^\[([^\]]+)\]$/);
          const known = m && m[1].split(/,\s*/).every(x => byRef[x]);
          if (known) m[1].split(/,\s*/).forEach(x => tx.append(chip(x)));
          else tx.append(part);
        }
        rs.append(el('div', 'lbl', 'Why - the reasoning'), tx);
        const src = el('div', 'src');
        src.append(el('div', 'lbl', `Stands on ${i.sources.length || 'nothing in the wiki'}`));
        for (const id of i.sources) {
          cited.add(id);
          const h = byId[id], row = el('div', 'srow');
          row.append(chip(p.refs[id] || id), el('span', 'tx', h ? plain(h.text) : id));
          if (h) { row.title = `${h.page}\n\n${plain(h.text)}`; row.onclick = () => flash(id); }
          src.append(row);
        }
        c.append(ih, sm, rs, src); grid.append(c);
      });
      b.append(grid);
      const d = el('details'); d.style.marginTop = '10px'; d.append(el('summary', 'muted', 'The prompt the model was given'));
      const pre = el('pre'); pre.style.cssText = 'white-space:pre-wrap;font:11.5px var(--mono);color:var(--ink2)';
      pre.textContent = p.prompt; d.append(pre); b.append(d);
      root.querySelectorAll('table.hits tr.row').forEach(tr => tr.classList.toggle('cited', cited.has(tr.dataset.id)));
      mark(4, 'done');
    } catch (e) { body(4).append(el('div', 'err', String(e))); }
    finally { go.disabled = false; }
  };
})();
</script>
"""
