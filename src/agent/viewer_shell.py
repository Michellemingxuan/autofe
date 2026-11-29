"""The trace viewer's shell: one look for its pages, and a navigation panel on the left.

    Trace   Model calls          /trace        and the latest runs under it
    Wiki    Update records       /wiki
            Ideation             /wiki/ideate

``shell(title, body, active, runs)`` wraps a page's body; the pages share the
tokens and parts below (cards, tables, pills, badges).
"""

from __future__ import annotations

from html import escape

__all__ = ["CSS", "shell"]

CSS = """
:root { --bg: #f8fafc; --panel: #fff; --line: #e2e8f0; --line2: #eef2f6; --ink: #0f172a; --ink2: #334155;
  --muted: #64748b; --soft: #f1f5f9; --accent: #2563eb;
  --g: #15803d; --gbg: #ecfdf3; --gbd: #bbf7d0; --r: #b91c1c; --rbg: #fef2f2; --rbd: #fecaca;
  --a: #b45309; --abg: #fffbeb; --abd: #fde68a; --p: #6d28d9; --pbg: #f5f3ff; --pbd: #ddd6fe;
  --b: #1d4ed8; --bbg: #eff6ff; --bbd: #bfdbfe;
  --sans: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
  --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 13.5px/1.5 var(--sans);
  display: grid; grid-template-columns: 232px minmax(0, 1fr); min-height: 100vh; }
a { color: var(--accent); text-decoration: none; } a:hover { text-decoration: underline; }
code, .mono { font: 12px var(--mono); }
aside.side { position: sticky; top: 0; height: 100vh; overflow-y: auto; background: var(--panel);
  border-right: 1px solid var(--line); padding: 18px 12px; }
aside.side .brand { font-weight: 700; font-size: 15px; padding: 0 10px 14px; letter-spacing: -.01em; }
aside.side .brand span { color: var(--muted); font-weight: 500; }
aside.side .sec { font-size: 11px; font-weight: 600; color: var(--muted); letter-spacing: .06em;
  text-transform: uppercase; padding: 14px 10px 6px; }
aside.side a.nav { display: block; padding: 6px 10px; border-radius: 8px; color: var(--ink2); font-weight: 500; }
aside.side a.nav:hover { background: var(--soft); text-decoration: none; }
aside.side a.nav.on { background: var(--soft); color: var(--ink); font-weight: 650; box-shadow: inset 3px 0 0 var(--accent); }
aside.side a.run { display: block; padding: 4px 10px 4px 20px; border-radius: 6px; color: var(--muted);
  font: 11.5px var(--mono); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
aside.side a.run:hover { background: var(--soft); color: var(--ink); text-decoration: none; }
aside.side a.run.on { color: var(--ink); background: var(--soft); font-weight: 600; }
main { padding: 26px 34px 60px; min-width: 0; max-width: 1480px; }
.eyebrow { font-size: 11px; font-weight: 600; color: var(--muted); letter-spacing: .07em; text-transform: uppercase; }
h1 { font-size: 21px; font-weight: 700; margin: 2px 0 4px; letter-spacing: -.01em; }
h2 { font-size: 15px; font-weight: 650; margin: 22px 0 10px; }
.sub { color: var(--muted); margin-bottom: 16px; }
.head { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; margin-bottom: 16px; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; }
.search { width: 290px; padding: 8px 14px; border: 1px solid var(--line); border-radius: 10px; font: inherit;
  background: var(--panel); outline: none; } .search:focus { border-color: var(--accent); }
.pills { display: flex; gap: 8px; margin: 0 0 16px; flex-wrap: wrap; }
.pill { border: 1px solid var(--line); background: var(--panel); border-radius: 999px; padding: 5px 14px;
  font: 500 13px var(--sans); color: var(--ink2); cursor: pointer; }
.pill.on { background: var(--ink); border-color: var(--ink); color: #fff; }
table.tbl { width: 100%; border-collapse: separate; border-spacing: 0; }
table.tbl th { text-align: left; font-size: 11px; font-weight: 600; color: var(--muted); letter-spacing: .06em;
  text-transform: uppercase; padding: 13px 16px; border-bottom: 1px solid var(--line); background: #fbfcfd; }
table.tbl th:first-child { border-top-left-radius: 12px; } table.tbl th:last-child { border-top-right-radius: 12px; }
table.tbl td { padding: 12px 16px; border-top: 1px solid var(--line2); vertical-align: middle; }
table.tbl tr:first-child td { border-top: 0; } table.tbl tbody tr.row:hover td { background: #fbfcfd; }
table.tbl td.n { text-align: right; font-variant-numeric: tabular-nums; }
.badge { display: inline-block; font-size: 12px; font-weight: 500; line-height: 20px; padding: 0 9px;
  border-radius: 999px; border: 1px solid var(--line); background: var(--soft); color: var(--ink2); white-space: nowrap; }
.t-g { color: var(--g); background: var(--gbg); border-color: var(--gbd); }
.t-r { color: var(--r); background: var(--rbg); border-color: var(--rbd); }
.t-a { color: var(--a); background: var(--abg); border-color: var(--abd); }
.t-p { color: var(--p); background: var(--pbg); border-color: var(--pbd); }
.t-b { color: var(--b); background: var(--bbg); border-color: var(--bbd); }
.btn { border: 0; background: var(--soft); color: var(--ink2); border-radius: 8px; padding: 5px 11px;
  font: 500 12.5px var(--sans); cursor: pointer; white-space: nowrap; } .btn:hover { background: #e7edf4; }
.btn.primary { background: var(--ink); color: #fff; padding: 8px 16px; font-size: 13.5px; }
.btn.primary:disabled { opacity: .5; cursor: default; }
.chip { display: inline-block; font: 11.5px var(--mono); border: 1px solid var(--line); background: var(--panel);
  border-radius: 6px; padding: 2px 8px; margin: 2px 6px 2px 0; color: var(--ink2); }
.muted { color: var(--muted); }
"""


def shell(title: str, body: str, active: str = "", runs: list[str] | None = None,
          run: str = "") -> str:
    """A page: the navigation panel - `active` its open entry, `runs` the latest
    runs under Model calls, `run` the open one - and the body beside it."""
    def nav(href: str, text: str) -> str:
        return f"<a class='nav{' on' if active == href else ''}' href='{href}'>{text}</a>"

    listed = "".join(f"<a class='run{' on' if r == run else ''}' href='/trace/run/{escape(r)}' "
                     f"title='{escape(r)}'>{escape(r)}</a>" for r in runs or [])
    side = ("<aside class='side'><div class='brand'>AutoFE <span>viewer</span></div>"
            "<div class='sec'>Trace</div>" + nav("/trace", "Model calls") + listed
            + "<div class='sec'>Wiki</div>" + nav("/wiki", "Update records")
            + nav("/wiki/ideate", "Ideation") + "</aside>")
    return (f"<!doctype html><html><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width, initial-scale=1'><title>{escape(title)}</title>"
            f"<style>{CSS}</style></head><body>{side}<main>{body}</main></body></html>")
