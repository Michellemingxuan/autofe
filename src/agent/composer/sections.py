"""The parts of the prompt that are filled in from the workspace and the run.

Each function returns one section, by the name of the template field it fills -
`{memory}` in a brief is :func:`memory`, `{ideas}` is :func:`ideas`, and so on.
The wording around them is in the templates beside this file.

    skills        the run's skills, in full (agent/skills/*.md)
    shot_list     the shot categories, for the agent to read with `shots`
    gates         the analyst's minimum gains, in words
    scopes        the scopes data may be requested from, by keyword - CAS, say
    scope_notes   the analyst's notes on the data - the scopes and beyond them, verbatim
    quota         a mixed run's target, split across levels
    memory        what earlier directions proposed - not to be repeated
    ideas         the ideas stage: the engines, the lenses, the L3 rule and scope list
    current_data  the model columns and linked sources - what a challenge checks against
    columns       the columns a feature can read - base and the run's sources, described
"""

from __future__ import annotations

from typing import Any

from agent.memory import open_raw_columns, prior_features, prior_requests, requested_columns
from agent.session import Session
from agent.board import prompt_board
from agent.engines import MIN_ENGINES, engines
from agent.model_history import history_of
from agent.tools.ideas import LENSES, MIN_FOCUS, MIN_LENSES, ideas_in_round

__all__ = ["round_ideas", "targets_left", "skills", "shot_list", "database", "gates", "complexity", "scopes", "scope_notes", "quota", "memory", "ideas", "current_data",
           "columns"]

# Base features listed in the brief, at most - catalog(query) finds the rest.
COLUMNS_LISTED = 200


# Which stage of a direction reads each skill - the ideas stage writes ideas, the
# proposal stage builds features and requests. A linkage job reads them all.
SKILL_STAGES = {"ideas": {"ideas"}, "data_sourcing": {"ideas", "propose"},
                "feature": {"propose"}, "evaluate": {"propose"}}
# Sections that go elsewhere than their skill: (skill, heading start) -> stages.
SECTION_STAGES = {("ideas", "Then, per feature"): {"propose"},
                  ("feature", "Levels"): {"ideas", "propose"},
                  ("data_sourcing", "Linkage"): {"propose"}}


def _needs_linkage(session: Session) -> bool:
    """A source the run may use has data but no confirmed linkage yet: the agent
    may have to write one."""
    sources = session.ws.sources()
    return any(s in sources and sources[s].usable and not session.ws.linkage_path(s).exists()
               for s in session.params.sources)


# Sections that apply only to some runs: (skill, heading start) -> whether this run needs it.
SECTION_WHEN = {("data_sourcing", "Linkage"): _needs_linkage,
                ("data_sourcing", "L3"): lambda session: "L3" in session.params.levels}


def _split(body: str) -> list[tuple[str, str]]:
    """A skill's body as (heading, text) parts - the part before the first ``##``
    has no heading."""
    import re

    parts = re.split(r"^(## .*)$", body, flags=re.M)
    out = [("", parts[0])]
    out += [(parts[i][3:].strip(), parts[i] + parts[i + 1]) for i in range(1, len(parts), 2)]
    return out


def skills(session: Session, stage: str | None = None) -> str:
    """The run's skills - their rules are binding. For a direction's stage, only the
    skills and sections that stage uses, and only the sections this run can need
    (Linkage while a source is unlinked, L3 when L3 is allowed). No stage: all."""
    out = []
    for name, skill in session.skills.items():
        kept = []
        for heading, text in _split(skill["body"]):
            key = next((k for k in [*SECTION_STAGES, *SECTION_WHEN]
                        if k[0] == name and heading.startswith(k[1])), None)
            stages = SECTION_STAGES.get(key, SKILL_STAGES.get(name, {"ideas", "propose"}))
            if stage and stage not in stages:
                continue
            if key in SECTION_WHEN and not SECTION_WHEN[key](session):
                continue
            kept.append(text.strip())
        body = "\n\n".join(t for t in kept if t)
        if body:
            out.append(f"## Skill: {name}\n{body}")
    # The examples' `<id>` is the use case's id column: written out, it is not copied
    # into a script as a column name.
    return "\n\n".join(out).replace("<id>", session.ws.id_col)


def ideas_pointer(session: Session) -> str:
    """The proposal brief's word on ideas: they arrive with each round's message."""
    return ("## Ideas\nEach round's ideas - hypotheses, each with its measures - come in the "
            "round's message, in the order to work them. Build features (or requests) from "
            "an idea's measures, and name the idea each one tests (idea=...).\n\n")


def shot_list(ws: Any) -> str:
    from agent.tools.shots import categories

    cats = categories(ws)
    return ", ".join(f"`{c.key}` ({c.name})" for c in cats) if cats else "none set up"


def round_ideas(session: Session, order: list[str]) -> str:
    """The run's ideas, every round's, for the proposal message, in the order to work them: each
    with its engine, level, standing, hypothesis, measures, data, what was built from
    it so far - and, for one with no signal yet, why not."""
    from agent.board import feature_evidence, idea_of, session_ideas

    standing = {i["name"]: i for i in session_ideas(session)}
    made = [e for e in [*session.ledger, *session.data_requests] if not e.get("deleted")]
    blocks = []
    for k, name in enumerate(order, 1):
        i = standing.get(name)
        if i is None:
            continue
        built = []
        for e in made:
            if (e.get("idea") or idea_of(e.get("name") or e.get("source_name") or "", session.ideas)) != name:
                continue
            label = e.get("name") or e.get("source_name")
            evidence = feature_evidence(e)
            reason = str(e.get("reason") or (e.get("challenge") or {}).get("reasoning") or "").splitlines()
            built.append(f"{label} ✓" if evidence == "signal" else
                         f"{label} ✗ {reason[0][:100] if reason else ''}".rstrip())
        source = i.get("carried_from") or (i["same_as"].split(":")[0] if i.get("carried") else "")
        earlier = (f" · from run {source}" if source else
                   f" · round {i['round']}" if i.get("round") and i["round"] != session.round else "")
        lines = [f"{k}. `{name}` - {i.get('engine') or '?'} · {i.get('level') or '?'}{earlier} · "
                 f"{i['status']} (P(useful) {i['p_useful']:.2f})",
                 f"   Hypothesis: {i.get('description') or ''}"]
        measures = i.get("measures") or []
        if measures:
            lines.append("   Measures:")
            lines += [f"   - {m}" for m in measures]
        if i.get("data"):
            lines.append(f"   Data: {i['data']}")
        lines.append(f"   Built so far: {'; '.join(built) or 'none'}")
        if (before := [m for m in i.get("family_made") or [] if m not in i.get("made", [])]):
            lines.append(f"   Built in earlier runs: {', '.join(before[-8:])}")
        if i["status"] == "low" and i.get("why"):
            lines.append(f"   Why not yet: {i['why']} - change what made it fail.")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) or "(no ideas passed the checks - work from the direction)"


def targets_left(session: Session) -> str:
    """What the run still wants, in words - by level in a mixed run."""
    if len(session.quota) > 1:
        return session.targets_left()
    noun = "kept requests" if session.l3_only else "results"
    return f"{session.wanted()} {noun}"


def database(session: Session) -> str:
    """What the rows are, by the mode (agent.modes): the model's (a screen sample of
    its data), or the target cases themselves."""
    ws = session.ws
    head = f"* Id column: `{ws.id_col}`. Id format: {ws.cfg.data.id_format or '(not specified)'}."
    if not ws.mode.screened:
        cases = ws.screen[ws.id_col].nunique()
        return (f"## The cases\n{head}\n"
                f"* No model dataset: every row is a target case's - {cases:,} rows in `base`, with "
                f"their {len(ws.base_features)} columns listed with the sources below; each source is "
                "the cases' own history of it.\n"
                f"* No screen and no model: a feature is verified once {ws.mode.verifies}. Build what "
                "describes the cases - what their case pages say matters - and what would tell one "
                "case from another.")
    return (f"## The model database\n{head}\n"
            f"* Target: `{ws.target}` - you never see it in `base`; only the screen uses it.\n"
            f"* {len(ws.base_features)} base features, listed with the sources below. You see "
            f"{len(ws.screen):,} screen rows\n  only; validation and test data are never available to you.\n"
            f"* Shots - labelled examples, read with shots: {shot_list(ws)}.")


def gates(session: Session) -> str:
    from agent.session import metric_label

    if not session.ws.mode.screened:                  # the mode verifies by running
        return f"none - no model to screen against: a feature is verified once {session.ws.mode.verifies}"
    p = session.params
    return "; ".join(f"{metric_label(session.ws, name)} gain above {least:+.4f}"
                     for name, least in p.screen_metrics.items())


def complexity(session: Session) -> str:
    """The run's complexity cap, in words - empty when there is none."""
    from agent.complexity import describe_levels

    cap = session.params.max_complexity or "complex"
    if cap == "complex":
        return ""
    return (f"\n* Feature complexity: up to {cap} - a feature above it is refused before it "
            f"runs ({describe_levels(cap)}; depth 1 is one aggregation of events). See "
            "\"A complexity cap\" in the feature skill: do the work in a per-transaction "
            "aggregate, and roll no by-period aggregate up again.")


def scopes(ws: Any) -> str:
    """The scopes, by keyword: what each is, its SQL, how big - one line each."""
    scope = ws.scope()
    lines = []
    for name, sc in ws.scopes.items():
        rows = scope[scope["scope"] == name] if len(scope) else scope
        n_tables = rows["table"].nunique() if len(rows) else 0
        size = (f"{n_tables} table{'' if n_tables == 1 else 's'}, {len(rows):,} variables "
                f"({int((rows['status'] == 'unused_raw').sum()):,} unused_raw)"
                if len(rows) else "no variable lists found")
        what = f" - {sc.description.strip()}" if sc.description.strip() else ""
        lines.append(f"  * `{name}`{what}. SQL: {sc.sql_dialect}. {size}.")
    return "\n".join(lines) or "  * none - only requests beyond scope are possible."


def scope_notes(ws: Any, limit: int = 8000) -> str:
    """The user's guidance on the scopes, verbatim - it outranks the skills."""
    notes = ws.scope_notes()
    if not notes:
        return ""
    body = "\n\n".join(f"### {name}\n{text.strip()}" for name, text in notes)
    if len(body) > limit:
        body = body[:limit] + "\n[... truncated]"
    return ("## Notes from the user on the data\nOn the scopes and on data beyond them. "
            f"Follow these when choosing data and writing L3 requests.\n\n{body}\n\n")


def quota(session: Session) -> str:
    """A mixed run's target, split across levels."""
    out = ""
    if len(session.quota) > 1:
        split = ", ".join(f"{lv} x{n}" for lv, n in session.quota.items())
        out = (f"* Your target of {session.K} results is split by level: {split} - drawn at "
               "random, weighted to L2 (features on the additional data) > L1 > L3 (data "
               "requests). A level whose target is met takes no more proposals; the attempts "
               f"({session.max_attempts}) are shared.")
    return out


def memory(session: Session, limit: int = 40) -> str:
    """The brief's section on earlier directions; empty when there are none."""
    feats = prior_features(session.ws, session.run_id)[-limit:]
    reqs = prior_requests(session.ws, session.run_id)[-limit:]
    board = prompt_board(session.ws, session.run_id)
    history = history_of(session.ws)
    if not feats and not reqs and not board and not history["variables"]:
        return ""
    lines = ["## Earlier directions - build on them, do not repeat them",
             "Read this before you give your ideas: it is what is already proposed. Plan "
             "them around it."]
    if history["variables"]:
        lines.append(f"Earlier model generations (the model now is "
                     f"{history['current'] or 'the latest'}) - variables used, tried or "
                     "dropped, and why. One that reads like these must say what differs; a "
                     "dropped one comes back only with a change that answers why:")
        lines += [f"* `{v['variable']}` ({v['generation'] or '?'}, {v['status'] or '?'}"
                  + (f": {v['why']}" if v["why"] else "") + f") - {v['description'][:140]}"
                  for v in history["variables"][-limit:]]
    if board:
        lines.append("Ideas on the board (✓ carried signal, · none yet) - with their engine, "
                     "P(useful) and what their features showed. Deepen a ✓ idea by changing "
                     "one axis; a · idea comes back only with a change that answers its "
                     "'why not' - an idea like it starts from its record. An idea's record "
                     "is every run's evidence on it. To work one of them again, name it in "
                     "`carry` in your ideas answer: it joins this run's draw with its record "
                     "(the best earlier ideas are in it already - the ideas message names them):")
        lines += board
    if feats:
        lines.append("Features already proposed (✓ verified, ✗ not):")
        for f in feats:
            mark = "✓" if f["verified"] else "✗"
            gain = f" {f['delta']:+.4f}" if isinstance(f["delta"], (int, float)) else ""
            lines.append(f"* {mark} `{f['name']}` ({f['level']}{gain}) - {f['description']}")
        lines.append("Do not propose these again, under any name. A variation that measures "
                     "something else - another window (30 vs 90 days), another ratio, another "
                     "source - is fine: say what is new. A ✗ feature is a lead only with a "
                     "real change.")
    if reqs:
        lines.append("Data already requested - asked for, not yet pulled. A request is not a "
                     "source: features cannot read it until the analyst drops its result in "
                     "the additional data folder, where it appears as a source.")
        for r in reqs:
            what = (f"{', '.join(r['tables'] or [])}: {', '.join(r['columns'] or [])}"
                    if r.get("tables") else f"beyond scope: {str(r.get('data') or '')[:160]}")
            lines.append(f"* `{r['source_name']}` - {what} ({r['status']}"
                         + (f": \"{r['note']}\"" if r.get("note") else "") + ")")
        requested = requested_columns(session)
        taken = sorted({f"{t}.{c}" for t, c in requested})
        if taken and not open_raw_columns(session, requested):
            lines.append("Every unused_raw scope column is already asked for. Within a "
                         "scope, ask only for what the model and those requests lack (a model "
                         "variable's history, a finer grain); the room is beyond scope.")
        if taken:
            lines.append("Scope columns already asked for: " + ", ".join(f"`{c}`" for c in taken)
                         + ". scope() marks them `requested`. Build L3 ideas on other columns. "
                         "A taken column belongs in a new request only beside new columns "
                         "that add information. If the direction needs only taken columns, "
                         "say so in your report instead of asking again.")
    return "\n".join(lines) + "\n\n"


def ideas(session: Session) -> str:
    """The brief's section on ideas: the engines, the lenses and the rules of a round."""
    table = "\n".join(f"| `{k}` | {e.get('title', k)} | {e.get('question', '')} | "
                      f"{e.get('direction', '')} |" for k, e in engines().items())
    lenses = "\n".join(f"* `{k}` - {v}" for k, v in LENSES.items())
    n = ideas_in_round(session)
    return f"""## Ideas first - diverge, then choose
The run works in rounds. Each opens with your ideas: look at the data you need,
then answer with {n} to {session.params.ideas_per_round} ideas. Each idea is made by one **engine** - a way
of generating it - and looks through one **lens** - the kind of signal. A round
uses at least {min(MIN_ENGINES, n)} different engines and {min(MIN_LENSES, n)} different lenses, and at least
{min(MIN_FOCUS, n)} ideas come from the round's focus engines, named in the round's message
(drawn by how well each engine's ideas have done). An idea is a hypothesis, not a
feature: a concept name, a plain title and a one-sentence summary for a reader,
a level, an engine, a lens, a description (the behaviour or mechanism, why it
should carry risk, and - as the engine's guide asks - where it came from), 2 to
4 measures (different ways to measure it) and its data. The ideas skill is binding.

The engines - call `engine` with a name for its full method (the theory
library, the axes, the shapes worth borrowing, examples):

| engine | name | core question | reasoning |
| --- | --- | --- | --- |
{table}

The lenses:
{lenses}
{_wiki(session)}
Then propose them, by their names, in the order the round's message gives.
When a round's ideas are used and the target is not reached, the next round
asks for new ideas - with the board of what worked and what failed in front of you.
{_l3_idea_rule(session)}
"""


def _wiki(session: Session) -> str:
    """What the wiki holds that this model may read, and how to use it."""
    from agent.wiki import brief_index, ensure_wiki

    try:
        ensure_wiki()                         # made from the seed on first use
    except (OSError, RuntimeError):           # no git: the pages are read all the same
        pass
    access = session.access()
    listed = brief_index(access)
    if not listed:
        return ""
    closed = ("" if access.cross_domain_cases == "open" else
              " Other subdomains' single cases are closed to it; their `cases/summary` "
              "says what those cases teach.")
    return f"""
The wiki - what is known beyond the data: four domains (underwriting,
credit_risk, fraud, marketing), each with subdomains - one use case each,
with its pages and reviewed cases. This model's home is `{access.home or 'not set'}`.{closed}
`wiki_retrieve(engine, query)` finds what an engine can use - mechanism in-domain,
analogy cross-domain - as knowledge points (`kp-0042`, with how often features
from them held up or failed); `wiki_search` finds pages by their words, `wiki_read`
gives one in full. What it returns is to spark ideas, not to bound them: take a
point further, turn it, or set it against the data - and still write ideas the wiki
says nothing about. List the points an idea does draw on in its `sources`.
This model's `experiments/` pages say what its earlier runs taught - what held up
in evaluation, what did not, and what to try next: read them before repeating a
direction.
Pages you may read:
{listed}
"""


def _l3_idea_rule(session: Session) -> str:
    """How an L3 idea must be written, with a real variable as the example."""
    if "L3" not in session.quota and not session.l3_only:
        return ""
    return f"""
An L3 idea is a data request, of one of two kinds:
* **Within a scope** (`beyond_scope` false) - {", ".join(f"`{n}`" for n in session.ws.scopes) or "none set up"}:
  in its `data`, the scope variables it needs, spelled exactly as listed below.
  It is proposed with SQL in the scope's dialect (screen_request), which is
  screened against the scope's columns.
* **Beyond scope** (`beyond_scope` true): data the bank or the market holds
  outside every scope - external information (bureau triggers, macro, merchant
  or industry data), the strategies applied to an account (RLA, line actions,
  collections treatment), calling and contact history, servicing and complaints,
  ... In its `data`, what it needs and where it would come from. No SQL: it is
  proposed as an idea (propose_new_data), and the idea is what counts - be
  creative, and specific about the signal.
Both are challenged: can the data that exists now already supply it? An idea
the model database and the linked sources already carry is an L1/L2 idea.

{_scope_list(session)}
"""


# Scope variables listed in the brief, at most - scope(query=...) finds the rest.
SCOPE_LISTED = 80


def _scope_list(session: Session) -> str:
    """The unused_raw scope variables an L3 idea can build on, those already requested
    marked - in the brief, so the ideas need no look-up to be grounded."""
    from agent.memory import requested_columns

    scope = session.ws.scope()
    if not len(scope):
        return "No scope has variable lists: only ideas beyond scope are possible."
    keys = {c for t in set(scope["table"].astype(str))
            for k in ("partition", "identifiers") for c in session.ws.table_profile(t)[k]}
    rows = scope[(scope["status"] == "unused_raw") & ~scope["variable"].isin(keys)
                 & ~scope["variable"].astype(str).str.endswith("pkey")]
    taken = requested_columns(session)
    lines = [f"* `{r.variable}` ({r.scope} · {r.table}) - {r.description}"
             + (" - requested already" if (str(r.table).lower(), str(r.variable).lower()) in taken else "")
             for r in rows.head(SCOPE_LISTED).itertuples(index=False)]
    more = (f"\n... and {len(rows) - SCOPE_LISTED} more: scope(query=...) finds them."
            if len(rows) > SCOPE_LISTED else "")
    return "The unused_raw scope variables:\n" + "\n".join(lines) + more


def current_data(session: Session) -> str:
    """The data that exists now - what a challenge checks a proposal against."""
    ws = session.ws
    base = "\n".join(f"  * `{c}` - {ws.descriptions.get(c, '')}" for c in ws.base_features)
    sources = []
    for name in [s for s in session.params.sources if ws.linkage_path(s).exists()]:
        src = ws.sources()[name]
        kept = _linked_columns(session, name)
        cols = "; ".join(f"`{c}` ({d})" for c, d in src.columns.items()
                         if kept is None or c in kept)
        sources.append(f"  * `{name}` - joined as id, as_of + {cols}")
    return (f"## The data that exists now\nModel database - id `{ws.id_col}`, "
            f"{len(ws.base_features)} columns:\n{base}\n\nLinked sources (event rows "
            f"before each row's as-of date):\n{chr(10).join(sources) or '  (none)'}\n")


def _examples(values: Any, n: int = 3) -> str:
    """A few distinct example values, short."""
    out = []
    for v in values:
        if v is None or (isinstance(v, float) and v != v) or v in out:
            continue
        out.append(round(v, 4) if isinstance(v, float) else v)
        if len(out) == n:
            break
    return ", ".join(str(v)[:24] for v in out)


def _source_lines(session: Session, name: str, src: Any) -> list[str]:
    """A source as the data has it: its columns read from the file (the sample JSON
    only describes them), once linked the columns the linkage returns, and the raw
    columns an aggregate by period reads, with the key and time column the linkage
    recorded."""
    ws = session.ws
    info = ws.linkage_info(name)
    state = ("linked" if info else "needs linkage first" if src.usable else "schema only - no data")
    actual = ws.source_columns(name)
    lower = {c.lower(): c for c in src.columns}

    def described(c: str) -> str:
        d = src.columns.get(c, src.columns.get(lower.get(c.lower(), ""), ""))
        return d or ("made by the linkage" if info and c not in actual else "(no description)")

    kept = _linked_columns(session, name)
    kept = list(kept) if kept is not None else (info or {}).get("linked_columns")
    shown = [c for c in kept if c not in (ws.id_col, "as_of")] if kept else actual
    lines = [f"  * `{name}` ({state}):"]
    for c in shown[:COLUMNS_LISTED]:
        samples = src.samples.get(c) or src.samples.get(lower.get(c.lower(), ""), [])
        lines.append(f"      * `{c}` - {described(c)}" + (f"  e.g. {_examples(samples)}" if samples else ""))
    if len(shown) > COLUMNS_LISTED:
        lines.append(f"      ... and {len(shown) - COLUMNS_LISTED} more: sample_rows({name!r}) shows them")
    if info and actual:
        dropped = [c for c in actual if kept and c not in kept]
        lines.append(f"      * raw `{name}` (what define_aggregate reads by day, week or month): "
                     f"join key {info.get('key') or '(none recorded)'}, time column "
                     f"`{info.get('time_column')}`"
                     + (f"; also has {dropped[:20]}" if dropped else ""))
    if info and (depth := linked_history(session, session.linked.get(name), info.get("time_column"))):
        lines.append(f"      * {depth}")
    missing = [c for c in src.columns if actual and c not in actual and c.lower() not in
               {a.lower() for a in actual}]
    if src.usable and missing:
        lines.append(f"      * described in the sample but not in the data: {missing[:20]}")
    return lines


def _linked_columns(session: Session, source: str) -> set[str] | None:
    """The columns the confirmed linkage returns - it may keep only some."""
    path = session.linked.get(source)
    if not path:
        return None
    try:
        import pyarrow.dataset as ds

        from agent._child import _schema, is_parts

        if is_parts(path):
            return set(_schema(path))
        return set(ds.dataset(path, format="parquet").schema.names)
    except Exception:  # noqa: BLE001 - then every column is listed
        return None


def history_depth(ws: Any) -> str:
    """How many as-of rows a customer has on the screen, read from the ids - so a
    window over a customer's earlier base rows (a shift, a rolling 6, a streak of 4)
    is not written for a history base does not hold: it would be missing on every
    row. Said only when the ids read as `<customer>_<YYYYMMDD>[_...]`."""
    import pandas as pd

    ids = ws.screen[ws.id_col].astype(str)
    parts = ids.str.split("_", expand=True)
    if parts.shape[1] < 2:
        return ""
    for k in range(1, parts.shape[1]):
        dates = pd.to_datetime(parts[k], format="%Y%m%d", errors="coerce")
        if dates.notna().mean() >= 0.95:
            break
    else:
        return ""
    per = parts.iloc[:, :k].agg("_".join, axis=1).value_counts()
    most, median = int(per.max()), int(per.median())
    text = (f"On the screen a customer has {int(per.min())} to {most} as-of rows in base "
            f"(median {median}).")
    if most < 6:
        text += (f" A window over a customer's earlier base rows reaches back {most - 1} "
                 "as-of at most - a shift, rolling window or streak longer than that is "
                 "missing on every row. For a history, read a source or an aggregate: its "
                 "rows before each as-of date are the history.")
    return text


def linked_history(session: Session, path: str | None, time_column: str | None) -> str:
    """How much history a linked source or aggregate holds per screen id, read from
    its rows: the share of ids with any row, rows per id, and how far back before
    the as-of date they reach - so a window is not written longer than the data.
    Kept on the session by path (a path is rewritten only by a new linkage)."""
    if not path:
        return ""
    cache = session.__dict__.setdefault("_history", {})
    if path in cache:
        return cache[path]
    import pandas as pd

    from agent._child import Parts, _schema, is_parts

    ws = session.ws
    text = ""
    try:
        have = _schema(path)
        cols = [c for c in (ws.id_col, "as_of", time_column) if c and c in have]
        if ws.id_col in cols:
            if is_parts(path):
                parts = Parts.open(path)
                rows = pd.concat([parts.read(k, cols) for k in range(parts.n_chunks)],
                                 ignore_index=True)
            else:
                rows = pd.read_parquet(path, columns=cols)
            per = rows[ws.id_col].value_counts()
            if len(per):
                text = (f"history per screen id: {len(per) / max(len(ws.screen), 1):.0%} of ids "
                        f"have rows; those have {int(per.min())} to {int(per.max())} rows "
                        f"(median {int(per.median())})")
                if time_column in cols and "as_of" in cols:
                    back = (pd.to_datetime(rows["as_of"], errors="coerce")
                            - pd.to_datetime(rows[time_column], errors="coerce")).dt.days
                    deepest = back.groupby(rows[ws.id_col]).max().dropna()
                    if len(deepest):
                        text += (f", reaching back a median {int(deepest.median())} days "
                                 f"before the as-of date (up to {int(deepest.max())}) - a "
                                 "longer window holds no more than that")
    except Exception:  # noqa: BLE001 - then the brief goes without it
        text = ""
    cache[path] = text
    return text


def columns(session: Session) -> str:
    """The columns a feature script can read, by name, with what each holds - so the
    code names real columns: the base features (``base``), then each of the run's
    sources (``sources[...]``, once linked), with example values."""
    ws = session.ws
    base = ws.base_features[:COLUMNS_LISTED]
    lines = ["## The columns you can use",
             "Use these names exactly - a column not listed here does not exist. Example "
             "values are from the screen rows (base) or the source's sample.",
             "", f"`base` - one row per id: `{ws.id_col}` and {len(ws.base_features)} base features. "
             "It has NO `as_of` column: every `sources[...]` row carries the as-of date of "
             "its id - take it from there. Parse it from the id (see the id format) only for "
             "a feature of base alone; never add it to base and then merge base with a source "
             "on fewer keys than `as_of` (both sides would carry it: `as_of_x`, `as_of_y`).",
             "Base features:"]
    if depth := history_depth(ws):
        lines.insert(-1, depth)
    for c in base:
        desc = ws.descriptions.get(c, "") or "(no description)"
        lines.append(f"  * `{c}` - {desc}  e.g. {_examples(ws.screen[c].head(200))}")
    if len(ws.base_features) > COLUMNS_LISTED:
        lines.append(f"  ... and {len(ws.base_features) - COLUMNS_LISTED} more: "
                     "catalog(query) finds them.")
    sources = ws.sources()
    run_sources = [s for s in session.params.sources if s in sources]
    if run_sources:
        lines += ["", "`sources[\"<name>\"]` - event rows, once the source's linkage is "
                      f"confirmed: `{ws.id_col}`, `as_of`, and its own columns:"]
        for name in run_sources:
            lines += _source_lines(session, name, sources[name])
    if session.aggregates:
        lines += ["", "Aggregates of this run (define_aggregate) - read as `sources[\"<name>\"]`: "
                      f"`{ws.id_col}` and its columns - per transaction one row per id; per "
                      "day, week or month a row per id and period before the as-of date, with "
                      "`as_of` and the period's last day:"]
        for name, a in session.aggregates.items():
            grain = (f"`{a['source']}` per transaction"
                     + (f", last {a['window_days']} days" if a.get("window_days") else "")
                     + ", one row per id" if a["period"] == "transaction" else
                     f"{a['period']}ly `{a['source']}`, about {a['rows_per_id']} rows per id")
            lines.append(f"  * `{name}` - {grain}: {a['description']}")
            lines.append("      * columns: " + ", ".join(f"`{c}`" for c in a["columns"]))
            if a["period"] != "transaction" and (depth := linked_history(
                    session, a.get("path"), a.get("time_column"))):
                lines.append(f"      * {depth}")
    return "\n".join(lines) + "\n"


def _count(n: int | None) -> str:
    if n is None:
        return "unknown"
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if n >= size:
            return f"{n / size:.1f}{unit}"
    return str(n)


def data_size(session: Session) -> str:
    """How big the data really is: the screen is a sample, and the same code runs
    on the full splits at evaluation - the agent writes for that."""
    ws = session.ws
    if not ws.mode.screened:                          # the cases are all the data
        lines = ["## Data size",
                 f"* Case rows: {len(ws.screen):,} - your code runs on all of them, here and later."]
        for name, src in ws.sources().items():
            if src.usable:
                lines.append(f"* `{name}` (the cases' history): {_count(ws.rows_of(src.data_path))} rows.")
        return "\n".join(lines) + "\n"
    size = ws.data_size()
    n_screen, full = len(ws.screen), size["full_rows"]
    lines = ["## Data size - write for the full data",
             f"* Screen rows: {n_screen:,} - where your code is tried."]
    if full:
        lines.append(f"* Full model data: {full:,} rows (train + valid + test), about "
                     f"{full / max(n_screen, 1):.0f}x the screen. At evaluation the same code "
                     f"runs on all of it, against the whole of each source, within "
                     f"{ws.cfg.agent.timeouts.eval_s / 60:.0f} minutes.")
    for name, s in size["sources"].items():
        disk = (f"{s['bytes'] / 1e9:.1f} GB" if s["bytes"] >= 1e8
                else f"{s['bytes'] / 1e6:.1f} MB")
        lines.append(f"* `{name}`: {_count(s['rows'])} rows, {disk} on disk.")
    lines.append("Code that takes seconds on the screen can take hours, or run out of "
                 "memory, on that - follow the Scale rules in the skills.")
    return "\n".join(lines) + "\n"
