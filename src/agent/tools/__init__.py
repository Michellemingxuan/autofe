"""The agent's tools: plain functions over a :class:`~agent.session.Session`.

    explore    catalog · scope · sample_rows · run_probe   look at the data
    shots      shots                                    labelled examples by category, rotated
    linkage    propose_linkage                          join a source, point in time
    aggregate  define_aggregate                         summarise a long source before it is joined
    screen     screen_feature                           build + check (C0-C2) + score one feature
    data_pull  screen_request · propose_new_data        L3: data within a scope (SQL) or beyond scope
    challenge  challenge_request                        L3: record a verdict, run its construction
    report     report_findings                          end the run with a summary
    wiki_tools search · read · edit · versions            the wiki keeper's (agent.wiki_ingest)

The ideas are not a tool: the run's first stage (agent.agent) answers with them
as structured output (:class:`Ideas`), checked by agent.tools.ideas. That stage
reads an idea engine's method with ``engine`` (agent.engines), and the wiki - the
domains, their cases, the engines - with ``wiki_search`` and ``wiki_read``
(agent.wiki), within what the model's access allows.

Each function owns its logic and its checks; :func:`for_agent` wraps them for
the agents SDK, binding the session, so the model only sees the arguments it
fills in. Tests call the functions directly, with no model.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from agent.session import Session
from agent.tools.aggregate import define_aggregate
from agent.tools.challenge import challenge_request
from agent.tools.data_pull import propose_new_data, screen_request
from agent.tools.explore import catalog, run_probe, sample_rows, scope
from agent.tools.linkage import propose_linkage
from agent.tools.report import report_findings
from agent.tools.screen import screen_feature
from agent.tools.shots import shots

__all__ = ["catalog", "scope", "sample_rows", "run_probe", "shots", "propose_linkage",
           "define_aggregate", "screen_feature",
           "screen_request", "propose_new_data", "challenge_request", "report_findings", "for_agent",
           "Ideas", "Idea", "TOOLSETS", "END_TOOL"]

# Which tools each kind of run gets. A linkage job only explores and links.
TOOLSETS = {
    "direction": ("catalog", "scope", "sample_rows", "shots", "run_probe", "propose_linkage",
                  "define_aggregate", "screen_feature", "screen_request", "propose_new_data", "challenge_request",
                  "report_findings"),
    "linkage": ("sample_rows", "run_probe", "propose_linkage", "report_findings"),
    # A data-request run (L3 only): explore, then for each pull - propose it (the
    # SQL is validated), challenge it yourself, and it is kept or dropped. No screening.
    "l3": ("catalog", "scope", "sample_rows", "shots", "run_probe", "screen_request",
           "propose_new_data", "challenge_request", "report_findings"),
    # Before any of them: the ideas stage, which looks and answers with ideas.
    "ideas": ("draw_theme", "engine", "wiki_retrieve", "wiki_search", "wiki_read", "catalog", "scope", "sample_rows", "shots", "run_probe"),
}
END_TOOL = "report_findings"


class Idea(BaseModel):
    """One idea - a feature to build (L1/L2) or data to request (L3)."""
    name: str = Field(description="snake_case name of the IDEA - a concept, not a feature: "
                                  "liquidity_buffer_depletion, not balance_std_6m. No window, "
                                  "statistic or version in it")
    title: str = Field(description="the idea in plain words, for a reader who has not seen "
                                   "it: up to 8 words, no jargon or abbreviations - "
                                   "'Savings run down before the first missed payment'")
    summary: str = Field(description="one plain sentence: who does what, and why it means "
                                     "risk - what a reviewer reads first")
    level: str = Field(description="L1, L2 or L3 - one of the levels this run allows")
    engine: str = Field(description="the engine that made it: mechanism, contrastive, analogy, "
                                    "morphological, or others for any other route")
    lens: str = Field(description="one of the brief's lenses")
    description: str = Field(description="the hypothesis: what behaviour or mechanism, and why "
                                         "it should carry default risk the model misses - and "
                                         "where it came from, as its engine's guide asks (the "
                                         "theory, the contrast, the source field, the grid "
                                         "cell, or for others the route). Not a formula")
    measures: list[str] = Field(description="2 to 4 different ways to measure it - each a "
                                            "candidate feature (or, at L3, data to request) "
                                            "in one line: what, over what window, against what")
    data: str = Field(description="the columns and sources it uses. For L3 within a scope: "
                                  "the scope variables it needs, spelled exactly as scope() "
                                  "lists them. Beyond scope: the data and where it would "
                                  "come from")
    same_as: str = Field(default="", description="the name of the earlier idea this one is - "
                                                 "the same claim about who defaults and why, "
                                                 "however worded - from Ideas on the board or "
                                                 "the earlier ideas in this run's draw: it "
                                                 "keeps that idea's record. Empty for a new idea")
    differs: str = Field(default="", description="when it reads like an earlier idea but is not "
                                                 "it: what it claims that the earlier one does "
                                                 "not. Empty otherwise")
    sources: list[str] = Field(default_factory=list,
                               description="the wiki's knowledge points this idea draws on, by "
                                           "id (kp-0042) - from wiki_retrieve, wiki_read or a "
                                           "drawn theme. Their counts follow the features "
                                           "built from it: held up in evaluation, or failed. "
                                           "Empty when it draws on none")
    beyond_scope: bool = Field(description="L3 only: true when the data lies outside every "
                                           "scope - external information, strategies applied "
                                           "(RLA), calling or contact history, ...; false "
                                           "otherwise")


class Ideas(BaseModel):
    """The ideas, before any proposal: more than the run can spend, through different lenses."""
    ideas: list[Idea]
    carry: list[str] = Field(default_factory=list, description="names of earlier runs' ideas (Ideas on the board, "
                                         "in your brief) that fit this direction: they join "
                                         "this run's draw with their record, beside the "
                                         "earlier ideas it starts with. Empty when none fits")


def _dump(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, default=str)


def for_agent(session: Session, toolset: str | None = None) -> list[Any]:
    """The run's tools as SDK function tools, bound to the session - or those of one
    toolset, such as the ideas stage's."""
    from agents import function_tool

    @function_tool(name_override="catalog")
    def _catalog(query: str = "") -> str:
        """Search model columns, extra sources and the scopes; empty query = overview.

        Args:
            query: keywords, e.g. "payment returned".
        """
        return _dump(catalog(session, query))

    @function_tool(name_override="scope")
    def _scope(query: str = "", status: str = "", table: str = "", scope_name: str = "") -> str:
        """The scopes' variables: scope, name, table, description, and whether the model
        uses them.

        Args:
            query: keywords in a variable's name or description, e.g. "decline".
            status: in_model, in_model_unused, or unused_raw (not used by the model).
            table: one table.
            scope_name: one scope, by its keyword - CAS, say. Empty = every scope.
        """
        return _dump(scope(session, query, status, table, scope_name))

    @function_tool(name_override="sample_rows")
    def _sample_rows(source: str = "model_database", n: int = 5,
                     columns: list[str] | None = None) -> str:
        """A few rows from the model database (labelled examples) or a source.

        Args:
            source: model_database, or a source name from catalog.
            n: rows to show, at most 50.
            columns: optional subset of columns.
        """
        return sample_rows(session, source, n, columns)

    @function_tool(name_override="shots")
    def _shots(category: str = "") -> str:
        """Labelled example rows, by category. Empty category = the list of categories.

        Args:
            category: a category key or name from the list, e.g. "clustering".
        """
        return shots(session, category)

    @function_tool(name_override="run_probe")
    def _run_probe(code: str, purpose: str) -> str:
        """Run exploratory code over base, raw[...] and sources[...]; returns printed output.
        raw[...] here is the first 200,000 rows of each source - for looking, not computing.

        Args:
            code: the script; print results or set `result` to a frame.
            purpose: one line saying what you are checking.
        """
        return _dump(run_probe(session, code, purpose))

    @function_tool(name_override="propose_linkage")
    def _propose_linkage(source: str, code: str, time_column: str,
                         rule: str = "strict", key: str = "") -> str:
        """Propose the point-in-time join of a source to the model ids; the analyst confirms.

        Args:
            source: the source name.
            code: a script defining link(base_ids, source).
            time_column: the source's event-date column, kept in the output.
            rule: strict (event < as_of) or inclusive (event <= as_of).
            key: the source's own column(s) it joins on, comma-separated, as the source
                names them. Recorded with the linkage: discovery then reads only the
                screen customers' rows, and aggregates by period group by it. Left
                empty, it is read from the code's on=, and the reply says what was kept.
        """
        return _dump(propose_linkage(session, source, code, time_column, rule, key or None))

    @function_tool(name_override="define_aggregate")
    def _define_aggregate(name: str, source: str, period: str, description: str,
                          code: str, window_days: int | None = None, key: str = "") -> str:
        """Summarise a long source once - temporary features per transaction, or per
        customer and period - for features to read as sources["<name>"]. No attempt is spent.

        Args:
            name: snake_case name of the aggregate, e.g. spends_7d or spends_by_month.
            source: the source it summarises; it needs a confirmed linkage.
            period: transaction (one row per id: its events before its as-of date), or
                day, week or month (one row per customer and period).
            description: one line on what its columns measure.
            code: a script defining aggregate(spark, raw). By transaction, `raw` is a chunk
                of ids' events joined by the linkage (id, as_of, the source's columns):
                group by the id. By day, week or month, `raw` is the whole source with
                `period_end` added: group by the key the linkage joins on and period_end.
            window_days: by transaction only - keep the events in this many days before
                each as-of date (7 for the last week's spend).
            key: by day, week or month only - the raw source's column(s) it groups by
                with period_end, comma-separated. Empty: the join key the source's
                linkage recorded (shown under the source's columns).
        """
        return _dump(define_aggregate(session, name, source, period, description, code,
                                      window_days, key or None))

    @function_tool(name_override="screen_feature")
    def _screen_feature(name: str, description: str, level: str, code: str,
                        idea: str = "", differs: str = "") -> str:
        """Build one feature on the screen rows, check it (seen before? explained by the
        model? new signal?) and score it against base. One attempt.

        Args:
            name: the new column's name.
            description: one sentence on what it measures and why it matters.
            level: L1 (model columns only) or L2 (reads a source or an aggregate).
            code: a script defining build(spark, sources, base).
            idea: the idea this feature tests - one of the run's ideas, by name.
            differs: when an earlier feature means much the same - what this one measures
                that it does not (another window, ratio, source or population).
        """
        # The first script of a run waits for a look at the frames: most early failures
        # are a frame's columns guessed (a source that already carries as_of, an
        # aggregate's names) - a probe costs nothing, a failed script an attempt.
        if not getattr(session, "probed", True) and not session.ledger:
            return _dump({"ok": False, "error": (
                "look before the first attempt: run_probe to print the columns, dtypes and a "
                "few rows of the frames this feature reads (base, and each sources[...] - a "
                "linked source already carries as_of), then screen it. Nothing was spent.")})
        return _dump(screen_feature(session, name, description, level, code, differs, idea))

    @function_tool(name_override="screen_request")
    def _screen_request(gap: str, sql: str, source_name: str, features: str = "",
                        idea: str = "") -> str:
        """L3: propose a data pull from a scope - the rationale and the SQL over its tables,
        in the scope's SQL dialect (the brief names it). The scope is the one its tables
        belong to.

        Args:
            gap: the rationale - what is missing, and why the direction needs it.
            sql: the SQL; select only the key, the event date and the needed columns.
            source_name: snake_case name for the new source.
            features: the features this data would enable, one per line.
            idea: the idea this request serves - one of the run's ideas, by name.
        """
        return _dump(screen_request(session, gap, sql, source_name, features, idea))

    @function_tool(name_override="propose_new_data")
    def _propose_new_data(gap: str, source_name: str, data: str, features: str = "",
                          idea: str = "") -> str:
        """L3 beyond scope: propose data the bank or the market may hold outside every scope -
        external information, strategies applied (RLA), calling or contact history ... No SQL:
        the idea is the deliverable. It is challenged like any request.

        Args:
            gap: the rationale - what is missing, and why the direction needs it.
            source_name: snake_case name for the new source.
            data: the data it needs and where it would come from - the system or team that
                holds it, its grain, how far back it should go.
            features: the features this data would enable, one per line.
            idea: the idea this request serves - one of the run's ideas, by name.
        """
        return _dump(propose_new_data(session, gap, source_name, data, features, idea))

    @function_tool(name_override="challenge_request")
    def _challenge_request(intent: str, verdict: str, reasoning: str,
                           columns: list[str] | str | None = None, code: str = "") -> str:
        """Challenge your own proposal: can its information be built from the data that exists
        now? Record the verdict; a construction you give is run on the screen rows, and one
        that runs drops the request.

        Args:
            intent: the proposal, e.g. "R1".
            verdict: constructible, partly or new - can its information be built from current data?
            reasoning: two or three sentences - what exists now, and what does not.
            columns: the existing columns a construction uses (a list).
            code: required for constructible, welcome for partly: a script defining
                build(spark, sources, base) returning the id column and one column, `proxy`.
        """
        return _dump(challenge_request(session, intent, verdict, reasoning, columns, code))

    @function_tool(name_override="report_findings")
    def _report_findings(summary: str) -> str:
        """End the run with your findings. The run stops here.

        Args:
            summary: per feature this run verified, what it measures and why; what failed;
                data requests. Only this run's work - earlier directions' features are not
                yours to report. For a linkage job, one line on how the join works.
        """
        return _dump(report_findings(session, summary))

    @function_tool(name_override="draw_theme")
    def _draw_theme() -> str:
        """An open exploration - no direction from the user: draw this round's theme from
        the pool, the one earlier runs explored least - a pattern a reviewed case showed
        before a made theme, with the case to read. Give the round's ideas about it."""
        from agent.themes import draw_theme

        return _dump(draw_theme(session))

    @function_tool(name_override="engine")
    def _engine(name: str) -> str:
        """An idea engine's full method: its core question, where its knowledge comes
        from, how to run it, and examples - the theory library, the grid's axes, the
        shapes worth borrowing.

        Args:
            name: mechanism, contrastive, analogy, morphological or others.
        """
        from agent.engines import engine_guide

        return _dump(engine_guide(name))

    @function_tool(name_override="wiki_retrieve")
    def _wiki_retrieve(engine: str, query: str) -> str:
        """What the wiki knows for an idea engine: the query is routed within the
        engine's reach - mechanism and contrastive in-domain (the home subdomain, its
        cases, the lessons of earlier runs), analogy cross-domain (other domains and
        their cases' summaries) - expanded with related words and searched; returns the
        route and the best knowledge points and passages - to inspire ideas, not to limit
        them. Cite the points an idea draws on in its sources.

        Args:
            engine: mechanism, contrastive, analogy, morphological or others.
            query: what you are after, in words, e.g. "payments falling behind spend".
        """
        from agent import wiki
        from agent.retrieve import retrieve

        out = retrieve(query, engine, session.access(), session.ws.cfg, wiki.WIKI_DIR)
        if out.get("ok"):
            session.emit("wiki_retrieved", engine=engine, query=query, round=session.round + 1,
                         offered=out["offered"], route=out["route"], keywords=out["keywords"],
                         hits=[{k: h[k] for k in ("id", "kind", "page", "score", "helpful", "harmful", "text")}
                               for h in out["hits"]], **({"note": out["note"]} if out.get("note") else {}))
        return _dump(out)

    @function_tool(name_override="wiki_search")
    def _wiki_search(query: str, domain: str = "", kind: str = "") -> str:
        """Search the wiki - the domains, their pages and cases, the engines - by words;
        returns the best pages with their summary and the lines that match.

        Args:
            query: words, e.g. "bust out spend before default".
            domain: a domain or a subdomain, e.g. fraud or credit_risk/cdss_us_sbs.
                Empty = all you may read.
            kind: domain, subdomain, page, case, cases_summary, cognitive or experiment.
                Empty = all.
        """
        from agent.wiki import search

        return _dump(search(query, session.access(), domain, kind))

    @function_tool(name_override="wiki_read")
    def _wiki_read(page: str) -> str:
        """Read one wiki page in full, with the pages it links to - follow them with
        wiki_read again.

        Args:
            page: its id, as the index or a search gives it, e.g.
                domains/credit_risk/cdss_us_sbs/bust_out; a domain's or
                subdomain's name reads its index.
        """
        from agent.wiki import read

        return _dump(read(page, session.access()))

    tools = {"draw_theme": _draw_theme, "engine": _engine, "wiki_retrieve": _wiki_retrieve,
             "wiki_search": _wiki_search,
             "wiki_read": _wiki_read, "catalog": _catalog, "scope": _scope, "sample_rows": _sample_rows, "shots": _shots,
             "run_probe": _run_probe,
             "propose_linkage": _propose_linkage, "define_aggregate": _define_aggregate,
             "screen_feature": _screen_feature,
             "screen_request": _screen_request, "propose_new_data": _propose_new_data,
             "challenge_request": _challenge_request,
             "report_findings": _report_findings}
    names = TOOLSETS[toolset or ("l3" if session.l3_only else session.kind)]
    return [tools[name] for name in names if name != "draw_theme" or session.explore]
