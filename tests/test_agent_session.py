"""The agent's tools end to end on the synthetic use case, with no LLM.

The synthetic data plants a real signal (share of 90-day spend paid back) and
a leak (collections spends after as_of for defaulters). These tests drive the
session the way the agent would and check that the first verifies through a
point-in-time linkage, and that the second cannot get through.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from agent.execution import check_code
from agent.session import AutoApprover, RunParams, Session
from agent.tools import propose_linkage, screen_request, screen_feature
from agent.synthetic import generate
from agent.workspace import Workspace
from validation.config import load_config

LINK = '''
def link(base_ids, source):
    ids = base_ids.copy()
    parts = ids["id"].str.split("_")
    ids["customer_id"] = parts.str[0]
    ids["as_of"] = pd.to_datetime(parts.str[1], format="%Y%m%d")
    out = ids.merge(source, on="customer_id")
    out["event_dt"] = pd.to_datetime(out["event_dt"])
    return out[out["event_dt"] < out["as_of"]]
'''

LEAKY_LINK = LINK.replace('out[out["event_dt"] < out["as_of"]]', "out")

PAY_TO_SPEND = '''
def build(spark, sources, base):
    def window_sum(frame):
        recent = frame[frame["event_dt"] >= frame["as_of"] - pd.Timedelta(days=90)]
        return recent.groupby("id")["amount"].sum()
    paid, spent = window_sum(sources["payments"]), window_sum(sources["spends"])
    out = base[["id"]].copy()
    p = out["id"].map(paid).fillna(0.0)
    s = out["id"].map(spent).fillna(0.0)
    out["pay_to_spend_90d"] = np.where(s > 0, p / s, np.nan)
    return out
'''


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = generate(tmp_path_factory.mktemp("syn") / "data", n_customers=2500, seed=1)
    return _workspace_at(root)


def _workspace_at(root):
    raw = yaml.safe_load(open("configs/synthetic_agent.yaml"))
    text = json.dumps(raw).replace("data/synthetic_agent", str(root))
    payload = json.loads(text)
    payload["agent"]["run_dir"] = str(root.parent / "runs")
    path = root.parent / "cfg.yaml"
    path.write_text(yaml.safe_dump(payload))
    return Workspace.from_config(load_config(path))


def test_workspace_sees_sources_scope_and_no_target(workspace, tmp_path):
    assert sorted(workspace.sources()) == ["balances", "payments", "spends"]
    scope = workspace.scope()
    assert set(scope["status"]) == {"in_model", "unused_raw"}
    hits = workspace.catalog("payment returned")["matches"]
    assert any(h["where"] == "source:payments" and h["column"] == "returned" for h in hits)
    import pandas as pd
    base = pd.read_parquet(workspace.write_base(tmp_path / "base.parquet"))
    assert "default" not in base.columns


def test_guard_refuses_file_access():
    assert check_code("df = pd.read_csv('data/x/test.csv')")
    assert check_code("import os\n")
    assert check_code("open('x')")
    assert check_code("def build(spark, sources, base):\n    return base") is None


@pytest.fixture
def no_history(workspace, tmp_path):
    """A run folder with no earlier directions in it - for tests that repeat a feature
    or a request across sessions on purpose, which the memory would otherwise refuse."""
    old = workspace.cfg.agent.run_dir
    workspace.cfg.agent.run_dir = str(tmp_path / "runs")
    yield workspace
    workspace.cfg.agent.run_dir = old


def _session(workspace, direction, **kwargs):
    """A session for tests that are not about the level split: no shares, so a
    test's L1 feature or L3 request is never refused by the random draw."""
    session = Session(workspace, direction, **kwargs)
    session.quota = {}
    return session


def test_each_kind_of_run_is_briefed_with_its_skills(workspace):
    from agent.composer import compose as brief
    linkage_brief = brief

    direction = Session(workspace, "x", params=RunParams(K=1, min_capture_gain=0.01))
    assert list(direction.skills) == ["ideas", "data_sourcing", "feature", "evaluate"]
    text = brief(direction)
    assert "## Skill: feature" in text and "def build(spark, sources, base)" in text
    assert "capture rate (top" in text and "report_findings" in text
    linkage = Session(workspace, "Link spends", kind="linkage", source="spends")
    assert list(linkage.skills) == ["data_sourcing"]
    assert "## Skill: data_sourcing" in linkage_brief(linkage)


def test_planted_feature_verifies_through_linkage(workspace):
    session = _session(workspace, "payments vs spend", approver=AutoApprover(), params=RunParams(K=3))
    for source in ("payments", "spends"):
        reply = propose_linkage(session, source, LINK, "event_dt")
        assert reply["ok"], reply
        assert reply["checks"]["point_in_time_violations"] == 0
    reply = screen_feature(session, "pay_to_spend_90d", "share of spend repaid", "L2",
                                   PAY_TO_SPEND)
    assert reply["verified"], reply
    assert reply["gini_gain"] > 0.03 and reply["capture_gain"] is not None
    built = session.ledger[-1]["complexity"]
    assert (built["tables"], built["depth"], built["time_windows"]) == (2, 1, 1)
    assert built["input_columns"] == ["amount"]     # event_dt, as_of and id place rows
    events = [e["event"] for e in session.events]
    assert "approval_required" in events and "feature_verified" in events
    assert (session.run_dir / "features" / "pay_to_spend_90d.py").exists()


def test_leaky_linkage_is_refused_before_the_user_sees_it(workspace):
    asked = []

    class Recorder(AutoApprover):
        def request(self, kind, payload):
            asked.append(kind)
            return super().request(kind, payload)

    session = _session(workspace, "collections", approver=Recorder(), params=RunParams(K=2))
    reply = propose_linkage(session, "spends", LEAKY_LINK, "event_dt")
    assert not reply["ok"]
    assert reply["point_in_time_violations"] > 0
    assert asked == []


def test_unlinked_source_costs_nothing_and_target_and_attempts_are_enforced(workspace, tmp_path):
    workspace.cfg.discovery.additional_data.linkage_dir = str(tmp_path / "empty_linkage")
    session = _session(workspace, "x", params=RunParams(K=1))
    reply = screen_feature(session, "f1", "d", "L2",
                                   'def build(spark, sources, base):\n    return sources["spends"]')
    assert not reply["ok"] and "no confirmed linkage" in reply["error"]
    assert session.attempts == 0

    ratio = '''
def build(spark, sources, base):
    out = base[["id"]].copy()
    out["util_x_delinq"] = base["utilization"] * (1 + base["num_delinq_12m"])
    return out
'''
    first = screen_feature(session, "util_x_delinq", "d", "L1", ratio)
    assert first["intent"] == "I1" and session.max_attempts == 3
    # K is a target of results: once one is verified, no more are taken.
    session.ledger[0]["verified"] = True
    met = screen_feature(session, "again", "d", "L1", ratio.replace("util_x_delinq", "again"))
    assert not met["ok"] and "the target of 1 is met" in met["error"]
    # Short of the target, the attempts still end the run.
    session.ledger[0]["verified"] = False
    session.attempts = session.max_attempts
    capped = screen_feature(session, "again", "d", "L1", ratio.replace("util_x_delinq", "again"))
    assert not capped["ok"] and "all 3 attempts are used" in capped["error"]


def test_a_failed_script_comes_back_short_with_the_columns_it_had(workspace):
    session = _session(workspace, "x", params=RunParams(K=3))
    broken = """
def build(spark, sources, base):
    out = base[["id", "as_of"]].copy()
    return out
"""
    first = screen_feature(session, "f1", "d", "L1", broken)
    # Its own line and the error - not a page of pandas frames.
    assert first["reason"] == ("script failed: line 3: out = base[[\"id\", \"as_of\"]].copy()\n"
                               "KeyError: \"['as_of'] not in index\"")
    assert first["frames"]["base"][0] == "id" and "as_of" not in first["frames"]["base"]
    assert "next" not in first
    # Two in a row: stop patching and look.
    second = screen_feature(session, "f2", "d", "L1", broken.replace("f1", "f2"))
    assert "2 scripts in a row failed" in second["next"] and "run_probe" in second["next"]
    assert "lessons" not in second                              # the gate handles scripts
    # ... and the next screen waits for a look at the data, at no cost.
    waits = screen_feature(session, "f3", "d", "L1", broken.replace("f1", "f3"))
    assert not waits["ok"] and "look before the next attempt" in waits["error"]
    assert session.attempts == 2
    from agent.tools import run_probe

    run_probe(session, "print(base.columns.tolist())", "what base holds")
    assert screen_feature(session, "f3", "d", "L1", broken.replace("f1", "f3"))["intent"] == "I3"


def test_c1_makes_the_redundancy_call_not_the_screen_guard(workspace):
    from agent.checks import REBUILT

    # The guard sits above C1's limit, so a feature C2 saves from C1 is fitted.
    assert workspace.screener.redundancy_max_abs == REBUILT > workspace.cfg.agent.checks.max_model_rho
    # The screen fits the model the evaluation fits: its objective, and the config's params.
    from validation.plugins import model_params

    assert workspace.screener.params["objective"] == model_params(workspace.cfg)["objective"] \
        == ("binary:logistic" if workspace.cfg.model.task == "binary" else "reg:squarederror")


def test_repeated_failures_become_a_lesson_and_old_results_are_cut():
    from agents.run import CallModelData, ModelInputData

    from agent.agent import KEEP_FULL, _trim_old_outputs
    from agent.tools.screen import lessons

    redundant = "is redundant: |rho|=0.99 against the existing column 'tenure_months', above"
    explained = "explained by the model: |ρ| 0.93 with the model column `tenure_months` (above 0.9)"
    ledger = [{"reason": redundant}, {"reason": explained}, {"reason": "Gini gain -0.01 is not above"}]
    assert lessons(ledger) == ["2 features were redundant with `tenure_months` - a ratio, "
                               "difference or rescaling of it re-derives it; build on other columns"]

    outputs = [{"type": "function_call_output", "call_id": str(i), "output": "x" * 2000}
               for i in range(KEEP_FULL + 2)]
    items = [{"role": "user", "content": "go"}, *outputs]
    sent = _trim_old_outputs(CallModelData(model_data=ModelInputData(input=items, instructions="i"),
                                           agent=None, context=None)).input
    assert [len(i["output"]) < 2000 for i in sent[1:]] == [True, True] + [False] * KEEP_FULL
    assert items[1]["output"] == "x" * 2000                       # the conversation keeps it whole


def test_a_running_script_is_stopped_at_once_and_a_slow_one_times_out(tmp_path):
    import time

    import pandas as pd

    from agent.execution import run_code

    base = tmp_path / "base.parquet"
    pd.DataFrame({"id": ["a"]}).to_parquet(base)
    forever = "while True:\n    pass"
    common = dict(workdir=tmp_path / "w", engine="pandas", id_col="id", base_path=base)
    start = time.perf_counter()
    stopped = run_code(forever, "probe", tag="s", timeout_s=60,
                       should_stop=lambda: time.perf_counter() - start > 1, **common)
    assert stopped.error == "stopped by the user" and time.perf_counter() - start < 5
    slow = run_code(forever, "probe", tag="t", timeout_s=1, **common)
    assert slow.error.startswith("timed out after 1s - vectorise")


def test_an_earlier_rounds_idea_stays_in_the_order(workspace):
    from agent.agent import _work_order
    from agent.board import round_board

    session = _session(workspace, "x", params=RunParams(K=3))
    session.ideas = [{"name": "pay_gap", "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": "analogy", "round": 1},
                     {"name": "tenure_curve", "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": "mechanism", "round": 2}]
    session.round_ideas, session.round = session.ideas[1:], 2
    assert set(_work_order(session)) == {"pay_gap", "tenure_curve"}
    assert {i["name"]: i["round"] for i in round_board(session)} == {"pay_gap": 1, "tenure_curve": 2}


def test_an_idea_like_an_earlier_rounds_is_sent_back_to_work_that_one(no_history):
    from agent.tools.ideas import _same_as

    session = _session(no_history, "x", params=RunParams(K=3))
    session.ideas = [{"name": "payment_shortfall", "round": 1,
                      "description": "months the payment falls short of the statement balance"}]
    again = [{"name": "payment_gap", "description": "months the payment falls short of the statement balance"}]
    problem = _same_as(session, again, [])
    assert "'payment_shortfall' of round 1" in problem and 'idea="payment_shortfall"' in problem


def test_an_idea_or_request_name_of_an_earlier_run_is_taken(no_history):
    import json

    from agent.tools.data_pull import _can_propose
    from agent.tools.ideas import record_ideas

    first = _session(no_history, "x", params=RunParams(K=2, levels=["L3"]))
    first.ideas = [{"name": "decline_streaks", "round": 1, "description": "d"}]
    (first.run_dir / "ideas.json").write_text(json.dumps(first.ideas))
    (first.run_dir / "data_requests.json").write_text(json.dumps(
        [{"intent": "R1", "source_name": "cas_declines", "status": "dropped"}]))
    second = _session(no_history, "y", params=RunParams(K=2, levels=["L3"]))
    reply = record_ideas(second, [{"name": "decline_streaks", "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": "mechanism", "lens": "trend",
                                   "level": "L3", "beyond_scope": True, "description": "runs of declines",
                                   "measures": ["a b", "c d"], "data": "declines from the auth system monthly"}])
    assert not reply["ok"] and f"idea of run {first.run_id}" in reply["error"]
    second.ideas = [{"name": "other"}]                         # past the ideas stage
    taken = _can_propose(second, "cas_declines")
    assert not taken["ok"] and f"run {first.run_id} (dropped)" in taken["error"]


def test_an_idea_whose_features_carry_no_signal_is_worked_later_not_refused(workspace):
    from agent.board import idea_standing, order_ideas
    from agent.tools.screen import idea_of

    assert idea_of("pay_gap_v3", []) == idea_of("pay_gap_final", []) == "pay_gap"
    assert idea_of("pay_gap_60d_fixed", [{"name": "pay_gap_60d"}]) == "pay_gap_60d"
    session = _session(workspace, "x", params=RunParams(K=3))
    session.ideas = session.round_ideas = [{"name": "pay_gap", "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": "analogy"},
                                           {"name": "tenure_curve", "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": "mechanism"}]
    copy = "def build(spark, sources, base):\n    out = base[['id']].copy()\n    out['{n}'] = base['{c}'] * 2\n    return out"
    # A failed script says nothing about the idea: it does not count against it.
    broken = "def build(spark, sources, base):\n    return base[['id', 'as_of']]"
    assert screen_feature(session, "pay_gap", "d", "L1", broken)["reason"].startswith("script failed")
    session.failed_streak = 0
    # Two features the model already has (C1): the idea draws low ...
    for name, column in (("pay_gap_v1", "income_est"), ("pay_gap_v2", "credit_limit")):
        reply = screen_feature(session, name, "d", "L1", copy.format(n=name, c=column),
                               differs="another base column")
        assert reply["reason"].startswith("explained by the model") and reply["checks"]["max_model_rho"] > 0.9
        assert reply["checks"]["nearest"] == column
    standing = {i["name"]: i for i in reply["ideas"]}
    assert standing["pay_gap"]["status"] == "low" and standing["pay_gap"]["p_useful"] == 0.333   # misses count half
    assert standing["pay_gap"]["measures_left"] == 0 and standing["tenure_curve"]["measures_left"] == 0
    assert set(reply["work_next"]) == {"pay_gap", "tenure_curve"}
    # ... and is worked later - Thompson sampling, not a ban:
    low, fresh = (dict(name="pay_gap", **idea_standing(["none", "none"])),
                  dict(name="tenure_curve", **idea_standing([])))
    firsts = [order_ideas([low, fresh], seed=str(i))[0] for i in range(400)]
    assert 0 < firsts.count("pay_gap") < firsts.count("tenure_curve")
    third = screen_feature(session, "pay_gap_v3", "d", "L1", copy.format(n="pay_gap_v3", c="tenure_months"),
                           differs="tenure, not money")
    assert "intent" in third and session.attempts == 4           # still screened


def test_bad_contract_is_reported_not_raised(workspace):
    session = _session(workspace, "x", params=RunParams(K=2))
    reply = screen_feature(session, "two_cols", "d", "L1",
                                   "def build(spark, sources, base):\n    return base")
    assert reply["verified"] is False
    assert "exactly one feature column" in reply["reason"]
    states = [e["state"] for e in session.events if e["event"] == "code_status"]
    assert states == ["running", "error"]


def test_evaluation_pools_features_across_runs_and_combines_them(no_history):
    workspace = no_history
    from agent.evaluate import Evaluation, feature_pool

    workspace.cfg.analysis.shap.enabled = False
    first = _session(workspace, "payments vs spend", params=RunParams(K=1))
    for source in ("payments", "spends"):
        assert propose_linkage(first, source, LINK, "event_dt")["ok"]
    assert screen_feature(first, "pay_to_spend_90d", "d", "L2", PAY_TO_SPEND)["verified"]

    # A second direction may not reuse the name - a name is one feature, across runs.
    second = _session(workspace, "utilisation", params=RunParams(K=1, min_gini_gain=-1.0))
    util = """
def build(spark, sources, base):
    out = base[["id"]].copy()
    out["{n}"] = base["income_est"] / base["credit_limit"]
    return out
"""
    taken = screen_feature(second, "pay_to_spend_90d", "d", "L1", util.format(n="pay_to_spend_90d"))
    assert not taken["ok"] and f"run {first.run_id}" in taken["error"]
    checks = workspace.cfg.agent.checks
    limit, checks.max_model_rho = checks.max_model_rho, None  # this test is about pooling, not C1
    try:
        assert screen_feature(second, "income_to_limit", "d", "L1", util.format(n="income_to_limit"),
                              differs="income against the limit, not payments against spend")["verified"]
    finally:
        checks.max_model_rho = limit

    pool = {f["key"] for f in feature_pool(workspace)}
    a, b = f"{first.run_id}:pay_to_spend_90d", f"{second.run_id}:income_to_limit"
    assert {a, b} <= pool

    evaluation = Evaluation(workspace, [a, b], {"both": [a, b]})
    out = evaluation.run()
    variants = {row["variant"]: row for row in out["comparison"]}
    col_a = "pay_to_spend_90d"                      # names are unique across runs: no suffix
    assert {"base", f"loi__{col_a}", "combo__both"} <= set(variants)
    assert variants[f"loi__{col_a}"]["gini_gain_test"] > 0.03
    # The variable Gini on test: the feature alone as a score, as check C2 reads it.
    assert 0.05 < out["feature_stats"][col_a]["variable_gini"] <= 1
    from agent.evaluate import evaluation_results
    # Beside it on the results, the same on the screen rows, as discovery measured it.
    row = next(r for r in evaluation_results(workspace)
               if r["eval_id"] == evaluation.eval_id and r["variant"] == f"loi__{col_a}")
    assert 0 < row["screen_variable_gini"] <= 1 and row["variable_gini"] is not None
    # Accuracy's gain always shows; its raw values per split stay out of the table.
    assert "accuracy_gain_test" in variants[f"loi__{col_a}"] and "accuracy_test" not in variants["base"]
    assert row["metric_gain"]["accuracy"] is not None and "accuracy_deviation" in row["metric_gain"]
    assert evaluation.events[-1]["event"] == "eval_done"
    # Segmentation: every model's score on each test row is kept; features are cut by a
    # column, each by its latest evaluation that kept its scores.
    from agent.segments import segment_columns, segment_features, segments

    assert (evaluation.folder / "predictions.parquet").exists()
    columns = {c["name"]: c for c in segment_columns(workspace)}
    assert columns["utilization"]["kind"] == "numeric" and len(columns["utilization"]["quartiles"]) == 5
    features = {f["name"]: f for f in segment_features(workspace)}
    assert {col_a, "both"} <= set(features) and features[col_a]["eval_id"] == evaluation.eval_id
    pick = features[col_a]["id"]
    def util(lo=None, hi=None):
        return {"column": "utilization", "lo": lo, "hi": hi}

    cut = segments(workspace, [pick, features["both"]["id"]], [
        {"label": "< 0.3", "conditions": [util(hi=0.3)]},
        {"label": "0.3 – 0.6", "conditions": [util(0.3, 0.6)]},
        {"label": "≥ 0.6", "conditions": [util(lo=0.6)]}])
    assert [r["label"] for r in cut["segments"]] == ["All of test", "< 0.3", "0.3 – 0.6", "≥ 0.6"]
    assert sum(r["n"] for r in cut["segments"][1:]) == cut["segments"][0]["n"]
    whole = cut["segments"][0]
    assert whole["base"]["adj_gini"] is not None and set(whole["features"]) == set(cut["picks"])
    assert whole["features"][pick]["adj_gini"]["gain"] == \
        pytest.approx(variants[f"loi__{col_a}"]["gini_gain_test"], abs=1e-6)
    # The Metrics page's metrics: Gini, capture at each share, accuracy and the rest.
    names = [m["name"] for m in cut["metrics"]]
    assert names[0] == "adj_gini" and "capture@0.05" in names and "accuracy" in names
    assert "accuracy_deviation" in names
    # A tree: one segment split again by another column, the other left whole - and
    # rows no segment holds a row of their own.
    tree = segments(workspace, [pick], [
        {"label": "util < 0.5 · delinq 0", "conditions": [util(hi=0.5), {"column": "num_delinq_12m", "eq": 0}]},
        {"label": "util < 0.5 · delinq other",
         "conditions": [util(hi=0.5), {"column": "num_delinq_12m", "not_in": [0]}]},
        {"label": "util ≥ 0.6", "conditions": [util(lo=0.6)]}])
    labels = [r["label"] for r in tree["segments"]]
    assert labels[:4] == ["All of test", "util < 0.5 · delinq 0", "util < 0.5 · delinq other", "util ≥ 0.6"]
    assert labels[4] == "Not in any segment"                           # 0.5 - 0.6 is in none
    assert sum(r["n"] for r in tree["segments"][1:5]) == tree["segments"][0]["n"]
    with pytest.raises(ValueError, match="no column"):
        segments(workspace, [pick], [{"label": "x", "conditions": [{"column": "not_a_column", "eq": 1}]}])
    with pytest.raises(ValueError, match="pick at least one"):
        segments(workspace, [], [{"label": "x", "conditions": [util(hi=0.5)]}])

    # A combination by itself: its members get no model alone, and no row says
    # they were "not trained".
    from agent.evaluate import evaluation_results

    alone = Evaluation(workspace, [], {"both": [a, b]})
    trained = {row["variant"] for row in alone.run()["comparison"]}
    assert trained == {"base", "combo__both"}
    rows = [r for r in evaluation_results(workspace) if r["eval_id"] == alone.eval_id]
    assert [r["variant"] for r in rows] == ["combo__both"]

    # Base + every passing feature, together: one more combination, added by the
    # evaluation itself after the verdicts.
    from agent.evaluate import TOGETHER, evaluation_status, list_evaluations

    verdict = workspace.cfg.verdict
    kept = verdict.min_gini_gain, verdict.max_shap_rank_pct
    verdict.min_gini_gain, verdict.max_shap_rank_pct = -1.0, 1.0      # both pass
    try:
        together = Evaluation(workspace, [a, b], {}, together="passing")
        done = together.run()
    finally:
        verdict.min_gini_gain, verdict.max_shap_rank_pct = kept
    passed = [v["feature"] for v in done["verdicts"] if v["verdict"] == "PASS"]
    assert len(passed) == 2 and not done["together_note"]
    name = TOGETHER["passing"]
    assert f"combo__{name}" in {r["variant"] for r in done["comparison"]}
    assert f"combo__{name}" in done["score_cutoffs"]
    assert (Path(done["output_dir"]) / "models" / f"combo__{name}.json").exists()
    listed = next(e for e in list_evaluations(workspace) if e["eval_id"] == together.eval_id)
    assert listed["combinations"][name]["auto"] and listed["combinations"][name]["columns"] == passed
    # "all": every single that reached modelling - here without lowering any bar.
    latest = Evaluation(workspace, [a, b], {}, together="all")
    every = latest.run()
    assert f"combo__{TOGETHER['all']}" in {r["variant"] for r in every["comparison"]}
    # It trains in the evaluation's own run, beside the singles - no second run.
    assert not (latest.folder / "together").exists()
    assert (Path(every["output_dir"]) / "models" / f"combo__{TOGETHER['all']}.json").exists()
    # The pool knows what became of each feature.
    status = evaluation_status(workspace)
    assert status[a]["single"]["eval_id"] == latest.eval_id and "both" in [c["name"] for c in status[a]["combinations"]]

    # The board: an evaluated feature says so - and nothing measured out of time;
    # a removed one too. Its id is the one the metrics results carry.
    from agent.board import board_rows

    def board(name, run):
        return next(r for r in board_rows(workspace) if r["name"] == name and r["run_id"] == run)
    row = board("pay_to_spend_90d", first.run_id)
    assert row["sent"] == "evaluated" and "verdict" not in row
    assert not any(k.startswith("oot") for k in row)
    assert row["feature_id"] in {r["key"] for r in evaluation_results(workspace)}
    assert first.delete_intent("pay_to_spend_90d")
    assert board("pay_to_spend_90d", first.run_id)["sent"] == "evaluated · removed"

    # The base model is the same in the next evaluation: kept, then reused - not retrained.
    logs = lambda e: " ".join(x.get("message", "") for x in e.events if x["event"] == "eval_log")  # noqa: E731
    assert "reusing the kept model" not in logs(evaluation)
    again = Evaluation(workspace, [b], {})
    rerun = again.run()
    assert "base: reusing the kept model" in logs(again)
    base_row = lambda o: next(r for r in o["comparison"] if r["variant"] == "base")  # noqa: E731
    assert base_row(rerun)["adj_gini_test"] == base_row(out)["adj_gini_test"]


def test_a_request_in_a_mixed_run_is_challenged_not_put_to_the_analyst(no_history):
    sql = ("SELECT customer_id, trans_dt, auth_decline_cnt_30d FROM wwcas_synthetic "
           "WHERE trans_dt >= '2023-01-01'")
    asked = []

    class Recorder:
        def ask(self, kind, payload):
            asked.append(kind)

    session = _session(no_history, "x", approver=Recorder(),
                       params=RunParams(K=2, levels=["L1", "L3"]))
    reply = screen_request(session, "declines are missing", sql, "declines")
    assert reply["recorded"] and "challenge R1" in reply["next"] and asked == []
    assert sql in (session.run_dir / "data_requests" / "R1_declines.sql").read_text()
    assert session.pending_at("L3") == 1 and session.results_at("L3") == 0


def test_a_dropped_source_is_seen_schema_first_then_usable(workspace):
    import pandas as pd

    extra = workspace.extra_dir
    (extra / "declines_data_sample.json").write_text(json.dumps(
        {"customer_id": ["Customer ID", ["1"]], "event_dt": ["Date", ["2024-01-01"]]}))
    try:
        assert workspace.sources()["declines"].usable is False
        pd.DataFrame({"customer_id": ["1"], "event_dt": ["2024-01-01"]}).to_parquet(
            extra / "declines.parquet")
        assert workspace.sources()["declines"].usable is True
    finally:
        for name in ("declines_data_sample.json", "declines.parquet"):
            (extra / name).unlink(missing_ok=True)


def test_discovery_reads_a_sources_fe_cut_and_evaluation_the_whole(no_history):
    import pandas as pd

    workspace = no_history                   # no screen cut from an earlier test's run
    extra = workspace.extra_dir
    whole = workspace.sources()["payments"].data_path
    cut = extra / f"payments_fe{whole.suffix}"
    session = _session(workspace, "payments cut")
    assert session.raw_paths()["payments"] == str(whole)
    pd.read_parquet(whole).head(10).to_parquet(cut)
    try:
        src = workspace.sources()["payments"]
        assert "payments_fe" not in workspace.sources()          # not a source of its own
        assert src.data_path == whole and src.discovery_path == cut
        assert session.raw_paths()["payments"] == str(cut)
    finally:
        cut.unlink(missing_ok=True)


def test_the_analysts_capture_gate_can_hold_back_a_gini_win(no_history):
    workspace = no_history
    session = _session(workspace, "payments vs spend",
                       params=RunParams(K=1, min_gini_gain=0.0, min_capture_gain=1.0))
    for source in ("payments", "spends"):
        assert propose_linkage(session, source, LINK, "event_dt")["ok"]
    reply = screen_feature(session, "pay_to_spend_90d", "d", "L2", PAY_TO_SPEND)
    assert reply["gini_gain"] > 0.03 and not reply["verified"]
    assert "capture rate (top" in reply["reason"]
    assert reply["gates"] == {"adj_gini": 0.0, "capture": 1.0}


def test_a_run_screens_on_the_metrics_the_analyst_chose(no_history):
    from validation.plugins import improvement

    workspace = no_history
    # Only the model's task's metrics, and capture: an error of an amount is not on offer.
    with pytest.raises(ValueError, match="screen metrics \\['rmse'\\]"):
        RunParams(screen_metrics={"rmse": 0.0}).resolve(workspace)
    session = _session(workspace, "payments vs spend",
                       params=RunParams(K=1, screen_metrics={"accuracy": 1.0}))
    assert session.params.screen_metrics == {"accuracy": 1.0}
    for source in ("payments", "spends"):
        assert propose_linkage(session, source, LINK, "event_dt")["ok"]
    reply = screen_feature(session, "pay_to_spend_90d", "d", "L2", PAY_TO_SPEND)
    # Gini still shows, but the gate is accuracy's: a gain no feature can reach.
    assert reply["gini_gain"] > 0.03 and not reply["verified"]
    assert set(reply["gains"]) == {"accuracy"} and reply["gains"]["accuracy"] is not None
    assert "Accuracy gain" in reply["reason"] and reply["gates"] == {"accuracy": 1.0}
    # An error's gain is its fall.
    assert improvement("rmse", 2.0, 1.5) == 0.5 and improvement("accuracy", 0.5, 0.7) == pytest.approx(0.2)


def test_a_run_capped_at_simple_refuses_a_feature_above_it_before_it_runs(no_history):
    workspace = no_history
    with pytest.raises(ValueError, match="max_complexity"):
        RunParams(max_complexity="hard").resolve(workspace)
    assert RunParams().resolve(workspace).max_complexity == "complex"        # no limit
    session = _session(workspace, "payments vs spend", params=RunParams(K=1, max_complexity="simple"))
    from agent.composer import compose

    assert "Feature complexity: up to simple" in compose(session)
    attempts = session.attempts
    # Eight operations on three model columns: moderate, above the cap.
    busy = ('def build(spark, sources, base):\n    out = base[["id"]].copy()\n'
            '    out["stretch"] = ((base["revolving_bal"] - base["credit_limit"] * 0.5) / base["income_est"]\n'
            '                      + (base["revolving_bal"] > base["credit_limit"]) * 2 - 1).clip(-3, 3)\n'
            '    return out\n')
    reply = screen_feature(session, "balance_stretch", "d", "L1", busy)
    assert not reply["ok"] and "it is moderate - this run takes features up to simple" in reply["error"], reply
    assert "operators" in reply["error"] and "inputs 3 > 2" in reply["error"]
    # What to do about each count that is over, not just "simplify".
    assert "Keep the build to 6 operations" in reply["error"] and "at most 2 data columns" in reply["error"]
    assert session.attempts == attempts                                         # nothing spent
    # A by-month aggregate under the cap: warned when it is made, and a feature
    # rolling it up again is told to use a per-transaction aggregate.
    from agent.tools.aggregate import define_aggregate

    assert propose_linkage(session, "spends", LINK, "event_dt")["ok"]
    made = define_aggregate(session, "spends_by_month", "spends", "month", "monthly spend",
                            BY_MONTH, key="customer_id")
    assert made["ok"] and "is depth 2 and is refused" in made["warning"]
    rolled = screen_feature(session, "spend_3m", "d", "L2", (
        'def build(spark, sources, base):\n'
        '    m = sources["spends_by_month"]\n'
        '    s = m.groupby("id")["spend"].sum()\n'
        '    return base[["id"]].assign(spend_3m=base["id"].map(s))\n'))
    assert not rolled["ok"] and "It rolls `spends_by_month`" in rolled["error"]
    assert 'define_aggregate(period="transaction"' in rolled["error"]


SPEC = """# Early cures
## 1. Context
Customers who went past due and cured.
## 2. IDs
- {a}
- {b}, {c}
```
{d}
```
## 3. Same examples each discovery?
No - rotate, 2 per batch
"""


def test_a_shot_spec_parses_its_sections():
    from agent.tools.shots import parse_spec

    spec = parse_spec(SPEC.format(a="x1", b="x2", c="x3", d="x4"), "fallback")
    assert spec["name"] == "Early cures"
    assert spec["context"].startswith("Customers who went past due")
    assert spec["ids"] == ["x1", "x2", "x3", "x4"]
    assert spec["rotate"] and spec["batch_size"] == 2
    same = parse_spec("## IDs\nx1 x2\n## Same examples each discovery?\nYes", "mine")
    assert same["name"] == "mine" and not same["rotate"] and same["batch_size"] is None
    with pytest.raises(ValueError, match="no examples found"):
        parse_spec("## Context\nnothing else", "empty")


def test_shot_categories_append_rotate_and_reach_the_agent(workspace, tmp_path):
    from agent.tools import shots
    from agent.tools.shots import categories

    fit = workspace.screen.iloc[: workspace.n_screen_train]
    ids = fit[workspace.id_col].astype(str).tolist()[:4]
    spec = tmp_path / "early_cures.md"
    spec.write_text(SPEC.format(a=ids[0], b=ids[1], c=ids[2], d="not_an_id"))
    fixed = tmp_path / "fixed.md"
    fixed.write_text(f"# Fixed\n## IDs\n{ids[3]}\n## Same examples each discovery?\nyes\n")
    workspace.cfg.discovery.shot_spec_paths = [str(spec), str(fixed)]
    try:
        cats = categories(workspace)
        assert [c.key for c in cats] == ["clustering", "early_cures", "fixed"]
        cures = cats[1]
        assert cures.missing == ["not_an_id"] and cures.batches == 2
        assert cures.for_round(0)[workspace.id_col].tolist() == ids[:2]
        assert cures.for_round(1)[workspace.id_col].tolist() == ids[2:3]
        assert cats[2].for_round(5)[workspace.id_col].tolist() == [ids[3]]

        first, second = _session(workspace, "a"), _session(workspace, "b")
        listing = shots(first, "")
        assert "early_cures" in listing and "fixed" in listing
        assert shots(second, "early_cures") != shots(first, "early_cures")
        assert "Customers who went past due" in shots(first, "Early cures")
    finally:
        workspace.cfg.discovery.shot_spec_paths = []


def test_the_scope_is_read_once_until_a_file_changes(workspace):
    import os

    import pandas as pd

    first = workspace.scope()
    assert workspace.scope() is first                         # no second read
    _, path = workspace.scope_files()[0]
    original = path.read_bytes()                              # the fixture is shared
    try:
        frame = pd.read_csv(path)
        pd.concat([frame, frame.tail(1).assign(NAME="new_var")]).to_csv(path, index=False)
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10**9))
        assert len(workspace.scope()) == len(first) + 1       # the change is seen
    finally:
        path.write_bytes(original)
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 2 * 10**9))


def test_a_probe_reads_a_sample_of_a_raw_source_and_linkage_reads_it_all(tmp_path):
    import pandas as pd

    from agent.execution import run_code

    csv = tmp_path / "events.csv"
    # a mixed-type column: chunked parsing would read it as ints, then strings
    pd.DataFrame({"key": list(range(500)) + ["x"] * 500, "v": range(1000)}).to_csv(csv, index=False)
    base = tmp_path / "base.parquet"
    pd.DataFrame({"id": ["a", "b"]}).to_parquet(base)
    common = dict(workdir=tmp_path / "w", engine="pandas", id_col="id", base_path=base,
                  raw={"events": str(csv)}, probe_rows=100)
    probe = run_code("print(len(raw['events']))", "probe", tag="p", **common)
    assert probe.ok and probe.stdout.strip() == "100"
    link = run_code("""
def link(base_ids, source):
    print(len(source), source['key'].map(type).nunique())
    return base_ids.assign(as_of=pd.Timestamp('2024-01-01'))
""", "linkage", source="events", tag="l", **common)
    assert link.ok and link.stdout.split() == ["1000", "1"]          # every row, one type


def test_a_probe_joins_a_confirmed_source_it_names(workspace):
    from agent.tools import run_probe

    first = _session(workspace, "link", approver=AutoApprover(), params=RunParams(K=1))
    assert propose_linkage(first, "payments", LINK, "event_dt")["ok"]
    fresh = _session(workspace, "probe", params=RunParams(K=1))      # nothing joined yet
    reply = run_probe(fresh, 'print(len(sources["payments"]) > 0)', "check")
    assert reply["ok"] and "True" in reply["stdout"]


def test_the_scope_tool_lists_cas_variables_and_sampling_one_explains(workspace):
    from agent.tools import sample_rows, scope

    session = _session(workspace, "x", params=RunParams(K=1, levels=["L3"]))
    unused = scope(session, status="unused_raw")
    assert unused["total"] == 6 and all(v["status"] == "unused_raw" for v in unused["variables"])
    roles = {v["variable"]: v.get("role", "") for v in unused["variables"]}
    assert roles["trans_dt"].startswith("partition") and roles["customer_id"].startswith("identifier")
    assert unused["table_keys"]["wwcas_synthetic"] == {"partition": ["trans_dt"],
                                                       "identifiers": ["customer_id"]}
    assert {v["variable"] for v in scope(session, query="decline")["variables"]} == {"auth_decline_cnt_30d"}
    assert scope(session, table="wwcas_synthetic")["total"] == 14
    assert "no rows in this workspace" in sample_rows(session, "wwcas_synthetic")
    overview = session.ws.catalog("")["scopes"]["CAS"]
    assert overview["tables"]["wwcas_synthetic"]["unused_raw"] == 6
    assert overview["tables"]["wwcas_synthetic"]["partition"] == ["trans_dt"]
    assert overview["sql"] == "BigQuery"
    assert scope(session, scope_name="CAS")["total"] == 14 and scope(session, scope_name="X")["total"] == 0
    assert {v["scope"] for v in scope(session)["variables"]} == {"CAS"}
    assert session.ws.catalog("unused_raw")["total_matches"] == 6     # status is searchable


def test_the_sql_must_use_the_provided_cas_columns(workspace):
    session = _session(workspace, "x", params=RunParams(K=2, levels=["L3"]))
    invented = screen_request(session, "why", "SELECT customer_id, as_of_date, auth_decline_cnt_30d "
                                 "FROM wwcas_synthetic WHERE trans_dt > '2024-01-01'", "a")
    assert not invented["ok"] and "as_of_date" in invented["error"]
    no_id = screen_request(session, "why", "SELECT trans_dt, auth_decline_cnt_30d FROM "
                              "wwcas_synthetic WHERE trans_dt > '2024-01-01'", "b")
    assert not no_id["ok"] and "identifier" in no_id["error"]
    no_filter = screen_request(session, "why", "SELECT customer_id, auth_decline_cnt_30d "
                                  "FROM wwcas_synthetic", "c")
    assert not no_filter["ok"] and "partition date" in no_filter["error"]
    good = screen_request(session, "why", """
        SELECT s.customer_id, DATE_TRUNC(s.trans_dt, MONTH) AS mth, SUM(s.cash_adv_amt_90d) amt
        FROM `proj.cas.wwcas_synthetic` s
        WHERE s.trans_dt BETWEEN @start AND @end GROUP BY s.customer_id, mth""", "d")
    assert good["recorded"] and session.attempts == 1      # refusals spent nothing


def test_a_data_request_run_is_an_sql_run(workspace):
    l3 = Session(workspace, "x", params=RunParams(K=1, levels=["L3"]))
    assert l3.params.engine == "sql" and l3.local_engine == "pandas"     # constructions: screen rows
    with pytest.raises(ValueError, match="data-request runs"):
        Session(workspace, "x", params=RunParams(K=1, levels=["L1", "L3"], engine="sql"))


def test_an_agent_that_stops_without_reporting_is_nudged_to_carry_on(workspace, monkeypatch):
    import asyncio

    import agent.agent as runner
    from agent.composer import message
    from agent.tools import report_findings

    session = _session(workspace, "x", params=RunParams(K=2, levels=["L3"]))
    calls = []

    class Stream:
        def __init__(self, items):
            self.items = items

        def to_input_list(self):
            return [{"role": "user", "content": str(self.items)}]

    async def fake_run(s, items):
        calls.append(items)
        if len(calls) == 3:                          # the third turn reports
            report_findings(s, "done")
        return Stream(items)

    monkeypatch.setattr(runner, "_run", fake_run)
    asyncio.run(runner._run_stage(session, "Direction: x"))
    assert len(calls) == 3 and message('nudge') in str(calls[1])
    assert [e["attempt"] for e in session.events if e["event"] == "agent_nudged"] == [1, 2]
    assert session.finished and session.events[-1]["summary"].startswith("done")


WINDOW = """
def build(spark, sources, base):
    s = sources["spends"]
    recent = s[s["event_dt"] >= s["as_of"] - pd.Timedelta(days={days})]
    out = base[["id"]].copy()
    out["{name}"] = out["id"].map(recent.groupby("id")["amount"].sum()).fillna(0.0)
    return out
"""


def test_a_later_direction_remembers_what_was_proposed(no_history):
    from agent.composer import compose as brief

    workspace = no_history
    first = _session(workspace, "spend level", params=RunParams(K=3, min_gini_gain=-1.0))
    assert propose_linkage(first, "spends", LINK, "event_dt")["ok"]
    assert screen_feature(first, "spend_90d", "90-day spend", "L2",
                          WINDOW.format(days=90, name="spend_90d"))["verified"]

    later = _session(workspace, "spend again", params=RunParams(K=3, min_gini_gain=-1.0))
    assert "`spend_90d`" in brief(later) and "Earlier directions" in brief(later)

    # The same code under a new name is refused before it runs, and costs nothing (C0).
    twin = screen_feature(later, "total_spend_last_quarter", "d", "L2",
                          WINDOW.format(days=90, name="total_spend_last_quarter"))
    assert not twin["ok"] and "the same code as `spend_90d`" in twin["error"]
    assert later.attempts == 0
    # Other code with the same values is refused once built, and costs nothing too.
    rewritten = WINDOW.format(days=90, name="quarter_outlay").replace(
        'out["id"].map(recent.groupby("id")["amount"].sum()).fillna(0.0)',
        'out["id"].map(recent["amount"].groupby(recent["id"]).sum()).fillna(0) * 1.0')
    values_twin = screen_feature(later, "quarter_outlay", "d", "L2", rewritten)
    assert not values_twin["ok"] and "identical to `spend_90d`" in values_twin["error"]
    assert later.attempts == 0
    # So is one that means much the same, until it says what differs.
    alike = screen_feature(later, "spend_90d_total", "90-day spend total", "L2",
                           WINDOW.format(days=60, name="spend_90d_total"))
    assert not alike["ok"] and "differs" in alike["error"] and later.attempts == 0

    # Another window measures something else, and is screened as usual.
    other = screen_feature(later, "spend_30d", "30-day spend", "L2",
                           WINDOW.format(days=30, name="spend_30d"), differs="30 days, not 90")
    # C0 lets it through on its word, and says what it resembled.
    assert later.ledger[-1]["checks"]["seen_before"].startswith("like `spend_90d`")
    assert "verified" in other and later.attempts == 1

    # A deleted feature is forgotten.
    assert first.delete_intent("spend_90d")
    again = screen_feature(later, "spend_quarter", "d", "L2",
                           WINDOW.format(days=90, name="spend_quarter"))
    assert "verified" in again


def test_a_later_data_request_for_the_same_data_is_refused(no_history):
    workspace = no_history
    sql = ("SELECT customer_id, trans_dt, auth_decline_cnt_30d FROM wwcas_synthetic "
           "WHERE trans_dt BETWEEN '2024-01-01' AND '2024-12-31'")
    first = _session(workspace, "declines", approver=AutoApprover())
    assert screen_request(first, "declines are missing", sql, "declines")["recorded"]

    later = _session(workspace, "declines again", approver=AutoApprover())
    narrower = sql.replace("'2024-01-01'", "'2024-06-01'")      # another range, same data
    refused = screen_request(later, "declines", narrower, "decline_counts")
    assert not refused.get("ok", True) and "the same data as `declines`" in refused["error"]
    other = sql.replace("auth_decline_cnt_30d", "cash_adv_amt_90d")
    assert screen_request(later, "cash advances", other, "cash_advances")["recorded"]


def test_a_later_run_is_told_which_cas_columns_are_already_requested(no_history):
    from agent.composer.sections import memory as memory_brief
    from agent.tools import scope

    sql = ("SELECT customer_id, trans_dt, auth_decline_cnt_30d FROM wwcas_synthetic "
           "WHERE trans_dt BETWEEN '2024-01-01' AND '2024-12-31'")
    first = _session(no_history, "declines", approver=AutoApprover())
    assert screen_request(first, "declines are missing", sql, "declines")["recorded"]

    # Up front, before any proposal: the brief names the column, scope() marks it.
    later = _session(no_history, "declines again", approver=AutoApprover())
    assert "`wwcas_synthetic.auth_decline_cnt_30d`" in memory_brief(later)
    marked = {v["variable"]: v.get("requested") for v in scope(later, table="wwcas_synthetic")["variables"]}
    assert marked["auth_decline_cnt_30d"] and "declines" in marked["auth_decline_cnt_30d"][0]
    assert not marked["cash_adv_amt_90d"]
    assert not marked["trans_dt"]                 # the partition date every request selects
    assert "used up" not in memory_brief(later)     # other raw columns are still open


def _ideas(lenses, engines=None):
    from agent.engines import ENGINES

    engines = engines or [ENGINES[i % len(ENGINES)] for i in range(len(lenses))]
    return [{"name": f"idea_{'abcdefghijklmnop'[i]}_{lens}", "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": engine, "lens": lens,
             "measures": ["first way to measure it", "second way to measure it"],
             "description": f"an idea through {lens}",
             "data": "auth_decline_cnt_30d from the CAS"}
            for i, (lens, engine) in enumerate(zip(lenses, engines))]


def test_proposals_wait_for_ideas_with_a_spread(no_history):
    from agent import tools
    from agent.agent import build_agent
    from agent.composer import compose as brief
    from agent.engines import ENGINES
    from agent.tools.ideas import LENSES, focus_engines, record_ideas

    session = _session(no_history, "x", params=RunParams(K=2, levels=["L3"]))
    session.ideas_required = True                      # as the runner sets it
    text = brief(session, "ideas")                     # the ideas stage's brief
    assert "Ideas first" in text and "| `mechanism` | In-domain simulation |" in text
    assert "## Skill: ideas" in text
    assert "## Ideas first" not in brief(session)      # not the proposals" brief
    sql = ("SELECT customer_id, trans_dt, auth_decline_cnt_30d FROM wwcas_synthetic "
           "WHERE trans_dt > '2024-01-01'")
    early = screen_request(session, "why", sql, "declines")
    assert not early["ok"] and "the ideas come first" in early["error"] and session.attempts == 0

    focus = focus_engines(session)                     # this round's, drawn and recorded
    assert len(focus) == 2 and focus_engines(session) == focus
    assert [e["focus"] for e in session.events if e["event"] == "engines_drawn"] == [focus]
    others = [k for k in ENGINES if k not in focus]
    lenses = list(LENSES)[:4]
    narrow = record_ideas(session, _ideas(lenses[:1] * 4, focus * 2))         # one lens only
    assert not narrow["ok"] and "lenses" in narrow["error"]
    one_engine = record_ideas(session, _ideas(lenses, [focus[0]] * 4))        # one engine only
    assert not one_engine["ok"] and "[MISSING] at least 3 different engines" in one_engine["error"]
    unfocused = record_ideas(session, _ideas(lenses, others + others[:1]))    # misses the focus
    assert not unfocused["ok"] and "focus engines" in unfocused["error"]
    assert not record_ideas(session, [{"name": "x", "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": "mechanism", "lens": "vibes",
                                       "description": "x"}])["ok"]
    vague = record_ideas(session, [{"name": "x", "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": "brainstorm", "lens": "trend",
                                    "description": "x"}])
    assert not vague["ok"] and "engine 'brainstorm'" in vague["error"]
    unnamed = record_ideas(session, [{"name": "Not A Name", "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": "mechanism", "lens": "trend",
                                      "description": "x"}])
    assert not unnamed["ok"] and "snake_case name" in unnamed["error"]
    spread = record_ideas(session, _ideas(lenses, focus + others[:2]))
    assert spread["ok"] and len(spread["lenses"]) == 4 and len(spread["engines"]) == 4
    saved = json.loads((session.run_dir / "ideas.json").read_text())    # the board reads them
    assert [i["engine"] for i in saved] == focus + others[:2] and saved[0]["round"] == 1
    # With ideas recorded, a proposal says which idea it tests.
    unlinked = screen_request(session, "why", sql, "declines")
    assert not unlinked["ok"] and "say which idea this tests" in unlinked["error"]
    assert not screen_request(session, "why", sql, "declines", idea="no_such")["ok"]
    assert screen_request(session, "why", sql, "declines", idea=saved[0]["name"])["recorded"]
    assert session.data_requests[0]["idea"] == saved[0]["name"]
    assert any(e["event"] == "ideas_recorded" for e in session.events)
    # The ideas are the first stage's structured answer, not a tool.
    assert "brainstorm" not in [t.name for t in tools.for_agent(session)]
    stage = build_agent(session, "ideas")
    assert stage.output_type.output_type is tools.Ideas          # read leniently: FirstAnswer
    assert {t.name for t in stage.tools} == {"engine", "wiki_retrieve", "wiki_search", "wiki_read", "catalog", "scope", "sample_rows", "shots",
                                             "run_probe"}


def test_each_engine_has_its_guide_and_the_focus_follows_their_yield():
    from agent.engines import ENGINES, draw_focus, engine_guide

    assert ENGINES == ("mechanism", "contrastive", "analogy", "morphological", "others")
    assert "Minsky" in engine_guide("mechanism")["guide"]                 # the theory library
    assert "population" in engine_guide("morphological")["guide"]         # the seven axes
    assert not engine_guide("vibes")["ok"]
    board = ([{"engine": "analogy", "status": "active"}] * 12
             + [{"engine": "mechanism", "status": "low"}] * 12)
    draws = [draw_focus(board, seed=str(i))["focus"] for i in range(200)]
    assert sum("analogy" in f for f in draws) > 180            # a strong engine is asked more
    weak = sum("mechanism" in f for f in draws)
    untried = [sum(e in f for f in draws) for e in ("contrastive", "morphological", "others")]
    assert weak < min(untried) and min(untried) > 30           # untried engines still get turns
    assert draw_focus(board, "x") == draw_focus(board, "x")    # seeded, so on record


def test_ideas_that_say_the_same_thing_are_sent_back_and_a_retired_one_refused(no_history, monkeypatch):
    from agent import board
    from agent.tools.ideas import LENSES, focus_engines, record_ideas

    def round_of(session, descriptions):
        focus = focus_engines(session)
        engines = [*focus, *[e for e in ("analogy", "others", "contrastive", "morphological")
                             if e not in focus]][:4]
        return [{"name": name, "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": engine, "lens": lens, "level": "L1", "description": text,
                 "measures": ["first way to measure it", "second way to measure it"],
                 "data": "x"} for (name, text), engine, lens
                in zip(descriptions, engines, list(LENSES)[:4])]

    first = _session(no_history, "x", params=RunParams(K=2, levels=["L1"]))
    alike = round_of(first, [("pay_drift", "payment day drifting toward the due date"),
                             ("pay_late_drift", "payment day drifting toward the due date each cycle"),
                             ("spend_vol", "volatility of monthly spend"),
                             ("inquiry_burst", "bureau inquiries in a short window")])
    sent_back = record_ideas(first, alike)
    assert not sent_back["ok"] and "say much the same thing" in sent_back["error"]
    alike[1] = {**alike[1], "name": "fee_rise", "description": "fees and charges rising"}
    assert record_ideas(first, alike)["ok"]
    # spend_vol's two features carry no signal: low, with the reason on the board.
    first.ledger += [{"name": "spend_vol", "reason": "explained by the model: ... `spend_3m`"},
                     {"name": "spend_vol_v2", "reason": "no new signal: |ρ| ..."}]
    first.save_ledger()

    def later_round(tag=""):                  # a run that records takes its names
        session = _session(no_history, "y", params=RunParams(K=2, levels=["L1"]))
        return session, round_of(session, [
            (f"monthly_spend_volatility{tag}", "volatility of monthly spend"),
            (f"pay_channel_switch{tag}", "switch of payment channel"),
            (f"limit_raise_surge{tag}", "spend surge after a limit increase"),
            (f"min_pay_cluster{tag}", "payments at exactly the minimum due")])

    # Close in words to an earlier idea and silent on it: asked which it is, with the
    # candidate. Here spend_vol is in the new run's draw already: worked by its name.
    later, again = later_round()
    asked = record_ideas(later, again)
    assert not asked["ok"] and "`monthly_spend_volatility` reads like `spend_vol`" in asked["error"]
    again[0]["same_as"] = "spend_vol"
    in_draw = record_ideas(later, again)
    assert not in_draw["ok"] and 'work it with idea="spend_vol"' in in_draw["error"]
    # A different claim says so, and is new.
    again[0] = {**again[0], "same_as": "", "differs": "volatility net of seasonal peaks"}
    assert "linked" not in record_ideas(later, again)
    # An unknown name is sent back.
    later, again = later_round("_b")
    again[1]["same_as"] = "nope"
    assert "same_as names no earlier idea ('nope')" in record_ideas(later, again)["error"]

    # Not in the draw: linked to it, and starting from its record - so it is drawn late.
    monkeypatch.setattr(board, "PRELOAD", 0)
    later, again = later_round("_c")
    again[0]["same_as"] = "spend_vol"
    # The others are worded as the run above's: as close as that, they must say.
    assert "say for each of these ideas" in record_ideas(later, again)["error"]
    for idea in again[1:]:
        idea["differs"] = "a new population"
    linked = record_ideas(later, again)
    assert linked["ok"] and linked["linked"][0]["same_as"] == f"{first.run_id}:spend_vol", linked
    assert linked["linked"][0]["p_useful"] == 0.333 and "no new signal" in linked["linked"][0]["why_not"]
    from agent.board import session_ideas

    standing = {i["name"]: i for i in session_ideas(later)}
    assert standing["monthly_spend_volatility_c"]["status"] == "low"
    assert standing["pay_channel_switch_c"]["status"] == "explore"


def test_an_idea_keeps_one_record_across_runs_and_earlier_ideas_join_the_draw(no_history, monkeypatch):
    from agent import board
    from agent.board import board_rows, idea_for, idea_records, session_ideas
    from agent.tools.ideas import LENSES, focus_engines, record_ideas

    def round_of(session, descriptions):
        focus = focus_engines(session)
        engines = [*focus, *[e for e in ("analogy", "others", "contrastive", "morphological")
                             if e not in focus]][:4]
        return [{"name": name, "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": engine, "lens": lens, "level": "L1", "description": text,
                 "measures": ["first way to measure it", "second way to measure it"],
                 "data": "x"} for (name, text), engine, lens
                in zip(descriptions, engines, list(LENSES)[:4])]

    def run(direction):
        session = _session(no_history, direction, params=RunParams(K=2, levels=["L1"]))
        session.start()
        return session

    first = run("cash stress")
    assert record_ideas(first, round_of(first, [
        ("pay_drift", "payment day drifting toward the due date"),
        ("spend_vol", "volatility of monthly spend"),
        ("fee_rise", "fees and charges rising"),
        ("inquiry_burst", "bureau inquiries in a short window")]))["ok"]
    first.ledger += [{"name": "spend_vol_6m", "idea": "spend_vol", "reason": "no new signal: |ρ| ..."}]
    first.save_ledger()

    # Another direction gives an idea like spend_vol: linked, and its feature that
    # works counts for spend_vol too - in the first run's row of the board as well.
    monkeypatch.setattr(board, "PRELOAD", 0)
    other = run("spending habits")
    restated = round_of(other, [
        ("monthly_spend_volatility", "volatility of monthly spend"),
        ("pay_channel_switch", "switch of payment channel"),
        ("limit_raise_surge", "spend surge after a limit increase"),
        ("min_pay_cluster", "payments at exactly the minimum due")])
    restated[0]["same_as"] = "spend_vol"
    # The others read a little like earlier ones: asked once - silent again, they are new.
    assert "say for each of these ideas" in record_ideas(other, restated)["error"]
    assert record_ideas(other, restated)["ok"]
    monkeypatch.setattr(board, "PRELOAD", 20)
    other.ledger += [{"name": "spend_cv_12m", "idea": "monthly_spend_volatility", "verified": True}]
    other.save_ledger()
    records = {r["key"]: r for r in idea_records(no_history)}
    for key in (f"{first.run_id}:spend_vol", f"{other.run_id}:monthly_spend_volatility"):
        assert records[key]["signal"] == 1 and records[key]["none"] == 1
        assert records[key]["p_useful"] == 0.571 and records[key]["status"] == "active"
    row = next(r for r in board_rows(no_history) if r["name"] == "spend_vol_6m")
    assert row["p_useful"] == 0.571
    # A run's own ideas don't pool with others: an unlinked idea keeps its own record.
    assert records[f"{first.run_id}:pay_drift"]["status"] == "explore"

    # A new run starts with the best earlier ideas in its draw, before any are given -
    # each family once, and those of runs with the same direction first.
    again = run("Cash  stress")
    drawn = {i["name"]: i for i in session_ideas(again)}
    assert {"pay_drift", "fee_rise", "inquiry_burst", "pay_channel_switch"} <= set(drawn)
    assert not {"spend_vol", "monthly_spend_volatility"} <= set(drawn)
    assert drawn["pay_drift"]["carried_from"] == first.run_id
    monkeypatch.setattr(board, "PRELOAD", 2)
    again = run("Cash  stress")
    carried = [i for i in session_ideas(again) if i.get("carried_from")]
    assert len(carried) == 2 and all(i["carried_from"] == first.run_id for i in carried)
    drawn = {i["name"]: i for i in carried}
    if "spend_vol" in drawn:                              # the family's best, when it is first's
        assert drawn["spend_vol"]["p_useful"] == 0.571
    drawn = {i["name"]: i for i in session_ideas(again)}
    if "pay_drift" not in drawn:
        again.carried.append(f"{first.run_id}:pay_drift")
    # A feature that names a carried idea brings it into the run, linked to its family.
    assert idea_for(again, "pay_drift", "pay_day_gap_3m") == ("pay_drift", None)
    assert again.ideas[-1]["same_as"] == f"{first.run_id}:pay_drift" and again.ideas[-1]["carried"]
    again.ledger += [{"name": "pay_day_gap_3m", "idea": "pay_drift", "reason": "no new signal: ..."}]
    drawn = {i["name"]: i for i in session_ideas(again)}
    assert "carried_from" not in drawn["pay_drift"] and drawn["pay_drift"]["status"] == "low"

    # Beyond the ones it starts with, the agent names an earlier idea in carry to draw
    # it; an unknown name is sent back.
    monkeypatch.setattr(board, "PRELOAD", 1)
    new = run("bureau signals")
    ideas = round_of(new, [("score_slide", "bureau score sliding"),
                           ("new_trades", "many new trade lines opened"),
                           ("util_jump", "utilisation jumping across lenders"),
                           ("closed_accounts", "accounts closed by lenders")])
    assert "no earlier idea named 'nope'" in record_ideas(new, ideas, carry=["nope"])["error"]
    assert record_ideas(new, ideas, carry=["inquiry_burst"])["ok"]
    drawn = {i["name"]: i for i in session_ideas(new)}
    assert drawn["inquiry_burst"]["carried_from"] == first.run_id and "pay_drift" not in drawn


def test_ideas_come_in_rounds_and_a_round_ends_when_its_ideas_are_used(no_history):
    from agent.engines import ENGINES
    from agent.tools.ideas import LENSES, focus_engines, ideas_in_round, record_ideas

    big = _session(no_history, "x", params=RunParams(K=100, levels=["L1"], ideas_per_round=10))
    assert ideas_in_round(big) == 10                      # a large K: ten at a time
    too_many = record_ideas(big, _ideas((list(LENSES) * 2)[:11]))
    assert "[MISSING] 10 to 10 ideas (you gave 11)" in too_many["error"]
    session = _session(no_history, "x", params=RunParams(K=2, levels=["L1"], ideas_per_round=10))
    assert ideas_in_round(session) == 4                   # a few more than still wanted
    lenses = list(LENSES)[:4]
    engines = list(dict.fromkeys([*focus_engines(session), *ENGINES]))[:4]
    # Every requirement comes back, met or not - fixing one must not break another.
    short = record_ideas(session, _ideas(lenses[:1] * 2, engines[:2]))
    assert "[MISSING] 4 to 10 ideas (you gave 2)" in short["error"]
    assert "[MISSING] at least 4 different lenses" in short["error"]
    assert record_ideas(session, _ideas(lenses, engines))["round"] == 1
    for _ in range(3):
        session.take_attempt()
    assert session.round_over() is None                   # one attempt of the round left
    session.take_attempt()
    assert "round 1's ideas are used" in session.round_over() and session.round_spent
    again = record_ideas(session, _ideas(lenses, engines))       # the same names as round 1
    assert not again["ok"] and "earlier round" in again["error"]


def test_the_report_check_stays_on_when_the_ideas_never_pass(workspace):
    from agent.tools import report_findings

    session = _session(workspace, "x", params=RunParams(K=2, levels=["L1"]))
    session.gated, session.ideas_required = True, False   # ideas failed: proposals ungated
    assert not report_findings(session, "early")["ok"]


def test_an_l3_idea_must_name_cas_data(no_history):
    from agent.tools.ideas import record_ideas

    session = _session(no_history, "x", params=RunParams(K=2, levels=["L3"]))
    from_sources = record_ideas(session, [{"name": "spend_trend", "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": "mechanism", "measures": ["first way to measure it", "second way to measure it"], 
                                         "lens": "trend", "level": "L3",
                                         "description": "spend trend over 3 months",
                                         "data": "spends source"}])
    assert not from_sources["ok"] and "L1/L2 idea" in from_sources["error"]


def test_an_l3_idea_on_variables_requested_already_is_sent_back(no_history):
    from agent.tools.ideas import record_ideas

    session = _session(no_history, "x", params=RunParams(K=2, levels=["L3"]))
    session.data_requests = [{"intent": "R1", "source_name": "cas_declines", "status": "kept",
                              "tables": ["wwcas_synthetic"],
                              "columns": ["customer_id", "trans_dt", "auth_decline_cnt_30d"]}]
    again = record_ideas(session, [{"name": "decline_streaks", "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": "mechanism", "lens": "trend",
                                    "level": "L3", "measures": ["streak of months with declines",
                                                                "longest run of declines"],
                                    "description": "runs of months with declines",
                                    "data": "auth_decline_cnt_30d"}])
    assert not again["ok"] and "requested already" in again["error"] and "cas_declines" in again["error"]


def test_a_mixed_run_splits_its_target_by_level(workspace):
    from collections import Counter

    from agent.session import level_quota

    workspace.cfg.discovery.additional_data.linkage_dir = str(workspace.linkage_dir)      # payments/spends linked
    params = RunParams(K=2000, levels=["L1", "L2", "L3"]).resolve(workspace)
    split = level_quota(workspace, params, "seed")
    assert list(split) == ["L2", "L1", "L3"] and sum(split.values()) == 2000
    assert split["L2"] > split["L1"] > split["L3"]                     # p1 > p2 > p3
    assert level_quota(workspace, params, "seed") == split           # fixed by the run id

    no_sources = RunParams(K=2000, levels=["L1", "L2", "L3"], sources=[]).resolve(workspace)
    assert list(level_quota(workspace, no_sources, "seed")) == ["L1", "L3"]  # no L2 without data

    session = Session(workspace, "x", params=RunParams(K=3, levels=["L1", "L3"]))
    session.quota = {"L1": 1, "L3": 2}
    ratio = """
def build(spark, sources, base):
    out = base[["id"]].copy()
    out["inc_lim"] = base["income_est"] / base["credit_limit"]
    return out
"""
    assert screen_feature(session, "inc_lim", "d", "L1", ratio)["intent"] == "I1"
    # An L1 attempt that is not verified does not use up L1: its target is a result.
    session.ledger[0]["verified"] = False
    other = ratio.replace("inc_lim", "lim_x_inc").replace('base["income_est"] / base["credit_limit"]',
                                                          'base["credit_limit"] * base["income_est"]')
    assert screen_feature(session, "lim_x_inc", "d", "L1", other, differs="a product")["intent"] == "I2"
    # Once L1 has its result, L1 takes no more - the rest of the target is L3.
    session.ledger[0]["verified"] = True
    third = screen_feature(session, "util_sq", "d", "L1", ratio.replace("inc_lim", "util_sq"))
    assert not third["ok"] and "L1 target is met" in third["error"]
    assert session.attempts == 2 and "L3 2" in session.budget()


def test_once_the_cas_scope_is_used_up_l3_looks_beyond_it(no_history):
    from agent.composer import compose as brief
    from agent.session import level_quota

    params = RunParams(K=200, levels=["L1", "L3"]).resolve(no_history)
    first = _session(no_history, "everything", approver=AutoApprover())
    for column in ("auth_decline_cnt_30d", "cash_adv_amt_90d", "merchant_country"):
        sql = (f"SELECT customer_id, trans_dt, {column} FROM wwcas_synthetic "
               "WHERE trans_dt BETWEEN '2024-01-01' AND '2024-12-31'")
        assert screen_request(first, "why", sql, column)["recorded"]

    # Every unused_raw column is asked for - L3 keeps its share: the room is beyond scope.
    assert "L3" in level_quota(no_history, params, "seed")
    later = Session(no_history, "more", params=RunParams(K=3, levels=["L3"]))
    text = brief(later)
    assert "the room is beyond scope" in text and "propose_new_data" in text


def test_a_request_beyond_the_cas_scope_is_an_idea_with_no_sql_and_is_challenged(no_history):
    from agent.tools import challenge_request, propose_new_data
    from agent.tools.ideas import record_ideas
    from agent.tools.report import validated_sql

    session = _session(no_history, "x", params=RunParams(K=3, levels=["L3"]))
    vague = propose_new_data(session, "why", "rla_treatments", "RLA data")
    assert not vague["ok"] and session.attempts == 0          # say what, and from where
    reply = propose_new_data(session, "Line actions tell us what the bank already saw.",
                             "rla_treatments", "RLA strategy log: the treatment applied to "
                             "each account per month, 24 months back", "rla_cut_last_6m")
    assert reply["recorded"] and reply["intent"] == "R1" and session.attempts == 1
    record = session.data_requests[0]
    assert record["scope"] == "beyond_scope" and record["sql"] == "" and record["tables"] == []
    assert not (session.run_dir / "data_requests" / "R1_rla_treatments.sql").exists()

    # The id with its title, and columns as one string: read as R1 and a list.
    verdict = challenge_request(session, "R1: rla_treatments (L3 beyond scope)", "new",
                                "no source carries treatments", "")
    assert verdict["status"] == "kept" and session.data_requests[0]["challenge"]["columns"] == []
    summary = validated_sql(session)
    assert "Beyond scope" in summary and "RLA strategy log" in summary
    assert "Beyond scope - the data it needs" in \
        (session.run_dir / "data_requests.md").read_text()

    # An L3 idea names scope variables, or is marked beyond scope and says what it needs.
    base = {"title": "A plain title", "summary": "Who does what.", "engine": "mechanism", "lens": "trend", "level": "L3", "description": "d",
            "measures": ["first way to measure it", "second way to measure it"]}
    named = record_ideas(session, [{**base, "name": "a", "data": "rla"}])
    assert not named["ok"] and "Within a scope (CAS)" in named["error"]
    for field in ("beyond_scope", "beyond_cas"):                   # the old name still reads
        beyond = record_ideas(session, [{**base, "name": "a", field: True, "data": "x"}])
        assert not beyond["ok"] and "where it would come from" in beyond["error"]


def test_an_l3_report_with_requests_left_is_sent_back_while_the_scope_has_room(no_history):
    from agent.tools import report_findings

    session = Session(no_history, "x", params=RunParams(K=2, levels=["L3"]))
    session.gated = True
    early = report_findings(session, "nothing to ask")
    assert not early["ok"] and "2 more result(s) wanted" in early["error"]


def test_a_feature_reading_a_source_that_does_not_exist_costs_nothing(workspace):
    session = _session(workspace, "x", params=RunParams(K=2, levels=["L1"]))
    code = """
def build(spark, sources, base):
    s = sources["cash_advance_temporal"]
    return base[["id"]].assign(x=1.0)
"""
    reply = screen_feature(session, "x", "d", "L1", code)
    assert not reply["ok"] and "A data request is not data" in reply["error"]
    assert session.attempts == 0


def test_a_report_with_feature_intents_left_is_sent_back(workspace):
    from agent.tools import report_findings

    session = _session(workspace, "x", params=RunParams(K=3, levels=["L1"]))
    session.gated = True                         # as the runner sets it
    first = report_findings(session, "done early")
    assert not first["ok"] and "3 more result(s) wanted" in first["error"]
    assert not session.finished
    assert not report_findings(session, "still early")["ok"]
    assert report_findings(session, "exhausted, because ...")["ok"]       # it may insist
    assert session.finished


def test_insisting_on_an_early_report_after_a_round_that_found_something_asks_for_a_new_round(no_history):
    from agent.tools import report_findings

    session = Session(no_history, "x", params=RunParams(K=10, levels=["L3"]))
    session.gated, session.ideas_required = True, True      # as the runner sets them
    session.data_requests = [{"intent": f"R{i}", "status": "kept", "source_name": "t"}
                             for i in range(8)]              # this round kept 8
    for _ in range(2):
        assert not report_findings(session, "exhausted")["ok"]
    insisted = report_findings(session, "exhausted, because ...")
    assert not insisted["ok"] and "new round of ideas" in insisted["error"]
    assert session.round_spent and not session.finished
    # A round that finds nothing may end the run.
    session.round_results, session.report_refusals, session.round_spent = 8, 0, False
    for _ in range(2):
        assert not report_findings(session, "exhausted")["ok"]
    assert report_findings(session, "exhausted, because ...")["ok"] and session.finished


def test_a_dropped_request_is_not_a_result_and_another_is_proposed(no_history):
    from agent.tools import challenge_request

    session = _session(no_history, "x", params=RunParams(K=1, levels=["L3"]))
    sql = ("SELECT customer_id, trans_dt, utilization FROM wwcas_synthetic "
           "WHERE trans_dt > '2024-01-01'")
    assert screen_request(session, "why", sql, "util")["recorded"]
    assert session.attempts == 1
    construction = """
def build(spark, sources, base):
    out = base[["id"]].copy()
    out["proxy"] = base["utilization"]
    return out
"""
    dropped = challenge_request(session, "R1", "constructible", "a base column", ["utilization"],
                                construction)
    assert dropped["status"] == "dropped" and "not a result" in dropped["next"]
    assert session.results() == 0 and session.wanted() == 1         # still one to find
    again = screen_request(session, "why", sql.replace("utilization", "auth_decline_cnt_30d"),
                              "declines")
    assert again["recorded"] and again["intent"] == "R2" and session.attempts == 2


def test_a_feature_brief_lists_the_columns_it_can_read(workspace):
    from agent.composer import compose

    session = Session(workspace, "x", params=RunParams(K=2, levels=["L1", "L2"]))
    text = compose(session)
    section = text[text.index("## The columns you can use"):text.index("## This run")]
    for column in workspace.base_features:
        assert f"`{column}` - " in section
    assert f"`{workspace.base_features[0]}` - {workspace.descriptions[workspace.base_features[0]]}" in section
    source = session.params.sources[0]
    for column, description in workspace.sources()[source].columns.items():
        assert f"`{column}` - {description}" in section


def test_the_composer_puts_the_prompt_together_and_can_print_it(workspace, capsys):
    from agent.composer import TEMPLATES_DIR, compose, message, template_for
    from agent.composer.__main__ import main
    from agent.session import SKILLS_DIR

    names = sorted(p.name for p in TEMPLATES_DIR.glob("*.md"))
    assert names == ["data_scout.md", "feature_engineer.md", "linkage_writer.md", "messages.md"]
    assert SKILLS_DIR.name == "skills" and SKILLS_DIR.parent.name == "agent"     # beside tools/
    assert sorted(p.stem for p in SKILLS_DIR.glob("*.md")) == ["data_sourcing", "evaluate", "feature",
                                                                "ideas"]
    l3 = Session(workspace, "x", params=RunParams(K=2, levels=["L3"]))
    assert template_for(l3) == "data_scout" and "data scout" in compose(l3)
    assert message("propose", round=1, budget="0/2 results", targets_left="2 results",
                   round_ideas="(ideas)", gates="Gini gain above +0.0000").startswith("Round 1 - proposals")

    from pathlib import Path

    runs = Path(workspace.cfg.agent.run_dir)
    before = sorted(p.name for p in runs.rglob("*"))
    main(["-c", str(workspace.extra_dir.parent.parent / "cfg.yaml"), "--levels", "L3", "-k", "3"])
    out = capsys.readouterr().out
    assert "# brief (templates/data_scout.md)" in out and "Stage 1 of 2" in out
    assert sorted(p.name for p in runs.rglob("*")) == before   # a dry run leaves no trace


def test_a_script_the_guard_refuses_spends_nothing(workspace):
    session = _session(workspace, "x", params=RunParams(K=1))
    reply = screen_feature(session, "peek", "d", "L1",
                           "def build(spark, sources, base):\n    return pd.read_csv('data/test.csv')")
    assert not reply["ok"] and "Nothing was spent" in reply["error"] and session.attempts == 0
    assert not any(e["event"] == "code_status" for e in session.events)       # never ran


def test_a_feature_loads_only_the_source_columns_it_names(tmp_path):
    import pandas as pd

    from agent._child import named_columns
    from agent.execution import run_code

    cols = ["id", "as_of", "amount", "merchant", "channel"]
    assert named_columns('s["amount"]', cols, {"id", "as_of"}) == ["id", "as_of", "amount"]
    assert named_columns("s.select_dtypes('number')", cols, {"id", "as_of"}) is None

    linked = tmp_path / "linked.parquet"
    pd.DataFrame({"id": ["a", "b"], "as_of": pd.to_datetime(["2024-01-01"] * 2),
                  "amount": [1.0, 2.0], "merchant": ["m", "n"]}).to_parquet(linked)
    base = tmp_path / "base.parquet"
    pd.DataFrame({"id": ["a", "b"]}).to_parquet(base)
    result = run_code('''
def build(spark, sources, base):
    s = sources["spends"]
    print(sorted(s.columns))
    return s.groupby("id")["amount"].sum().rename("f").reset_index()
''', "feature", workdir=tmp_path / "w", engine="pandas", id_col="id", base_path=base,
                      sources={"spends": str(linked)}, tag="f")
    assert result.ok, result.error
    assert result.stdout.strip() == "['amount', 'as_of', 'id']"
    assert result.peak_mb is not None


def test_the_brief_gives_the_full_size_and_a_screen_warns_what_will_not_scale(workspace,
                                                                              monkeypatch):
    from agent.composer import compose
    from agent.tools import screen as screen_tool

    size = workspace.data_size()
    assert size["full_rows"] > len(workspace.screen)
    assert size["sources"]["spends"]["rows"] > 0
    session = _session(workspace, "x", params=RunParams(K=2))
    assert "## Data size - write for the full data" in compose(session)

    class Run:
        ok, elapsed_s, setup_s, peak_mb = True, 1.0, 0.0, 10.0

    assert screen_tool.scale_note(session, Run()) is None
    monkeypatch.setattr(workspace.cfg.agent.timeouts, "eval_s", 1.0)
    assert "min (the limit is" in screen_tool.scale_note(session, Run())


def test_the_skills_pandas_linkage_example_links_point_in_time(workspace):
    import re as _re

    skill = open("src/agent/skills/data_sourcing.md").read()
    example = _re.findall(r"```python\n(def link.*?)```", skill, _re.S)[-1]
    code = (example.replace("<id>", "id").replace("<key>", "customer_id")
            .replace("<event_date>", "event_dt").replace("<column>", "amount"))
    session = _session(workspace, "link", approver=AutoApprover(), params=RunParams(K=1))
    reply = propose_linkage(session, "spends", code, "event_dt")
    assert reply["ok"], reply
    assert reply["checks"]["point_in_time_violations"] == 0


def test_a_spark_script_without_pyspark_is_refused_with_a_reason(tmp_path, monkeypatch):
    from agent import execution

    monkeypatch.setattr(execution, "_SPARK", False)
    result = execution.run_code("def link(base_ids, source): return source", "linkage",
                                workdir=tmp_path, engine="spark", id_col="id",
                                base_path=tmp_path / "base.parquet")
    assert not result.ok and "pyspark is not installed" in result.error


def test_a_merge_is_sized_before_it_runs():
    import pandas as pd

    from agent._child import size_merge

    events = pd.DataFrame({"id": ["a"] * 3 + ["b"] * 2, "v": range(5)})
    per_id = pd.DataFrame({"id": ["a", "b"], "w": [1, 2]})
    assert size_merge(events, events, on="id") == {
        "rows": 3 * 3 + 2 * 2, "many_to_many": True, "left_per_key": 3.0, "right_per_key": 3.0}
    one = size_merge(events, per_id, on="id", how="left")
    assert one["many_to_many"] is False and one["rows"] == 5 + 5


def test_a_feature_may_not_join_events_to_events_but_a_linkage_joins_ids_to_events(tmp_path):
    import pandas as pd

    from agent.execution import run_code

    linked = tmp_path / "linked.parquet"
    pd.DataFrame({"id": ["a"] * 4 + ["b"] * 4, "as_of": pd.to_datetime(["2024-01-01"] * 8),
                  "amount": range(8)}).to_parquet(linked)
    base = tmp_path / "base.parquet"
    pd.DataFrame({"id": ["a", "b"]}).to_parquet(base)
    common = dict(workdir=tmp_path / "w", engine="pandas", id_col="id", base_path=base)
    self_join = run_code('''
def build(spark, sources, base):
    s = sources["spends"][["id", "amount"]]
    pairs = s.merge(s, on="id")
    return pairs.groupby("id")["amount_x"].sum().rename("f").reset_index()
''', "feature", sources={"spends": str(linked)}, tag="f", **common)
    assert not self_join.ok and "many-to-many merge" in self_join.error

    raw = tmp_path / "events.csv"
    pd.DataFrame({"key": ["a", "a", "b"], "v": [1, 2, 3]}).to_csv(raw, index=False)
    link = run_code('''
def link(base_ids, source):
    ids = pd.concat([base_ids, base_ids]).assign(key=lambda d: d["id"],
        as_of=pd.Timestamp("2024-01-01"))
    return ids.merge(source, on="key")
''', "linkage", raw={"events": str(raw)}, source="events", tag="l", **common)
    assert link.ok, link.error


def test_an_exploration_draws_a_new_theme_each_round(no_history):
    from agent import themes
    from agent.tools.ideas import record_ideas

    themes.save(no_history, ["payment counts", "spend volatility", "income relative to the line"])
    directed = _session(no_history, "x", params=RunParams(K=2, levels=["L1"]))
    assert not themes.draw_theme(directed)["ok"]                 # a direction is followed

    session = _session(no_history, themes.OPEN, explore=True, params=RunParams(K=2, levels=["L1"]))
    ideas = [{"name": f"i{n}", "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": "analogy", "lens": lens, "level": "L1", "description": "d", "measures": ["first way to measure it", "second way to measure it"], 
              "data": "x"}
             for n, lens in enumerate(["trend", "ratio", "volatility", "recency"])]
    refused = record_ideas(session, ideas)
    assert not refused["ok"] and "draw_theme" in refused["error"]  # the theme comes first
    first = themes.draw_theme(session)
    assert first["ok"] and first["round"] == 1 and first["explored_before"] == 0
    assert themes.draw_theme(session)["theme"] == first["theme"]  # one per round
    record_ideas(session, ideas)
    session.round = 1
    second = themes.draw_theme(session)
    assert second["round"] == 2 and second["theme"] != first["theme"]
    drawn = [e["theme"] for e in session.events if e["event"] == "theme_drawn"]
    assert drawn == [first["theme"], second["theme"]]
    assert themes.explored(no_history)[first["theme"].lower()] == 1


def test_the_cheap_checks_see_code_meaning_and_what_the_model_misses():
    import numpy as np
    import pandas as pd

    from agent.checks import Sketch, code_fingerprint, model_checks, similarity
    from validation.config import ChecksConfig

    # C0 - code: the same computation under other names is the same fingerprint.
    a = 'def build(spark, sources, base):\n    x = base["a"] / base["b"]  # ratio\n    return base.assign(r1=x)[["id", "r1"]]'
    b = 'def build(spark, sources, base):\n    """Doc."""\n    ratio = base["a"] / base["b"]\n    return base.assign(r2=ratio)[["id", "r2"]]'
    assert code_fingerprint(a, "r1") == code_fingerprint(b, "r2")
    assert code_fingerprint(a, "r1") != code_fingerprint(a.replace('"b"', '"c"'), "r1")
    assert code_fingerprint("def build(:", "x") is None
    # C0 - meaning: another window reads alike; another measure does not.
    near, far = similarity("spend_vol_90d volatility of monthly spend over 90 days",
                           ["spend_vol_30d volatility of monthly spend over 30 days",
                            "days past due count in the last year"])
    assert near > 0.6 > far

    rng = np.random.default_rng(0)
    n = 2000
    base = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    hidden = rng.normal(size=n)
    y = (base["x1"] + hidden + rng.normal(size=n) > 0).astype(float).to_numpy()
    eval_rows = np.arange(1000, n)
    sketch = Sketch(base, eval_rows, y, 1 / (1 + np.exp(-base["x1"].to_numpy()[eval_rows])))
    screener = type("S", (), {"_agent_sketch": sketch})()
    # C2 is information only by default: measured, never a failure.
    noise = rng.normal(size=n)
    _, default = model_checks(screener, noise, ChecksConfig())
    assert default == "" and ChecksConfig().min_variable_gini is None
    checks = ChecksConfig(min_variable_gini=0.05)                # made a gate, as the config can
    # C1: a rescaled model column is a near-copy - |rho| 1 with it, named.
    measured, reason = model_checks(screener, (base["x1"] * 3).to_numpy(), checks)
    assert measured["max_model_rho"] > 0.99 and measured["nearest"] == "x1"
    assert reason.startswith("explained by the model")
    # Pairwise by design: the sum of two columns is close to neither - the fit judges it.
    mixed, ok_mixed = model_checks(screener, (base["x1"] + base["x2"]).to_numpy(), checks)
    assert mixed["max_model_rho"] < 0.9 and not ok_mixed.startswith("explained")
    # C2: noise alone ranks nothing; the hidden driver does - its variable Gini is
    # |2·AUC - 1| of it as a score for y.
    _, gated = model_checks(screener, noise, checks)
    assert gated.startswith("no signal")
    found, ok = model_checks(screener, hidden, checks)
    assert not ok and found["variable_gini"] > 0.3 and found["max_model_rho"] < 0.1
    from sklearn.metrics import roc_auc_score
    assert found["variable_gini"] == pytest.approx(abs(2 * roc_auc_score(y, hidden) - 1), abs=1e-4)
    # C1's exception still reads the residual: the hidden driver tracks it.
    assert found["residual_rho"] > 0.2


def test_the_model_history_reaches_the_brief_and_check_c0(no_history, tmp_path):
    from agent.composer import compose as brief
    from agent.model_history import read

    from pathlib import Path

    empty = read(Path(__file__).resolve().parents[1] / "data/cdss_us_sbs/model_history.md")         # the template: Gen9, no rows
    assert empty == {"current": "Gen9", "variables": []}
    doc = tmp_path / "history.md"
    doc.write_text("Current model: Gen9\n\n| generation | variable | description | status | why |\n"
                   "| --- | --- | --- | --- | --- |\n"
                   "| Gen7 | income_to_limit | income relative to the credit limit | dropped | unstable across vintages |\n")
    no_history.cfg.agent.model_history = str(doc)
    try:
        session = _session(no_history, "x", params=RunParams(K=2, levels=["L1"]))
        assert "`income_to_limit` (Gen7, dropped: unstable across vintages)" in brief(session)
        code = "def build(spark, sources, base):\n    out = base[['id']].copy()\n    out['inc_lim'] = base['income_est'] / base['credit_limit']\n    return out"
        seen = screen_feature(session, "inc_lim", "income relative to the credit limit", "L1", code)
        assert not seen["ok"] and "Gen7 - dropped (unstable across vintages)" in seen["error"]
        assert session.attempts == 0
        fixed = screen_feature(session, "inc_lim", "income relative to the credit limit", "L1", code,
                               differs="six-month median income, which is stable across vintages")
        assert "intent" in fixed
    finally:
        no_history.cfg.agent.model_history = None


def test_a_request_on_the_board_is_kept_or_dropped_and_says_why():
    from agent.board import _evaluation, _request_outcome

    challenged = {"status": "dropped", "challenge": {"reasoning": "utilisation is a base column"}}
    assert _request_outcome(challenged, True) == (
        "dropped", "challenge: the current data already supplies it - utilisation is a base column")
    assert _request_outcome({"status": "kept", "deleted": True}, True) == ("dropped", "removed by the analyst")
    assert _request_outcome({"approved": False, "note": "too costly"}, True) == (
        "dropped", "rejected by the analyst: too costly")
    assert _request_outcome({"approved": True}, True)[0] == "kept"
    assert _request_outcome({"status": "proposed"}, True)[0] == "dropped"     # the run ended first
    assert _request_outcome({"status": "proposed"}, False)[0] == "pending"    # still running
    # Evaluation is for verified features only - whether it was evaluated, not how it did.
    assert _evaluation({"verified": False}, "r:f", {}) == ""
    assert _evaluation({"verified": True}, "r:f", {}) == "not evaluated"
    assert _evaluation({"verified": True, "deleted": True}, "r:f", {}) == "removed"
    assert _evaluation({"verified": True}, "r:f", {"r:f": {"removed": False}}) == "evaluated"
    assert _evaluation({"verified": True}, "r:f", {"r:f": {"removed": True}}) == "evaluated · removed"


def test_a_round_that_keeps_missing_the_spread_still_keeps_its_ideas(no_history):
    from agent.tools.ideas import focus_engines, record_ideas

    # The run that lost its ideas: three per round, L1 and L2 both wanted.
    session = _session(no_history, "x", params=RunParams(K=10, levels=["L1", "L2"], ideas_per_round=3))
    session.quota = {"L2": 6, "L1": 4}
    focus = focus_engines(session)
    narrow = [{"name": f"i{n}", "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": focus[n % 2], "lens": lens, "level": "L1", "measures": ["first way to measure it", "second way to measure it"], 
               "description": f"idea {n}", "data": "x"}
              for n, lens in enumerate(["calendar", "recency", "trend"])]
    sent_back = record_ideas(session, narrow)
    assert not sent_back["ok"]
    # It says what to change, not only what is missing.
    assert "To fix: change the engine of 1 idea(s) to one not used yet" in sent_back["error"]
    assert "make one idea level L2" in sent_back["error"]
    # The last resort: recorded anyway, with the rules it missed - never lost.
    kept = record_ideas(session, narrow + [{"name": "Bad Name", "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": "x", "lens": "trend"}],
                        lenient=True)
    assert kept["ok"] and [i["name"] for i in session.ideas] == ["i0", "i1", "i2"]
    recorded = next(e for e in session.events if e["event"] == "ideas_recorded")
    assert recorded["lenient"] and any("engines" in m for m in recorded["missed"])
    assert any("snake_case" in m for m in recorded["missed"])           # the invalid one, skipped
    assert (session.run_dir / "ideas.json").exists()                     # on the board


def test_an_idea_is_a_hypothesis_its_features_name_it(workspace):
    from agent.board import board_rows
    from agent.tools.ideas import focus_engines, record_ideas

    session = _session(workspace, "x", params=RunParams(K=2, levels=["L1"]))
    focus = focus_engines(session)
    engines = [*focus, *[e for e in ("analogy", "others", "contrastive", "mechanism") if e not in focus]][:4]
    good = [{"name": n, "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": e, "lens": l, "level": "L1", "description": f"the {n} hypothesis",
             "measures": [f"{n} measured one way", f"{n} measured another way"], "data": "base"}
            for n, e, l in zip(["capacity_strain", "limit_dependence", "tenure_maturity", "income_mismatch"],
                               engines, ["capacity", "level", "trend", "peer"])]
    # A feature's name is not an idea's, and one way to measure it is not enough.
    feature_like = record_ideas(session, [{**good[0], "name": "income_to_limit_6m"}, *good[1:]])
    assert not feature_like["ok"] and "reads like a feature" in feature_like["error"]
    one_measure = record_ideas(session, [{**good[0], "measures": ["just one"]}, *good[1:]])
    assert not one_measure["ok"] and "2 to 5 measures" in one_measure["error"]
    assert record_ideas(session, good)["ok"]
    # Features are named for what they compute, and say which idea they test.
    code = "def build(spark, sources, base):\n    out = base[['id']].copy()\n    out['{n}'] = base['income_est'] / base['credit_limit'] ** 0.5\n    return out"
    reply = screen_feature(session, "income_over_limit", "income per unit of limit", "L1",
                           code.format(n="income_over_limit"), idea="capacity_strain")
    assert "intent" in reply and session.ledger[0]["idea"] == "capacity_strain"
    assert session.ledger[0]["checks"]["seen_before"].startswith("new")      # C0, on record
    row = next(r for r in board_rows(workspace) if r["name"] == "income_over_limit")
    assert row["idea"] == "capacity_strain" and len(row["idea_measures"]) == 2


def test_the_proposal_message_carries_each_idea_in_the_order_to_work_it(no_history):
    from agent.agent import _propose
    from agent.tools.ideas import focus_engines, record_ideas

    session = _session(no_history, "x", params=RunParams(K=2, levels=["L1"]))
    focus = focus_engines(session)
    engines = [*focus, *[e for e in ("analogy", "others", "contrastive", "mechanism") if e not in focus]][:4]
    ideas = [{"name": n, "title": "A plain title", "summary": "Who does what, and why it means risk.", "engine": e, "lens": l, "level": "L1", "description": f"the {n} hypothesis",
              "measures": [f"{n} measured one way", f"{n} measured another way"], "data": "base columns"}
             for n, e, l in zip(["capacity_stress", "limit_reliance", "tenure_seasoning", "income_gap"],
                                engines, ["capacity", "level", "trend", "peer"])]
    assert record_ideas(session, ideas)["ok"]
    session.ledger.append({"intent": "I1", "name": "limit_doubled", "idea": "limit_reliance",
                           "verified": False, "reason": "explained by the model: R² 1.00; nearest `credit_limit`"})
    text = _propose(session)
    assert text.startswith("Round 1 - proposals") and "Still wanted: 2 results" in text
    for n in ("capacity_stress", "limit_reliance", "tenure_seasoning", "income_gap"):
        assert f"`{n}` - " in text and f"{n} measured another way" in text
    assert "Built so far: limit_doubled ✗ explained by the model" in text
    assert "Why not yet: explained by the model" in text
    assert "Gini gain above" in text and 'idea="<idea>"' in text
    order = next(e["order"] for e in session.events if e["event"] == "ideas_ordered")
    assert text.index(f"`{order[0]}`") < text.index(f"`{order[-1]}`")      # in the drawn order


def test_every_model_call_is_traced_with_what_went_in_and_came_out(tmp_path):
    import asyncio

    from agents import Agent, ModelResponse, Runner, Usage
    from agents.models.interface import Model
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from agent.llm_trace import TraceHooks, TraceStore

    class Scripted(Model):
        """Answers with text, reports usage - as the openai backend does."""
        async def get_response(self, system_instructions, input, model_settings, tools,
                               output_schema, handoffs, tracing, **kwargs):
            text = ResponseOutputText(type="output_text", text="the answer", annotations=[])
            message = ResponseOutputMessage(id="m1", type="message", role="assistant",
                                            status="completed", content=[text])
            return ModelResponse(output=[message], usage=Usage(requests=1, input_tokens=120,
                                                               output_tokens=7, total_tokens=127),
                                 response_id="r1")

        def stream_response(self, *args, **kwargs):
            raise NotImplementedError

    store = TraceStore(tmp_path / "traces.db")
    agent = Agent(name="feature_engineer", instructions="THE BRIEF", model=Scripted())
    hooks = TraceHooks(store, "run_1", "propose", kind="direction", round=2)
    result = asyncio.run(Runner.run(agent, "propose a feature", hooks=hooks))
    assert result.final_output == "the answer"

    [call] = store.calls("run_1")
    assert (call["stage"], call["round"], call["call"], call["outcome"]) == ("propose", 2, 1, "ok")
    assert (call["input_tokens"], call["output_tokens"], call["tokens_estimated"]) == (120, 7, 0)
    assert call["duration_ms"] is not None and "the answer" in call["output_preview"]
    full = store.call(call["id"])
    assert full["system_prompt"] == "THE BRIEF"                       # the brief, kept once
    assert "propose a feature" in json.dumps(full["input_json"])       # what the model saw
    assert "the answer" in json.dumps(full["output_json"])
    # A second call numbers on; the brief is stored once.
    asyncio.run(Runner.run(agent, "again", hooks=TraceHooks(store, "run_1", "propose", round=2)))
    assert [c["call"] for c in store.calls("run_1")] == [1, 2]
    assert store._conn.execute("SELECT COUNT(*) FROM prompts").fetchone()[0] == 1
    store.delete_run("run_1")
    assert store.calls("run_1") == []


def test_the_trace_viewer_shows_runs_calls_and_their_messages(tmp_path):
    import time

    from agent.llm_trace import TraceStore
    from agent.trace_viewer import create_viewer

    store = TraceStore(tmp_path / "llm_traces.db")
    row = store.begin(run_id="run_1", stage="propose", round=1, call=1, model="gpt-4.1",
                      started_at=time.time(), input_items=1, system_sha=store.prompt("THE BRIEF"),
                      input_json=json.dumps([{"role": "user", "content": "propose <a feature>"}]),
                      outcome="unfinished")
    store.finish(row, duration_ms=1200, input_tokens=50, output_tokens=9, outcome="ok",
                 tool_calls=json.dumps(["screen_feature"]),
                 output_json=json.dumps([{"type": "function_call", "name": "screen_feature",
                                          "arguments": "{\"name\": \"x\"}"}]))
    client = create_viewer(tmp_path / "llm_traces.db").test_client()
    assert client.get("/").headers["Location"].endswith("/trace")      # the trace lives at /trace
    index = client.get("/trace").get_data(as_text=True)
    assert "run_1" in index and "propose" in index
    assert "<aside class='side'>" in index and "href='/trace/run/run_1'" in index   # the left panel
    page = client.get("/trace/run/run_1").get_data(as_text=True)     # the conversation
    assert "propose &lt;a feature&gt;" in page                 # the runner's turn, escaped
    assert "Runner (user message)" in page                     # left: the runner's turns
    assert "LLM model (assistant message) → tool call · screen_feature" in page    # right
    assert "Tool (run by the runner) · screen_feature" in page
    assert "model call 1" in page and "1.2 s" in page
    assert page.count("THE BRIEF") == 1                        # each brief once
    assert client.get("/trace/run/run_1/lanes").status_code == 404   # one view: the conversation
    sha = store._conn.execute("SELECT sha FROM prompts").fetchone()[0]
    assert "THE BRIEF" in client.get(f"/trace/prompt/{sha}").get_data(as_text=True)
    assert client.get("/trace/run/nope").status_code == 404
    assert client.get("/run/run_1").headers["Location"].endswith("/trace/run/run_1")   # old links



def test_each_stage_reads_its_own_brief_and_only_what_this_run_can_need(workspace, tmp_path):
    from agent.composer import compose

    session = _session(workspace, "x", params=RunParams(K=2, levels=["L1", "L2"]))
    ideas, propose = compose(session, "ideas"), compose(session, "propose")
    # The ideas stage: engines, lenses, the ideas skill - no code contract.
    assert "| `mechanism` |" in ideas and "## An idea is a hypothesis" in ideas
    assert "## Writing the code" not in ideas and "### The contract" not in ideas
    assert "## Levels" in ideas                               # what L1 / L2 mean
    # The proposals: the code contract, scale, evaluation - not the engine table.
    # Everything about the script in one part of the feature skill.
    code = propose.split("## Writing the code", 1)[1].split("\n## ", 1)[0]
    assert all(part in code for part in ("### The contract", "### pandas slips", "### No loops",
                                         "### Scale - the screen is a sample", "### Examples"))
    assert "## Skill: evaluate" in propose
    assert "| `mechanism` |" not in propose and "## Then, per feature" in propose
    assert "## Data size" in propose and "## Data size" not in ideas
    # L3 is off: its section is in neither. Linkage: in the proposals only, and only
    # while a source the run may use is unlinked.
    from agent.composer import sections

    for text in (ideas, propose):
        assert "## L3 - when the data you need is not there" not in text
    assert "## Linkage - once per source" not in ideas
    assert ("## Linkage - once per source" in propose) == sections._needs_linkage(session)
    with_l3 = _session(workspace, "x", params=RunParams(K=2, levels=["L1", "L3"]))
    assert "## L3 - when the data you need is not there" in compose(with_l3, "propose")
    # Forced either way: present when a source needs linking, absent when none does.
    original = sections._needs_linkage
    try:
        sections.SECTION_WHEN[("data_sourcing", "Linkage")] = lambda s: True
        assert "## Linkage - once per source" in compose(session, "propose")
        assert "## Linkage - once per source" not in compose(session, "ideas")
        sections.SECTION_WHEN[("data_sourcing", "Linkage")] = lambda s: False
        assert "## Linkage - once per source" not in compose(session, "propose")
    finally:
        sections.SECTION_WHEN[("data_sourcing", "Linkage")] = original



def test_a_failed_script_leaves_its_name_free_for_the_fix(workspace):
    session = _session(workspace, "x", params=RunParams(K=3))
    broken = "def build(spark, sources, base):\n    return base[['id', 'as_of']]"
    assert screen_feature(session, "util_band_x", "d", "L1", broken)["reason"].startswith("script failed")
    fixed = ("def build(spark, sources, base):\n    out = base[['id']].copy()\n"
             "    out['util_band_x'] = (base['income_est'] % 997).astype(float)\n    return out")
    again = screen_feature(session, "util_band_x", "d", "L1", fixed)       # the same name, fixed
    assert "intent" in again and again["intent"] == "I2"
    # A built one keeps its name.
    taken = screen_feature(session, "util_band_x", "d", "L1", fixed.replace("997", "991"))
    assert not taken["ok"] and "already taken" in taken["error"]


def _evaluated_pay_to_spend(workspace, **kwargs):
    """A run that verifies the planted feature, then an evaluation of it."""
    from agent.evaluate import Evaluation

    workspace.cfg.analysis.shap.enabled = False
    session = _session(workspace, "payments vs spend", params=RunParams(K=1))
    for source in ("payments", "spends"):
        assert propose_linkage(session, source, LINK, "event_dt")["ok"]
    assert screen_feature(session, "pay_to_spend_90d", "d", "L2", PAY_TO_SPEND)["verified"]
    evaluation = Evaluation(workspace, [f"{session.run_id}:pay_to_spend_90d"], {}, **kwargs)
    return evaluation, evaluation.run()


def test_a_feature_the_enforced_gates_drop_still_shows_in_the_results(no_history):
    import copy as copying

    from agent.evaluate import evaluation_results

    workspace = no_history
    saved = copying.deepcopy(workspace.cfg)
    workspace.cfg.run.gates = "enforce"
    workspace.cfg.feature_selection.spearman.target_min_abs = 0.99     # nothing gets through
    try:
        evaluation, out = _evaluated_pay_to_spend(workspace)
    finally:
        workspace.cfg = saved
    assert {r["variant"] for r in out["comparison"]} == {"base"}       # only base trained ...
    [row] = evaluation_results(workspace)                               # ... and the feature still shows
    assert row["variant"] == "loi__pay_to_spend_90d" and row["trained"] is False
    assert row["gini_gain"] is None and row["verdict"] == "FAIL"
    assert "not trained: dropped at feature selection" in row["not_trained"]
    assert "run.gates: enforce" in row["not_trained"]


def test_the_preliminary_results_set_a_pool_feature_on_the_cases_against_non_cases(no_history,
                                                                                 monkeypatch):
    from agent.preliminary import preliminary

    workspace = no_history
    tc = workspace.cfg.discovery.additional_data.target_cases
    monkeypatch.setattr(tc, "compare", ["bureau_score", "not_a_column"])
    session = _session(workspace, "payments vs spend", params=RunParams(K=1))
    for source in ("payments", "spends"):
        assert propose_linkage(session, source, LINK, "event_dt")["ok"]
    assert screen_feature(session, "pay_to_spend_90d", "d", "L2", PAY_TO_SPEND)["verified"]
    key = f"{session.run_id}:pay_to_spend_90d"
    with pytest.raises(ValueError, match="not in the feature pool"):
        preliminary(workspace, ["nope:x"])

    # No evaluation: the feature is computed on the cases, the negatives are the screen's.
    out = preliminary(workspace, [key], bin_days=60)
    assert [f["column"] for f in out["features"]] == ["pay_to_spend_90d"]
    # Paired: as many non-cases as cases.
    assert out["groups"]["positive"] == 24 and out["groups"]["negative"] == 24
    assert out["compare"] == ["bureau_score"] and any("not_a_column" in n for n in out["notes"])
    assert out["event"] == "the last row of each case"                  # no event column: the default
    assert not any("event_column" in n for n in out["notes"])
    kept = list((Path(workspace.cfg.agent.run_dir) / "preliminary" / "cases").glob("*.parquet"))
    assert len(kept) == 1                                               # kept for the next call
    # Statistics per series: every registered one, the cases at their last row vs the non-cases.
    for name in ("pay_to_spend_90d", "bureau_score"):
        stats = out["stats"][name]
        assert stats["n_pos"] == 24 and stats["n_neg"] == out["groups"]["negative"]
        assert {"mean_diff", "std_mean_diff", "separation"} <= set(stats)
        assert stats["cutoff_side"] in (">=", "<=") and 0 <= stats["react_neg"] <= 1
        assert stats["react_pos"] - stats["react_neg"] >= 0     # the threshold favours the cases
    # Curves for both groups over the days before the event, in 60-day bins, latest last.
    for group in ("positive", "negative"):
        curve = out["curves"][group]["pay_to_spend_90d"]
        assert curve and [c["days"] for c in curve] == sorted({c["days"] for c in curve}, reverse=True)
        assert all(c["days"] % 60 == 0 for c in curve) and curve[-1]["days"] == 0
    curve = out["curves"]["positive"]["pay_to_spend_90d"]
    ref = out["negatives"]["pay_to_spend_90d"]
    assert curve[-1]["z"] == pytest.approx((curve[-1]["median"] - ref["mean"]) / ref["std"])
    # Single timelines on both sides, for a case beside a non-case; none is a case.
    positive, negative = out["timelines"]["positive"], out["timelines"]["negative"]
    assert len(positive) == 24 and positive["900000"][-1]["days"] == 0
    assert len(negative) == 24 and not set(negative) & set(positive)
    # Each case beside a non-case - the pairs the two-case view steps through.
    assert len(out["pairs"]) == 24 and {p[0] for p in out["pairs"]} == set(positive)
    assert {p[1] for p in out["pairs"]} == set(negative)
    assert all(r["days"] >= 0 for rows in negative.values() for r in rows)
    again = preliminary(workspace, [key], bin_days=60)                  # from what was kept
    assert again["stats"] == out["stats"]
    # Compared with any numeric column of the dataset, chosen per call.
    assert {"bureau_score", "utilization"} <= set(out["compare_choices"])
    assert "pay_to_spend_90d" not in out["compare_choices"] and "id" not in out["compare_choices"]
    other = preliminary(workspace, [key], bin_days=60, compare=["utilization"])
    assert other["compare"] == ["utilization"] and "utilization" in other["stats"]
    assert "bureau_score" not in other["stats"]
    # Resampled: other non-cases, as many, still none a case; the same seed draws the same.
    drawn = preliminary(workspace, [key], bin_days=60, seed=7)
    assert len(drawn["timelines"]["negative"]) == 24 and drawn["seed"] == 7
    assert set(drawn["timelines"]["negative"]) != set(negative)
    assert not set(drawn["timelines"]["negative"]) & set(positive)
    assert set(preliminary(workspace, [key], bin_days=60, seed=7)["timelines"]["negative"]) == \
        set(drawn["timelines"]["negative"])


def test_inference_scores_the_target_cases_with_base_and_the_variant(no_history):
    import pandas as pd

    from agent.evaluate import evaluation_results
    from agent.infer import Inference, inference_result, list_inferences, preview

    workspace = no_history
    cases = preview(workspace)
    assert cases["error"] is None and cases["cases"] == 24 and cases["missing_base"] == []
    assert cases["id_example"].count("_") == cases["model_id_example"].count("_")
    assert {n: s["state"] for n, s in cases["sources"].items()} == \
        {"balances": "provided", "payments": "provided", "spends": "provided"}

    evaluation, out = _evaluated_pay_to_spend(workspace)
    assert (evaluation.folder / "features.json").exists()
    assert set(out["score_cutoffs"]) == {"base", "loi__pay_to_spend_90d"}
    # The results: the score level of base and of the model, and the nearest base
    # feature's SHAP rank in each.
    [row] = evaluation_results(workspace)
    assert row["score_base"] == pytest.approx(out["mean_scores"]["base"])
    assert row["score_change"] == pytest.approx(row["score_mean"] / row["score_base"] - 1)
    [listed] = list_inferences(workspace)
    assert listed["status"] == "none" and [v["variant"] for v in listed["variants"]] == \
        ["loi__pay_to_spend_90d"]

    # A source the features read needs the cases' own history: without it, Setup
    # marks it and the inference stops, saying which.
    tc = workspace.cfg.discovery.additional_data.target_cases
    given = dict(tc.sources)
    tc.sources["payments"] = "no_such_file.parquet"           # by default: payments.parquet in dir
    try:
        lacking = preview(workspace)["sources"]["payments"]
        assert lacking["state"] == "not_found" and lacking["needed_by"] == 1
        with pytest.raises(ValueError, match="no history of payments"):
            Inference(workspace, evaluation.eval_id).run()
    finally:
        tc.sources = given

    job = Inference(workspace, evaluation.eval_id, flag_top=0.05)      # every model it trained
    result = job.run()
    summary = result["summaries"]["loi__pay_to_spend_90d"]
    assert summary["cases"] == 24 and result["cutoffs"]["base"] == out["score_cutoffs"]["base"]["0.05"]
    # The planted story: defaulters' payback slides long before base sees anything,
    # so base + the payback feature flags more of them, and sooner.
    defaulted = [c for c in summary["per_case"] if c["case"] < "900012"]    # the synthetic defaulters
    assert sum(c["first_variant"] is not None for c in defaulted) > \
        sum(c["first_base"] is not None for c in defaulted)
    assert summary["outcomes"]["earlier"] + summary["outcomes"]["only_variant"] >= 3
    assert summary["outcomes"]["later"] + summary["outcomes"]["only_base"] == 0
    scores = pd.read_parquet(job.folder / "scores.parquet")
    assert scores["pay_to_spend_90d"].notna().mean() > 0.9             # the cases' own histories
    detail = inference_result(workspace, job.infer_id)
    assert len(detail["timelines"]) == 24 and detail["status"] == "done"
    assert set(detail["timelines"]["900000"][0]["scores"]) == {"base", "loi__pay_to_spend_90d"}
    assert list_inferences(workspace)[0]["status"] == "done"
    # Segmentation reports the target cases too, from the inference: with no outcome in
    # their rows, the share of cases each model flags at its own top-share cutoff.
    from agent.segments import segments

    cut = segments(workspace, [f"{evaluation.eval_id}:loi__pay_to_spend_90d"],
                   [{"label": "low", "conditions": [{"column": "utilization", "hi": 0.5}]}])
    cases = cut["segments"][-1]
    assert cases["label"] == "Target cases" and cases["cases"] and not cases["labelled"]
    assert cases["n"] == 24 and cases["base"]["adj_gini"] is None
    flagged = cases["base"]["capture@0.05"]
    last = scores.sort_values(["_case", "_t"]).groupby("_case").tail(1)
    assert flagged == pytest.approx((last["score__base"] >= result["cutoffs"]["base"]).mean())
    gain = cases["features"][f"{evaluation.eval_id}:loi__pay_to_spend_90d"]["capture@0.05"]["gain"]
    assert gain >= 0                                                    # the feature flags more of them

    # An evaluation from before cutoffs were kept: test is scored again to set them.
    done = next(e for e in evaluation.events if e["event"] == "eval_done")
    done.pop("score_cutoffs")
    lines = (evaluation.folder / "events.jsonl").read_text().splitlines()
    (evaluation.folder / "events.jsonl").write_text("\n".join(
        json.dumps({k: v for k, v in json.loads(line).items() if k != "score_cutoffs"})
        for line in lines) + "\n")
    again = Inference(workspace, evaluation.eval_id, flag_top=0.05).run()   # replaces the first
    assert again["cutoffs"]["base"] == pytest.approx(result["cutoffs"]["base"], rel=1e-3)


def test_a_warehouse_evaluation_builds_each_feature_as_checked_sql(no_history, tmp_path, monkeypatch):
    """With agent.warehouse on, a feature is written as SQL, checked on the screen ids
    against its screened values (a wrong draft goes back with the rows that differ),
    exported over the full splits, downloaded and joined by id."""
    import numpy as np
    import pandas as pd

    from agent import warehouse
    from agent.evaluate import Evaluation

    workspace = no_history
    session = _session(workspace, "payments vs spend", params=RunParams(K=1))
    for source in ("payments", "spends"):
        assert propose_linkage(session, source, LINK, "event_dt")["ok"]
    assert screen_feature(session, "pay_to_spend_90d", "d", "L2", PAY_TO_SPEND)["verified"]
    key = f"{session.run_id}:pay_to_spend_90d"
    local = Evaluation(workspace, [key], {}).materialise()        # what the scripts build here
    id_col = workspace.id_col
    truth = pd.concat(f[[id_col, "pay_to_spend_90d"]] for f in local.values()).drop_duplicates(id_col)
    screened = pd.read_parquet(session.run_dir / "values" / "pay_to_spend_90d.parquet")
    screened.columns = ["id", "value"]

    class Stand(warehouse.Warehouse):
        exported: list = []

        def estimate(self, sql):
            return 2 * 10**9

        def upload_ids(self, ids, name):
            self.ids = ids.astype(str)
            return f"proj.ds.{name}"

        def query(self, sql):                      # the check: the screened values, or off by one
            values = screened.set_index(screened["id"].astype(str))["value"].reindex(self.ids)
            return pd.DataFrame({id_col: self.ids.to_numpy(),
                                 "pay_to_spend_90d": (values + ("WRONG" in sql)).to_numpy()})

        def export(self, sql, name):
            Stand.exported.append(sql)
            return f"gs://bucket/{name}.csv"

        def download(self, uri, path):
            path.parent.mkdir(parents=True, exist_ok=True)
            truth.to_csv(path, index=False)
            return path

    monkeypatch.setitem(warehouse.WAREHOUSES, "stand", Stand)
    w = workspace.cfg.agent.warehouse
    monkeypatch.setattr(w, "backend", "stand")
    monkeypatch.setattr(w, "splits", {"train": "proj.ds.train", "valid": "proj.ds.oos", "test": "proj.ds.oot"})
    monkeypatch.setattr(w, "sources", {"payments": "proj.ds.payments", "spends": "proj.ds.spends"})
    monkeypatch.setattr(w, "check_rows", 50)
    prompts, drafts = [], iter([warehouse.Draft(sql="SELECT 1 AS WRONG"),
                                warehouse.Draft(sql="WITH p AS (SELECT 1)\nSELECT * FROM p -- RIGHT")])
    monkeypatch.setattr(warehouse, "TRANSLATOR", lambda cfg, prompt: (prompts.append(prompt), next(drafts))[1])
    evaluation = Evaluation(workspace, [key], {})
    frames = warehouse.materialise(evaluation)
    for split, frame in frames.items():                       # through a CSV: to its precision
        assert np.allclose(frame["pay_to_spend_90d"], local[split]["pay_to_spend_90d"], equal_nan=True)
    # The draft that missed went back with the rows that differ; the second passed.
    assert len(prompts) == 2 and "50 of 50 differ" in prompts[1] and '"python"' in prompts[1]
    assert "proj.ds.payments" in prompts[0] and "def build" in prompts[0] and "def link" in prompts[0]
    checked = [e for e in evaluation.log.events if e["event"] == "sql_checked"]
    assert [e["ok"] for e in checked] == [False, True]
    assert (evaluation.folder / "sql" / "pay_to_spend_90d.sql").read_text().endswith("-- RIGHT")
    # Exported over every id of the split tables, its own WITH continuing `base`.
    full = Stand.exported[0]
    assert full.startswith("WITH base AS (") and "UNION DISTINCT" in full and "`proj.ds.oot`" in full
    assert ",\np AS (SELECT 1)" in full
    # Translated once: a second evaluation reuses the checked SQL.
    warehouse.materialise(Evaluation(workspace, [key], {}))
    assert len(prompts) == 2
    # A query that would scan more than allowed is refused before it runs.
    monkeypatch.setattr(w, "max_gb", 1.0)
    with pytest.raises(RuntimeError, match="would scan 2.0 GB"):
        warehouse.materialise(Evaluation(workspace, [key], {}))


def test_ids_repeated_in_the_full_data_are_built_once_and_go_to_every_row(no_history, tmp_path):
    """The screen sample has each id once; the full train can repeat one. A script
    sees each id once - so a linked history is not doubled - and every row with the
    id gets its value."""
    import pandas as pd

    from agent.evaluate import Evaluation

    workspace = no_history
    session = _session(workspace, "payments vs spend", params=RunParams(K=1))
    for source in ("payments", "spends"):
        assert propose_linkage(session, source, LINK, "event_dt")["ok"]
    assert screen_feature(session, "pay_to_spend_90d", "d", "L2", PAY_TO_SPEND)["verified"]
    key = f"{session.run_id}:pay_to_spend_90d"
    once = Evaluation(workspace, [key], {}).materialise()["train"]

    train = pd.read_csv(workspace.cfg.data.paths["train"])
    repeated = tmp_path / "train.csv"
    pd.concat([train, train.head(50)]).to_csv(repeated, index=False)
    original = workspace.cfg.data.paths["train"]
    workspace.cfg.data.paths["train"] = str(repeated)
    try:
        evaluation = Evaluation(workspace, [key], {})
        twice = evaluation.materialise()["train"]
    finally:
        workspace.cfg.data.paths["train"] = original
    assert len(twice) == len(train) + 50
    value = "pay_to_spend_90d"
    assert twice[value].iloc[-50:].tolist() == pytest.approx(once[value].iloc[:50].tolist(), nan_ok=True)
    assert twice[value].iloc[:len(train)].tolist() == pytest.approx(once[value].tolist(), nan_ok=True)
    assert any("repeat an id" in e.get("message", "") for e in evaluation.events)


def test_a_feature_with_no_data_out_of_time_says_so():
    """A feature that varies on train but is one value on valid and test - its data
    stops before them - has no variable Gini there, and the reason says why."""
    import pandas as pd

    from agent.evaluate import _no_signal, variable_gini

    frames = {"train": pd.DataFrame({"x": [0.1, 0.5, 0.9, 0.0], "y": [0, 1, 1, 0]}),
              "valid": pd.DataFrame({"x": [0.0] * 4, "y": [0, 1, 0, 0]}),
              "test": pd.DataFrame({"x": [0.0] * 4, "y": [0, 1, 0, 0]})}
    assert variable_gini(frames["test"]["x"], frames["test"]["y"]) is None
    note = _no_signal("x", frames)
    assert note.startswith("one value (0) on valid and test") and "varies on train" in note


def test_exhaustion_at_half_the_target_is_sent_back_once_to_rethink(workspace):
    """The agent insists the direction is exhausted at half the target or less: once a
    run, it is sent back with where the run stands and why its attempts failed - and
    that analysis leads the next round of ideas. The second time, the run ends."""
    from agent.agent import _next_round
    from agent.tools import report_findings

    session = _session(workspace, "x", params=RunParams(K=4, levels=["L1"]))
    session.gated, session.ideas_required = True, True
    session.ledger = [
        {"name": "good_one", "level": "L1", "verified": True, "delta": 0.012, "reason": ""},
        {"name": "flat_one", "level": "L1", "verified": False, "delta": -0.002,
         "reason": "Gini gain -0.0020 is not above +0.0000"},
        {"name": "broken_one", "level": "L1", "verified": False, "reason": "script failed: KeyError"}]
    session.round_results = session.results()           # this round found nothing
    for _ in range(2):                                   # the usual early-report refusals
        assert not report_findings(session, "exhausted")["ok"]
    back = report_findings(session, "exhausted")
    assert not back["ok"] and session.round_spent and not session.finished
    text = back["error"]
    assert "quite challenging" in text and "`good_one` (L1, +0.0120)" in text
    assert "1 did not beat base on the screen" in text and "1 the script failed" in text
    # The analysis leads the next round's request, once.
    assert _next_round(session).startswith("Not yet.") and not session.rethink
    # Insisting again ends the run.
    session.round_spent = False
    report_findings(session, "still exhausted")
    assert session.finished


BY_MONTH = '''
def aggregate(spark, raw):
    r = raw[["customer_id", "period_end", "amount"]]
    return (r.groupby(["customer_id", "period_end"], as_index=False)
             .agg(spend=("amount", "sum"), n_txn=("amount", "size")))
'''

# The last three calendar months before as_of - from the events, then from the months.
SPEND_3M = '''
def build(spark, sources, base):
    s = sources["spends"]
    recent = s[s["event_dt"] >= s["as_of"] - pd.DateOffset(months=3)]
    out = base[["id"]].copy()
    out["{name}"] = out["id"].map(recent.groupby("id")["amount"].sum()).fillna(0.0)
    return out
'''
SPEND_3M_BY_MONTH = '''
def build(spark, sources, base):
    m = sources["spends_by_month"]
    recent = m[m["event_dt"] >= m["as_of"] - pd.DateOffset(months=3)]
    out = base[["id"]].copy()
    out["{name}"] = out["id"].map(recent.groupby("id")["spend"].sum()).fillna(0.0)
    return out
'''


def test_an_aggregate_joins_through_a_linkage_that_names_the_source_columns(no_history):
    import pandas as pd

    from agent.tools.aggregate import define_aggregate

    session = _session(no_history, "spend by month", params=RunParams(K=3))
    columns = list(no_history.sources()["spends"].columns)
    # Written for the raw source: it picks its columns by name - most of them are not
    # in the aggregate, and reach it empty.
    selecting = LINK.replace('out = ids.merge(source, on="customer_id")',
                             f'events = source[{columns!r}].copy()\n'
                             '    out = ids.merge(events, on="customer_id")')
    assert propose_linkage(session, "spends", selecting, "event_dt")["ok"]
    made = define_aggregate(session, "spends_by_month", "spends", "month",
                            "monthly spend", BY_MONTH, key="customer_id")
    assert made["ok"], made
    assert set(made["columns"]) == {"customer_id", "event_dt", "spend", "n_txn"}  # no empty columns
    # A filter on a column the aggregate lacks drops every row: said, not an empty table.
    other = next(c for c in columns if c not in ("customer_id", "event_dt"))
    filtering = selecting.replace('return out[out["event_dt"] < out["as_of"]]',
                                  f'return out[(out["event_dt"] < out["as_of"]) & out[{other!r}].notna()]')
    session = _session(no_history, "spend by month", params=RunParams(K=3))
    assert propose_linkage(session, "spends", filtering, "event_dt")["ok"]
    dropped = define_aggregate(session, "spends_by_month", "spends", "month", "monthly spend",
                               BY_MONTH, key="customer_id")
    assert not dropped["ok"] and "kept none of the aggregate's" in dropped["error"]


def test_a_probe_reads_the_runs_aggregates_and_a_script_that_does_not_parse_costs_nothing(no_history):
    from agent.tools import run_probe
    from agent.tools.aggregate import define_aggregate

    session = _session(no_history, "spend by month", params=RunParams(K=3))
    assert propose_linkage(session, "spends", LINK, "event_dt")["ok"]
    assert define_aggregate(session, "spends_by_month", "spends", "month", "monthly spend",
                            BY_MONTH, key="customer_id")["ok"]
    seen = run_probe(session, 'print(sorted(sources["spends_by_month"].columns))', "look")
    assert seen["ok"] and "n_txn" in seen["stdout"], seen
    # A script cut off mid-string: refused before it runs, no attempt spent.
    attempts = session.attempts
    cut = screen_feature(session, "spend_trend", "d", "L1",
                         'def build(spark, sources, base):\n    return base[["id"]].assign(x="a)\n')
    assert not cut["ok"] and "does not parse" in cut["error"] and "line 2" in cut["error"]
    assert session.attempts == attempts


def test_a_failed_script_shows_its_error_head_and_the_fix_for_a_known_mistake(no_history):
    session = _session(no_history, "errors", params=RunParams(K=3))
    # A KeyError listing every id: its type and the script's line still show.
    huge = screen_feature(session, "lookup", "d", "L1", (
        'def build(spark, sources, base):\n'
        '    s = base.set_index("id")["credit_limit"]\n'
        '    keys = (base["id"] + "_x").tolist()\n'
        '    return base[["id"]].assign(lookup=s.loc[keys].values)\n'))
    assert "line 4:" in huge.get("reason", ""), huge
    assert "KeyError" in huge["reason"]
    assert "characters) …" in huge["reason"] and len(huge["reason"]) < 800
    assert ".reindex" in huge.get("fix", ""), huge["reason"]
    # A boolean mask where groupby wants a column: refused before it runs, the way
    # to count in the reply.
    spent = session.attempts
    mask = screen_feature(session, "high_util_count", "d", "L1", (
        'def build(spark, sources, base):\n'
        '    n = base.groupby("id")[base["utilization"] > 0.9].sum()\n'
        '    return base[["id"]].assign(high_util_count=base["id"].map(n))\n'))
    assert not mask["ok"] and "assign(hit=mask)" in mask["error"] and session.attempts == spent
    # A flag no row reaches: constant - and the reply says what the column holds.
    session.failed_streak = 0                     # as after the probe the gate asks for
    never = screen_feature(session, "over_limit_5x", "d", "L1", (
        'def build(spark, sources, base):\n'
        '    return base[["id"]].assign(over_limit_5x=(base["utilization"] > 5).astype(float))\n'))
    assert never.get("reason", "").startswith("every screen row has the same value"), never
    assert set(never["inputs"]) == {"base.utilization"} and " to " in never["inputs"]["base.utilization"]
    # The constant check: not verified, not in the pool, and on the board as a check.
    from agent.evaluate import feature_pool
    from agent.process_log import outcome_of_feature

    assert "the constant check" in never["reason"] and not never["verified"]
    assert never["checks"]["constant"] is True and session.results() == 0
    assert not [f for f in feature_pool(no_history) if f["name"] == "over_limit_5x"]
    assert outcome_of_feature(session.ledger[-1]) == "constant"


def test_an_aggregate_summarises_a_source_before_it_is_joined(no_history):
    from agent.composer import compose
    from agent.tools.aggregate import define_aggregate

    workspace = no_history
    session = _session(workspace, "spend by month", params=RunParams(K=3, min_gini_gain=-1.0))
    linked = propose_linkage(session, "spends", LINK, "event_dt")
    # No key given: read from the code's on=, checked against the data, and said back.
    assert linked["ok"] and "join key ['customer_id'] - read from your code" in linked["recorded"]
    assert workspace.linkage_info("spends")["key"] == ["customer_id"]
    assert "is taken" in define_aggregate(session, "spends", "spends", "month", "d", BY_MONTH)["error"]
    assert "period must be" in define_aggregate(
        session, "spends_by_month", "spends", "year", "d", BY_MONTH)["error"]
    # The runner sets period_end; the script may not drop it or move it.
    dropped = define_aggregate(session, "spends_by_month", "spends", "month", "d",
                               BY_MONTH.replace('"customer_id", "period_end"]', '"customer_id"]')
                               .replace(', "period_end", "amount"]', ', "amount"]'), key="customer_id")
    assert not dropped["ok"] and "must keep 'period_end'" in dropped["error"]
    shifted = define_aggregate(session, "spends_by_month", "spends", "month", "d",
                               BY_MONTH.replace("    return (r.groupby",
                                                "    r = r.assign(period_end=r['period_end'] + pd.Timedelta(days=1))\n"
                                                "    return (r.groupby"), key="customer_id")
    assert not shifted["ok"] and "no event has" in shifted["error"]
    assert session.attempts == 0 and not session.aggregates

    # A category grouped by as well: the reply names it and how to fold it in.
    split = define_aggregate(session, "spends_by_month", "spends", "month", "d",
                             BY_MONTH.replace('"period_end", "amount"]', '"period_end", "amount", "mcc_group"]')
                             .replace('["customer_id", "period_end"], as_index', '["customer_id", "period_end", "mcc_group"], as_index'))
    assert not split["ok"] and "['mcc_group'] splits them" in split["error"]
    ran, real = [], session.run
    session.run = lambda *a, **k: ran.append(a) or real(*a, **k)
    wrong = define_aggregate(session, "spends_by_month", "spends", "month", "d", BY_MONTH,
                             key="cust")["error"]
    del session.run
    assert "is not a column of the raw 'spends'" in wrong and "customer_id" in wrong
    assert not ran                                   # refused before any script runs
    # No key: the one the linkage recorded.
    made = define_aggregate(session, "spends_by_month", "spends", "month",
                            "monthly spend and transactions", BY_MONTH)
    assert made["ok"], made
    a = session.aggregates["spends_by_month"]
    assert a["key"] == ["customer_id"]
    assert a["rows"] < a["source_rows"]
    assert set(a["columns"]) >= {"event_dt", "spend", "n_txn"}
    assert a["rows_per_id"] <= 20 and session.attempts == 0       # a month per row, not an event
    assert (session.run_dir / "aggregates" / "spends_by_month.py").exists()
    assert "spends_by_month" in compose(session)                   # the brief lists it
    assert not define_aggregate(session, "spends_by_month", "spends", "month", "d", BY_MONTH,
                                key="customer_id")["ok"]

    # A feature on it is L2: it reads additional data.
    as_l1 = screen_feature(session, "spend_3m_m", "d", "L1", SPEND_3M_BY_MONTH.format(name="spend_3m_m"))
    assert not as_l1["ok"] and "that is L2" in as_l1["error"] and session.attempts == 0
    # Months that end before as_of are exactly the events before it: the same values.
    assert screen_feature(session, "spend_3m", "3-month spend", "L2",
                          SPEND_3M.format(name="spend_3m"))["verified"]
    twin = screen_feature(session, "spend_3m_m", "spend over the last three months, by month",
                          "L2", SPEND_3M_BY_MONTH.format(name="spend_3m_m"), differs="from months")
    assert not twin["ok"] and "identical to `spend_3m`" in twin["error"], twin


def test_a_model_only_feature_is_l1_and_a_wrong_level_is_sent_back(no_history):
    session = _session(no_history, "x", params=RunParams(K=2, levels=["L1", "L2"]))
    product = 'def build(spark, sources, base):\n    out = base[["id"]].copy()\n' \
              '    out["util_by_tenure"] = base["utilization"] * base["tenure_months"]\n    return out\n'
    wrong = screen_feature(session, "util_by_tenure", "d", "L2", product)
    assert not wrong["ok"] and "which is L1" in wrong["error"] and session.attempts == 0
    assert screen_feature(session, "util_by_tenure", "d", "L1", product)["intent"] == "I1"


def _in_batches(monkeypatch):
    """A long source, as the runner meets it in the private environment: read a batch
    of rows at a time, split by key on disk, features built a chunk of ids at a time."""
    monkeypatch.setenv("AUTOFE_BATCH_ROWS", "300000")         # ~6 batches of spends
    monkeypatch.setenv("AUTOFE_PART_BYTES", str(8 * 2**20))   # ~4 partitions of it
    monkeypatch.setenv("AUTOFE_CHUNK_IDS", "1500")            # several chunks of ids


@pytest.mark.parametrize("batched", [False, True], ids=["whole", "in_batches"])
def test_evaluation_recomputes_an_aggregate_on_the_full_splits(no_history, monkeypatch, batched):
    import pandas as pd

    from agent.evaluate import Evaluation
    from agent.tools.aggregate import define_aggregate

    if batched:
        _in_batches(monkeypatch)
    workspace = no_history
    session = _session(workspace, "spend by month", params=RunParams(K=1, min_gini_gain=-1.0))
    assert propose_linkage(session, "spends", LINK, "event_dt")["ok"]
    assert define_aggregate(session, "spends_by_month", "spends", "month", "d", BY_MONTH,
                            key="customer_id")["ok"]
    assert screen_feature(session, "spend_3m_m", "d", "L2",
                          SPEND_3M_BY_MONTH.format(name="spend_3m_m"))["verified"]
    assert session.ledger[-1]["aggregates"]["spends_by_month"]["period"] == "month"
    assert session.ledger[-1]["sources"] == []                 # the long source is not linked

    key = f"{session.run_id}:spend_3m_m"
    train = Evaluation(workspace, [key], {}).materialise()["train"]
    evaluation = Evaluation(workspace, [key], {})
    evaluation.run()
    titles = [e.get("title", "") for e in evaluation.log.events if e["event"] == "code_status"]
    assert any(t.startswith("aggregate spends_by_month") and "full splits" in t for t in titles)
    assert not any(t.startswith("linkage for spends ") for t in titles)

    # The same sum straight from the raw events, on the full train split.
    spends = pd.read_parquet(workspace.sources()["spends"].data_path)
    spends["event_dt"] = pd.to_datetime(spends["event_dt"])
    ids = train[["id"]].drop_duplicates().copy()
    ids["customer_id"] = ids["id"].str.split("_").str[0]
    ids["as_of"] = pd.to_datetime(ids["id"].str.split("_").str[1], format="%Y%m%d")
    joined = ids.merge(spends, on="customer_id")
    joined = joined[(joined["event_dt"] < joined["as_of"])
                    & (joined["event_dt"] >= joined["as_of"] - pd.DateOffset(months=3))]
    expected = ids["id"].map(joined.groupby("id")["amount"].sum()).fillna(0.0)
    got = ids["id"].map(train.drop_duplicates("id").set_index("id")["spend_3m_m"])
    assert (got - expected).abs().max() < 1e-6

    # Inference summarises the cases' own history the same way.
    from agent.infer import Inference, preview

    assert preview(workspace)["sources"]["spends"]["needed_by"] == 1
    result = Inference(workspace, evaluation.eval_id).run()
    assert result["summaries"]["loi__spend_3m_m"]["cases"] == 24


# Per transaction: each id's spend in the 90 days before its as-of date.
SPEND_90D_PER_ID = '''
def aggregate(spark, raw):
    return (raw.groupby("id", as_index=False)
               .agg(spend_90d=("amount", "sum"), n_txn_90d=("amount", "size")))
'''


def test_a_per_transaction_aggregate_summarises_each_ids_window_in_chunks(no_history, monkeypatch):
    from agent.evaluate import Evaluation
    from agent.tools.aggregate import define_aggregate

    monkeypatch.setenv("AUTOFE_CHUNK_IDS", "700")             # several chunks on the screen ids
    monkeypatch.setenv("AUTOFE_BATCH_ROWS", "300000")         # and batches of the source
    workspace = no_history
    session = _session(workspace, "recent spend", params=RunParams(K=3, min_gini_gain=-1.0))
    assert propose_linkage(session, "spends", LINK, "event_dt")["ok"]
    assert "window_days is for" in define_aggregate(
        session, "spends_90d", "spends", "month", "d", BY_MONTH, window_days=90)["error"]
    made = define_aggregate(session, "spends_90d", "spends", "transaction",
                            "spend in the 90 days before", SPEND_90D_PER_ID, window_days=90)
    assert made["ok"], made
    a = session.aggregates["spends_90d"]
    assert a["rows_per_id"] == 1 and a["rows"] <= len(workspace.screen)
    assert set(a["columns"]) == {"spend_90d", "n_txn_90d"}
    one_row = SPEND_90D_PER_ID.replace('groupby("id", as_index=False)', 'groupby("customer_id", as_index=False)')
    assert "must return 'id'" in define_aggregate(session, "by_customer", "spends", "transaction",
                                                    "d", one_row, window_days=90)["error"]

    # The same values as the 90-day sum over the joined events.
    assert screen_feature(session, "spend_90d_raw", "90-day spend", "L2",
                          WINDOW.format(days=90, name="spend_90d_raw"))["verified"]
    from_agg = """
def build(spark, sources, base):
    out = base[["id"]].copy()
    out["{name}"] = out["id"].map(sources["spends_90d"].set_index("id")["spend_90d"]).fillna(0.0)
    return out
"""
    twin = screen_feature(session, "spend_90d_agg", "spend in the last 90 days, per transaction",
                          "L2", from_agg.format(name="spend_90d_agg"), differs="from an aggregate")
    assert not twin["ok"] and "identical to `spend_90d_raw`" in twin["error"], twin

    # Evaluation summarises the full splits the same way, without linking the source whole.
    ratio = """
def build(spark, sources, base):
    a = sources["spends_90d"].set_index("id")
    out = base[["id", "credit_limit"]].copy()
    spend = out["id"].map(a["spend_90d"]).fillna(0.0)
    out["{name}"] = np.where(out["credit_limit"] > 0, spend / out["credit_limit"], np.nan)
    return out[["id", "{name}"]]
"""
    assert screen_feature(session, "spend_90d_to_limit", "recent spend against the line", "L2",
                          ratio.format(name="spend_90d_to_limit"))["verified"]
    key = f"{session.run_id}:spend_90d_to_limit"
    evaluation = Evaluation(workspace, [key], {})
    train = evaluation.materialise()["train"]
    titles = [e.get("title", "") for e in evaluation.log.events if e["event"] == "code_status"]
    assert any(t.startswith("aggregate spends_90d (per transaction") for t in titles)
    assert not any(t.startswith("linkage for spends") for t in titles)
    assert train["spend_90d_to_limit"].notna().mean() > 0.5



def test_a_long_source_is_linked_in_batches_and_evaluated_by_chunk(no_history, monkeypatch):
    import pandas as pd

    from agent.evaluate import Evaluation

    _in_batches(monkeypatch)
    workspace = no_history
    session = _session(workspace, "recent spend", params=RunParams(K=1, min_gini_gain=-1.0))
    # A link that dedupes across events gives other rows batch by batch: refused.
    latest = LINK.replace('return out[out["event_dt"] < out["as_of"]]',
                          'out = out[out["event_dt"] < out["as_of"]]\n'
                          '    return out.drop_duplicates("id", keep="last")')
    refused = propose_linkage(session, "spends", latest, "event_dt")
    assert not refused["ok"] and "not row by row" in refused["error"], refused
    assert propose_linkage(session, "spends", LINK, "event_dt")["ok"]
    assert screen_feature(session, "spend_90d", "90-day spend", "L2",
                          WINDOW.format(days=90, name="spend_90d"))["verified"]

    key = f"{session.run_id}:spend_90d"
    evaluation = Evaluation(workspace, [key], {})
    train = evaluation.materialise()["train"]
    linked = [e for e in evaluation.log.events if e["event"] == "code_status"
              and e.get("state") == "ok" and e.get("mode") == "linkage"]
    assert linked and linked[0]["result"]["chunks"] > 1          # on disk by chunk of ids

    spends = pd.read_parquet(workspace.sources()["spends"].data_path)
    spends["event_dt"] = pd.to_datetime(spends["event_dt"])
    ids = train[["id"]].drop_duplicates().copy()
    ids["customer_id"] = ids["id"].str.split("_").str[0]
    ids["as_of"] = pd.to_datetime(ids["id"].str.split("_").str[1], format="%Y%m%d")
    joined = ids.merge(spends, on="customer_id")
    joined = joined[(joined["event_dt"] < joined["as_of"])
                    & (joined["event_dt"] >= joined["as_of"] - pd.Timedelta(days=90))]
    expected = ids["id"].map(joined.groupby("id")["amount"].sum()).fillna(0.0)
    got = ids["id"].map(train.drop_duplicates("id").set_index("id")["spend_90d"])
    assert (got - expected).abs().max() < 1e-6


def test_discovery_builds_from_a_cut_of_the_screen_customers_but_proposes_from_the_source(
        no_history, monkeypatch):
    import os

    import pandas as pd

    from agent._child import is_parts
    from agent.tools.linkage import ensure_linked, read_linked

    monkeypatch.setenv("AUTOFE_BATCH_ROWS", "300000")
    monkeypatch.setenv("AUTOFE_CHUNK_IDS", "700")             # several chunks of screen ids
    workspace = no_history
    full = str(workspace.sources()["spends"].discovery_path)
    first = _session(workspace, "recent spend", params=RunParams(K=2, min_gini_gain=-1.0))
    assert first.build_paths()["spends"] == full
    assert propose_linkage(first, "spends", LINK, "event_dt", key="customer_id")["ok"]
    assert "key=customer_id" in workspace.linkage_path("spends").read_text()
    # The screen ids' linked rows are on disk by chunk of ids, as at evaluation.
    assert is_parts(first.linked["spends"])
    chunked = screen_feature(first, "spend_90d", "90-day spend", "L2",
                             WINDOW.format(days=90, name="spend_90d"))
    assert chunked["verified"], chunked

    # Here the screen's customers hold nearly every row: a cut would save nothing,
    # so none is kept and the next run reads the source.
    assert _session(workspace, "x", params=RunParams(K=1)).build_paths()["spends"] == full
    # Where it is smaller, the next run builds from the cut - every row of the
    # screen's customers - while the agent still sees the source itself.
    import agent.tools.linkage as linkage

    monkeypatch.setattr(linkage, "CUT_MAX_SHARE", 1.0)
    assert ensure_linked(_session(workspace, "x", params=RunParams(K=1)), "spends") is None
    second = _session(workspace, "recent spend", params=RunParams(K=1))
    cut = second.build_paths()["spends"]
    assert cut != full and "extracts" in cut
    assert second.raw_paths()["spends"] == full
    rows, source = pd.read_parquet(cut), pd.read_parquet(full)
    linked = set(read_linked(first.linked["spends"])["customer_id"].astype(str))
    assert len(rows) < len(source)
    assert len(rows) == source["customer_id"].astype(str).isin(linked).sum()
    # ... and links to the same rows as the whole file did.
    assert ensure_linked(second, "spends") is None
    assert len(read_linked(second.linked["spends"])) == len(read_linked(first.linked["spends"]))

    # A changed source invalidates it.
    os.utime(full, (os.stat(full).st_atime, os.stat(full).st_mtime + 10))
    assert _session(workspace, "x", params=RunParams(K=1)).build_paths()["spends"] == full


def test_a_column_no_frame_has_is_refused_before_the_script_runs(no_history):
    from agent.execution import check_columns
    from agent.tools.screen import known_columns, screen_feature

    known = {"id", "as_of", "event_dt", "amount", "p"}
    said = check_columns('def build(spark, sources, base):\n    s = sources["p"]\n'
                         '    return s.sort_values(["<id>", "event_dt"])\n', known, "The id column is 'id'.")
    assert "'<id>'" in said and "line 3" in said and "Did you mean 'id'?" in said and "The id column is 'id'." in said
    # What the script makes is fine: an assignment, a keyword, a rename, a merge's suffix.
    for fine in ['def build(spark, sources, base):\n    s = sources["p"]\n    s["flag"] = s["amount"] > 0\n'
                 '    return s.groupby("id")["flag"].mean()\n',
                 'def build(spark, sources, base):\n    g = sources["p"].groupby("id", as_index=False)'
                 '.agg(total=("amount", "sum"))\n    return g[["id", "total"]]\n',
                 'def build(spark, sources, base):\n    m = base.merge(sources["p"], on="id", suffixes=("", "_pay"))\n'
                 '    return m["amount_pay"]\n',
                 'def build(spark, sources, base):\n    t = sources["p"].pivot_table(index="id", columns="kind")\n'
                 '    return t["CASH"]\n']:
        assert check_columns(fine, known | {"p"}) is None, fine
    # In a run: the model rows', the sources' and the aggregates' columns - refused
    # with nothing spent.
    session = _session(no_history, "payments vs spend", approver=AutoApprover(),
                       params=RunParams(K=1, levels=["L2"]))
    assert propose_linkage(session, "payments", LINK, "event_dt")["ok"]
    columns = known_columns(session)
    assert {"id", "payments", "amount"} <= columns and no_history.target not in columns
    out = screen_feature(session, "x_feat", "d", "L2",
                         'def build(spark, sources, base):\n    p = sources["payments"]\n'
                         '    return p.groupby("id")["paid_amount_total"].sum().reset_index()\n')
    assert not out["ok"] and "'paid_amount_total'" in out["error"] and "Nothing was spent" in out["error"]
    assert session.attempts == 0


def test_the_first_script_of_a_run_waits_for_a_look_at_the_frames(no_history):
    import asyncio

    from agent.tools import for_agent
    from agent.tools.explore import run_probe

    session = _session(no_history, "payments vs spend", params=RunParams(K=1, levels=["L1"]))
    tools = {t.name: t for t in for_agent(session)}
    code = ('def build(spark, sources, base):\n'
            '    return base[["id"]].assign(util_x2=base["utilization"] * 2)\n')
    args = json.dumps({"name": "util_x2", "description": "d", "level": "L1", "code": code})
    first = json.loads(asyncio.run(tools["screen_feature"].on_invoke_tool(None, args)))
    assert not first["ok"] and "look before the first attempt" in first["error"]
    assert session.attempts == 0 and not session.ledger
    from agent.process_log import outcome_of_refusal

    assert outcome_of_refusal(first["error"]) == "probe_gate"
    run_probe(session, "print(base.columns.tolist())")
    after = json.loads(asyncio.run(tools["screen_feature"].on_invoke_tool(None, args)))
    assert "look before" not in str(after.get("error", "")) and session.ledger


def test_a_reasoning_model_is_asked_for_low_effort_and_another_for_nothing():
    from agent.llm import is_reasoning, model_settings
    from validation.config import AgentConfig, LLMConfig

    assert is_reasoning("gpt-5") and is_reasoning("gpt-5-mini") and is_reasoning("azure/gpt-5.1")
    assert is_reasoning("o3-mini") and not is_reasoning("gpt-4.1") and not is_reasoning("gpt-4o")
    fast = model_settings(LLMConfig(model="gpt-5"))
    assert fast.reasoning.effort == "low" and fast.verbosity is None
    assert model_settings(LLMConfig(model="gpt-5", reasoning_effort="minimal", verbosity="low")).verbosity == "low"
    assert model_settings(LLMConfig(model="o3", verbosity="low")).verbosity is None   # o-series: none
    plain = model_settings(LLMConfig(model="gpt-4.1", reasoning_effort="high"), parallel_tool_calls=False)
    assert plain.reasoning is None and plain.parallel_tool_calls is False
    # A run's own model decides: gpt-5 picked for a run whose config names gpt-4.1.
    assert model_settings(LLMConfig(model="gpt-4.1"), "gpt-5").reasoning.effort == "low"
    with pytest.raises(ValueError, match="reasoning_effort"):
        AgentConfig(llm={"reasoning_effort": "max"})
    # A minute's thinking is not a stall: a reasoning model's calls get longer - unless set.
    from agent.llm import REASONING_TIMEOUTS, timeouts

    assert timeouts(LLMConfig(model="gpt-5")) == REASONING_TIMEOUTS
    assert timeouts(LLMConfig(model="gpt-5", stall_retry_s=60.0)) == (180.0, 60.0)
    assert timeouts(LLMConfig(model="gpt-4.1")) == (180.0, 40.0)


def test_the_ideas_message_says_the_spread_it_is_checked_for(no_history):
    from agent.agent import _focus

    session = _session(no_history, "payments vs spend", params=RunParams(K=5))
    said = _focus(session)["spread"]
    assert "at least 3 different engines" in said and "at least one from another engine" in said
    assert "different lenses" in said


def test_pandas_calls_that_cannot_work_are_refused_before_they_run(no_history):
    from agent.execution import check_pandas

    masked = """
def build(spark, sources, base):
    s = sources["spends"]
    big = s["amount"] > 100
    n = s.groupby("id")[big].sum()
    out = base[["id"]].copy()
    out["{name}"] = out["id"].map(n)
    return out
"""
    session = _session(no_history, "spend", params=RunParams(K=2, min_gini_gain=-1.0))
    assert propose_linkage(session, "spends", LINK, "event_dt")["ok"]
    refused = screen_feature(session, "big_n", "d", "L2", masked.format(name="big_n"))
    assert not refused["ok"] and "boolean mask after groupby" in refused["error"]
    assert "line 5" in refused["error"] and "assign(hit=mask)" in refused["error"]
    assert session.attempts == 0                                    # nothing spent
    # Each one the attempts log kept showing:
    assert "boolean mask" in check_pandas("x = s.groupby('id')[(s.a > 1) & (s.b < 2)].sum()")
    assert "boolean mask" in check_pandas("x = s.groupby('id')[s.a.isin([1])].any()")
    assert "date offset" in check_pandas("m['d'] = m['as_of'] - pd.offsets.MonthEnd(m['lag'] + 1)")
    assert "periods to int" in check_pandas(
        "m['k'] = (m['as_of'].dt.to_period('M') - m['e'].dt.to_period('M')).astype(int)")
    assert "groupby().apply()" in check_pandas(
        "b['r'] = b.groupby('c')['u'].apply(lambda x: x.shift(1).rolling(6).mean())")
    assert "months or years" in check_pandas("w = pd.Timedelta(3, 'M')")
    assert "does not define build" in check_pandas("x = raw.groupby('id').sum()", "feature")
    # ... and what works is left alone.
    assert check_pandas("x = s.assign(hit=s.a > 1).groupby('id')['hit'].sum()") is None
    assert check_pandas("x = s.groupby('id')[['a', 'b']].sum()") is None
    assert check_pandas("b['r'] = b.groupby('c', group_keys=False)['u'].apply(f)") is None
    assert check_pandas("b['r'] = b.groupby('c')['u'].transform('mean')") is None
    assert check_pandas("d = m['as_of'] - pd.offsets.MonthEnd(1)") is None
    assert check_pandas("w = pd.Timedelta(days=90)") is None


def test_an_error_gets_its_fix_and_keeps_its_type_and_line():
    from agent.execution import brief_error, pitfall

    assert "one frame first" in pitfall("ValueError: Can only compare identically-labeled Series objects")
    assert "transform" in pitfall("ValueError: cannot reindex on an axis with duplicate labels")
    assert "astype(str)" in pitfall("ValueError: You are trying to merge on int64 and object "
                                    "columns for key 'customer_id'. If you wish to proceed")
    assert "no column `underpay`" in pitfall("KeyError: 'Column not found: underpay'")
    assert "Merge on the key columns" in pitfall(
        "KeyError: \"[('105941_20240101_B', Timestamp('2023-07-31 00:00:00'))] not in index\"")
    # A deep stack cut to its end still reads as a traceback: the script's line, the error.
    tail = ("Traceback (most recent call last):\n  …\n"
            '  File "/run/code/c014.py", line 12, in build\n    x = s.loc[keys]\n'
            '  File "/site-packages/pandas/core/indexing.py", line 1, in f\n    pass\n'
            "KeyError: \"[('a', Timestamp('2023-07-31'))] not in index\"\n")
    brief = brief_error(tail)
    assert brief.startswith("line 12: x = s.loc[keys]") and "KeyError" in brief


def test_a_loop_over_rows_is_refused_before_it_runs(no_history):
    from agent.execution import check_loops

    looping = """
def build(spark, sources, base):
    s = sources["spends"]
    out = base[["id"]].copy()
    values = []
    for _, row in base.iterrows():
        values.append(s[s["id"] == row["id"]]["amount"].sum())
    out["{name}"] = values
    return out
"""
    session = _session(no_history, "spend", params=RunParams(K=2, min_gini_gain=-1.0))
    assert propose_linkage(session, "spends", LINK, "event_dt")["ok"]
    refused = screen_feature(session, "spend_loop", "d", "L2", looping.format(name="spend_loop"))
    assert not refused["ok"] and "iterates over rows" in refused["error"] and "line 6" in refused["error"]
    assert session.attempts == 0                                    # nothing spent
    # Groups and row-wise apply are loops too; a loop over a few fixed windows is not.
    assert check_loops("for _id, g in s.groupby('id'):\n    pass")
    assert check_loops("base['f'] = base.apply(lambda r: r['a'] > r['b'], axis=1)")
    assert check_loops("vals = [x * 2 for x in s['amount']]")
    assert check_loops("for i in range(len(base)):\n    pass")
    assert check_loops("for days in (30, 90, 180):\n    pass") is None
    assert check_loops("for c in ['a', 'b']:\n    pass") is None
    assert check_loops("# for _, r in base.iterrows():\nx = 1") is None      # a comment
    # The vectorised feature is screened as usual.
    assert screen_feature(session, "spend_90d", "90-day spend", "L2",
                          WINDOW.format(days=90, name="spend_90d"))["intent"]


def test_a_linkage_header_keeps_column_names_with_spaces():
    from agent.aggregates import linkage_rule, linkage_time_column
    from agent.extracts import linkage_key

    header = ("# linkage for payment: time_column=Payment Date, rule=inclusive, key=grms_cid,Acct No\n"
              "# engine: pandas\ndef link(base_ids, table): ...\n")
    assert linkage_time_column(header) == "Payment Date"
    assert linkage_rule(header) == "inclusive"
    assert linkage_key(header) == ["grms_cid", "Acct No"]
    assert linkage_key("table.merge(ids, on='Acct No')") == ["Acct No"]


# A source shaped like the real payments extract: its own key name, column names with
# spaces, dates as text, a column the sample describes that the data lacks.
CARD_LINK = '''
def link(base_ids, source):
    ids = base_ids.copy()
    parts = ids["id"].str.split("_")
    ids["cust_id_new"] = parts.str[0]
    ids["as_of"] = pd.to_datetime(parts.str[1], format="%Y%m%d")
    src = source.rename(columns={"grms_cid": "cust_id_new"})
    out = ids.merge(src[["cust_id_new", "Payment Date", "Payment Amount", "Return Flag"]],
                    on="cust_id_new")
    out["Payment Date"] = pd.to_datetime(out["Payment Date"])
    return out[out["Payment Date"] < out["as_of"]]
'''
CARD_LINK_KEEPS_KEY = CARD_LINK.replace(
    'src = source.rename(columns={"grms_cid": "cust_id_new"})',
    'src = source.assign(cust_id_new=source["grms_cid"])').replace(
    'src[["cust_id_new", ', 'src[["cust_id_new", "grms_cid", ')
CARD_BY_MONTH = '''
def aggregate(spark, raw):
    r = raw[["grms_cid", "period_end", "Payment Amount", "Return Flag"]]
    return (r.groupby(["grms_cid", "period_end"], as_index=False)
             .agg(paid=("Payment Amount", "sum"), returned=("Return Flag", "sum")))
'''


def test_a_source_with_its_own_names_is_learned_from_the_data_and_settled_by_feedback(tmp_path):
    import pandas as pd

    from agent.composer.sections import columns as columns_section
    from agent.tools.aggregate import define_aggregate

    root = generate(tmp_path / "data", n_customers=300, seed=2)
    extra = root / "additional_data"
    pay = pd.read_parquet(extra / "payments.parquet")
    card = pd.DataFrame({"grms_cid": pay["customer_id"].astype(str),
                         "Card Number": "3798" + pay["customer_id"].astype(str),
                         "Payment Date": pay["event_dt"].dt.strftime("%Y-%m-%d"),
                         "Payment Amount": pay["amount"], "Return Flag": pay["returned"]})
    card.to_parquet(extra / "card_payments.parquet", index=False)
    described = {c: [f"{c} as the extract describes it", []] for c in card.columns}
    described["Return Reason"] = ["Why the payment was returned", []]
    (extra / "card_payments_data_sample.json").write_text(json.dumps(described))
    ws = _workspace_at(root)
    ws.cfg.agent.run_dir = str(tmp_path / "runs")
    session = _session(ws, "payments", approver=AutoApprover(), params=RunParams(K=3))

    # The key: the code joins on a column the linkage makes, so it cannot be read
    # from it - the agent is asked, before anything runs.
    asked = propose_linkage(session, "card_payments", CARD_LINK, "Payment Date")
    assert not asked["ok"] and "key=" in asked["error"] and "'grms_cid'" in asked["error"]
    # Named, but link() renames it away: it must come back under its own name.
    renamed = propose_linkage(session, "card_payments", CARD_LINK, "Payment Date", key="grms_cid")
    assert not renamed["ok"] and "under its own name" in renamed["error"]
    assert "not a column of" in propose_linkage(
        session, "card_payments", CARD_LINK_KEEPS_KEY, "Payment Date", key="Acct No")["error"]
    linked = propose_linkage(session, "card_payments", CARD_LINK_KEEPS_KEY, "Payment Date",
                             key="grms_cid")
    assert linked["ok"], linked
    info = ws.linkage_info("card_payments")
    assert info["key"] == ["grms_cid"] and info["time_column"] == "Payment Date"
    assert "Card Number" in info["source_columns"] and "cust_id_new" in info["linked_columns"]

    # The prompt shows the data as it is: what link() returns, the raw view an
    # aggregate reads, and what the sample describes that the data lacks.
    text = columns_section(session)
    assert "`cust_id_new` - made by the linkage" in text
    assert "join key ['grms_cid'], time column `Payment Date`" in text
    assert "also has ['Card Number']" in text
    assert "described in the sample but not in the data: ['Return Reason']" in text

    # An aggregate over names with spaces, keyed by the recorded key.
    made = define_aggregate(session, "payments_by_month", "card_payments", "month",
                            "monthly payments and returns", CARD_BY_MONTH)
    assert made["ok"], made
    assert session.aggregates["payments_by_month"]["key"] == ["grms_cid"]
    # A column the source does not have comes back with the ones it does.
    wrong = define_aggregate(session, "payments_by_week", "card_payments", "week", "d",
                             CARD_BY_MONTH.replace("Return Flag", "Return Flg"))
    assert not wrong["ok"] and "not a column" in wrong["error"]
    assert "'Return Flag'" in wrong["error"]
    assert "is not a column of the raw 'card_payments'" in define_aggregate(
        session, "payments_by_week", "card_payments", "week", "d", CARD_BY_MONTH,
        key="cust_id_new")["error"]


def test_a_linkage_record_follows_its_code(workspace, tmp_path):
    # A linkage from before records were kept, or replaced by hand: its record is
    # made again from the code, its key kept only when the source has it.
    path = workspace.linkage_path("balances")
    path.parent.mkdir(parents=True, exist_ok=True)
    had = path.read_text() if path.exists() else None
    try:
        path.write_text("# linkage for balances: time_column=Statement Date, rule=inclusive, "
                        "key=customer_id,Acct No\n# engine: pandas\n" + LINK)
        info = workspace.linkage_info("balances")
        assert info["time_column"] == "Statement Date" and info["rule"] == "inclusive"
        assert info["key"] == ["customer_id"]               # 'Acct No' is not in the data
        path.write_text(LINK.replace("customer_id", "cust"))
        assert workspace.linkage_info("balances")["key"] == []
    finally:
        if had is None:
            path.unlink()
            path.with_suffix(".json").unlink(missing_ok=True)
        else:
            path.write_text(had)


def test_a_feature_whose_source_was_renamed_since_its_run_is_refused_by_name(no_history):
    workspace = no_history
    from agent.evaluate import Evaluation, feature_pool

    run = _session(workspace, "payments vs spend", params=RunParams(K=1))
    for source in ("payments", "spends"):
        assert propose_linkage(run, source, LINK, "event_dt")["ok"]
    assert screen_feature(run, "pay_to_spend_90d", "d", "L2", PAY_TO_SPEND)["verified"]
    key = f"{run.run_id}:pay_to_spend_90d"

    # The data folder names it `payment` now; the run recorded `payments`.
    folder = workspace.extra_dir
    for path in folder.glob("payments*"):
        path.rename(folder / path.name.replace("payments", "payment"))
    entry = next(f for f in feature_pool(workspace) if f["key"] == key)
    assert entry["missing_source"] == ["payments"]
    with pytest.raises(ValueError, match=r"'payments'.*renamed or removed.*'payment'"):
        Evaluation(workspace, [key], {})


CSV_LINK = '''
def link(base_ids, source):
    ids = base_ids.copy()
    parts = ids["id"].str.split("_")
    ids["cust"] = parts.str[0]
    ids["as_of"] = pd.to_datetime(parts.str[1], format="%Y%m%d")
    src = source.assign(cust=source["grms_cid"].astype(str))
    out = ids.merge(src, on="cust")
    out["Payment Date"] = pd.to_datetime(out["Payment Date"])
    return out[out["Payment Date"] < out["as_of"]]
'''
CSV_PAID = '''
def build(spark, sources, base):
    s = sources["card_payments"]
    out = base[["id"]].copy()
    out["{name}"] = out["id"].map(s.groupby("id")["Payment Amount"].sum())
    return out
'''


def test_a_csv_sources_cut_gives_later_runs_the_values_the_source_gave(tmp_path, monkeypatch):
    # A key read as int in most batches and as float in the one with a missing
    # value, and a linkage that matches it as text: the run after the cut builds
    # the very same values from it.
    import pandas as pd

    import agent.tools.linkage as linkage

    root = generate(tmp_path / "data", n_customers=300, seed=2)
    extra = root / "additional_data"
    pay = pd.read_parquet(extra / "payments.parquet")
    card = pd.DataFrame({"grms_cid": pay["customer_id"].astype(int),
                         "Payment Date": pay["event_dt"].dt.strftime("%Y-%m-%d"),
                         "Payment Amount": pay["amount"]})
    card = card.astype({"grms_cid": object})
    card.loc[len(card) - 5, "grms_cid"] = None                # in the last batch only
    card.to_csv(extra / "card_payments.csv", index=False)
    (extra / "card_payments_data_sample.json").write_text(
        json.dumps({c: [c, []] for c in card.columns}))
    ws = _workspace_at(root)
    ws.cfg.agent.run_dir = str(tmp_path / "runs")
    monkeypatch.setenv("AUTOFE_BATCH_ROWS", str(len(card) // 4))
    monkeypatch.setattr(linkage, "CUT_MAX_SHARE", 1.0)

    first = _session(ws, "payments", params=RunParams(K=2, min_gini_gain=-1.0))
    assert propose_linkage(first, "card_payments", CSV_LINK, "Payment Date", key="grms_cid")["ok"]
    screened = screen_feature(first, "paid_all", "all payments before as_of", "L2",
                              CSV_PAID.format(name="paid_all"))
    assert screened["coverage"] > 0.5, screened

    # The next run reads the cut - and builds the very same values from it.
    second = _session(ws, "payments again", params=RunParams(K=2, min_gini_gain=-1.0))
    cut = second.build_paths()["card_payments"]
    assert "extracts" in cut
    assert linkage.ensure_linked(second, "card_payments") is None
    again = screen_feature(second, "paid_again", "all payments before as_of", "L2",
                           CSV_PAID.format(name="paid_again"))
    assert not again["ok"] and "paid_all" in again["error"], again


def test_an_empty_feature_is_not_scored_and_says_why(no_history):
    session = _session(no_history, "spend", params=RunParams(K=2, min_gini_gain=-1.0))
    assert propose_linkage(session, "spends", LINK, "event_dt")["ok"]
    empty = WINDOW.format(days=90, name="never").replace(
        'recent = s[s["event_dt"] >= s["as_of"] - pd.Timedelta(days=90)]',
        'recent = s[s["event_dt"] > s["as_of"]]').replace(".fillna(0.0)", "")
    out = screen_feature(session, "never", "spend after as_of", "L2", empty)
    assert not out["verified"] and out["gini_gain"] is None and out["coverage"] == 0
    assert out["reason"].startswith("no screen row has a value") and "spends" in out["reason"]


def _case(title, pattern):
    """A case page's body: its key points, findings and patterns."""
    return (f"# {title}\n\n## Key points\n\nThe case in brief.\n\n## Findings\n\nWhat was "
            f"reviewed.\n\n## Patterns\n\n* **{pattern}** - how it shows in the domain.")


def _wiki(root):
    """A small wiki: a home domain with a case, and another domain with one."""
    def page(path, title, summary, body):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(f"---\ntitle: {title}\nsummary: {summary}\n---\n# {title}\n\n{body}\n")

    page("domains/credit_risk/cards/index.md", "Credit and risk", "Why customers stop paying.",
         "See [[bust_out]] and [[fraud]] and [[nowhere]].")
    page("domains/credit_risk/cards/bust_out.md", "Credit bust-out", "Draw the line, then leave.",
         "Spend bursts after a line increase.")
    page("domains/credit_risk/cards/cases/one.md", "Burst after a line increase", "A case.",
         "Spend reached the limit after the line increase.")
    page("domains/fraud/index.md", "Fraud", "Who takes what is not theirs.", "Account takeover.")
    page("domains/fraud/takeover/cases/summary.md", "What fraud cases teach", "Patterns.", "Takeover then spend.")
    page("domains/fraud/takeover/cases/takeover.md", "A takeover", "A case.", "Password reset, then spend.")
    page("experiments/other_model/notes.md", "Notes", "Another model's.", "spend")
    (root / "raw").mkdir()
    (root / "raw" / "dropped.md").write_text("# not a page yet\n\nspend")


def test_the_wiki_opens_the_home_domain_and_only_the_summary_of_other_domains_cases(tmp_path):
    from agent.wiki import Access, brief_index, index, read, search

    _wiki(tmp_path)
    home = Access(home="credit_risk/cards", model="this_model")
    assert read("domains/credit_risk/cards/cases/one", home, tmp_path)["ok"]
    closed = read("domains/fraud/takeover/cases/takeover", home, tmp_path)
    assert not closed["ok"] and "domains/fraud/takeover/cases/summary" in closed["error"]
    assert read("domains/fraud/takeover/cases/summary", home, tmp_path)["ok"]
    assert read("domains/fraud/takeover/cases/takeover", Access("credit_risk/cards", "m", "open"), tmp_path)["ok"]
    assert not read("experiments/other_model/notes", home, tmp_path)["ok"]
    # Search ranks what the model may read, by its words; raw files are not pages.
    found = search("spend line increase", home, root=tmp_path)["results"]
    pages = [r["page"] for r in found]
    assert pages[0] in ("domains/credit_risk/cards/cases/one", "domains/credit_risk/cards/bust_out")
    assert "domains/fraud/takeover/cases/takeover" not in pages and not any("raw" in p for p in pages)
    assert "experiments/other_model/notes" not in pages
    assert [r["page"] for r in search("takeover", home, kind="cases_summary", root=tmp_path)["results"]] \
        == ["domains/fraud/takeover/cases/summary"]
    # A page's links resolve by id, by a domain's name or by a unique page name.
    links = read("credit_risk/cards", home, tmp_path)["links"]
    assert [l["page"] for l in links] == ["domains/credit_risk/cards/bust_out", "domains/fraud/index", None]
    assert "domains/fraud/takeover/cases/takeover" not in brief_index(home, tmp_path)
    assert {e["id"] for e in index(tmp_path)} >= {"domains/fraud/takeover/cases/takeover"}
    assert (tmp_path / "index.json").exists()


def test_the_ideas_stage_reads_the_engines_from_the_wiki_and_ideas_carry_a_plain_title(no_history):
    from agent.engines import ENGINES, engine_guide
    from agent.tools.ideas import record_ideas

    assert ENGINES == ("mechanism", "contrastive", "analogy", "morphological", "others")
    assert engine_guide("mechanism")["ok"]
    session = _session(no_history, "x")
    idea = {"name": "minsky_stage_shift", "engine": "mechanism", "lens": "trend", "level": "L1",
            "description": "d", "measures": ["first way to measure it", "second way to measure it"],
            "data": "base"}
    untitled = record_ideas(session, [idea])
    assert not untitled["ok"] and "title in plain words" in untitled["error"]
    long = record_ideas(session, [{**idea, "title": "one two three four five six seven eight nine",
                                   "summary": "s"}])
    assert not long["ok"] and "up to 8 words" in long["error"]


def test_a_short_link_prefers_the_page_of_its_own_domain(tmp_path):
    from agent.wiki import Access, read

    _wiki(tmp_path)
    (tmp_path / "domains/fraud/bust_out.md").write_text("# Fraud's bust-out\n\nSee [[bust_out]].")
    (tmp_path / "domains/fraud/index.md").write_text("# Fraud\n\n[[bust_out]] [[one]] [[credit_risk/cards/bust_out]]")
    links = read("fraud", Access("credit_risk/cards"), tmp_path)["links"]
    assert [l["page"] for l in links] == ["domains/fraud/bust_out", "domains/credit_risk/cards/cases/one",
                                          "domains/credit_risk/cards/bust_out"]
    home = read("credit_risk/cards", Access("credit_risk/cards"), tmp_path)["links"]
    assert home[0]["page"] == "domains/credit_risk/cards/bust_out"


def test_the_wiki_is_its_own_repository_made_from_the_seed_with_the_engines(tmp_path):
    from agent.wiki import SEED_DIR, ensure_wiki, git

    _wiki(tmp_path)
    ensure_wiki(tmp_path)
    assert "Seed the wiki" in git(tmp_path, "log", "--format=%s")
    assert (tmp_path / "cognitive" / "mechanism.md").read_text() == (SEED_DIR / "cognitive" / "mechanism.md").read_text()
    assert (tmp_path / "domains/credit_risk/cards/index.md").exists()          # pages already there kept
    (tmp_path / "cognitive" / "mechanism.md").write_text("an older engine")
    git(tmp_path, "commit", "-qam", "an older engine")
    ensure_wiki(tmp_path)                                                # the engines follow the code
    assert "Update from the seed" in git(tmp_path, "log", "-1", "--format=%s")
    assert (tmp_path / "cognitive" / "mechanism.md").read_text() == (SEED_DIR / "cognitive" / "mechanism.md").read_text()
    assert git(tmp_path, "status", "--porcelain") == ""


def test_the_keeper_adds_changes_and_deletes_parts_of_pages(tmp_path):
    from agent.wiki import ensure_wiki, pages, read, search, Access
    from agent.tools.wiki_tools import Keeper
    from agent.tools.wiki_tools import (add_to_page, change_in_page, create_page, delete_from_page,
                                         delete_page, finish, move_page, wiki_diff, wiki_history,
                                         wiki_restore, wiki_revert)
    from agent.tools.wiki_tools.kb import add_point

    _wiki(tmp_path)
    ensure_wiki(tmp_path)
    k = Keeper(tmp_path, "x.md")
    page = "domains/credit_risk/cards/bust_out"
    # A bullet is a knowledge point: added as one, with an id, and not twice.
    assert "add_point" in add_to_page(k, page, "* Cash advances repeated.", after="Spend bursts after a line increase.")["error"]
    added = add_point(k, page, "Cash advances repeated, week after week.", section="Signs")
    assert added["ok"] and added["point"] == "kp-0001"
    assert "says this already" in add_point(k, page, "Cash advances repeated week after week")["error"]
    assert "## Signs\n\n- [kp-0001] Cash advances repeated" in (tmp_path / f"{page}.md").read_text()
    assert "points change only" in delete_from_page(k, page, "- [kp-0001] Cash advances repeated, week after week.\n")["error"]
    assert add_to_page(k, page, "Prose stays text.", after="Spend bursts after a line increase.")["ok"]
    assert change_in_page(k, page, "summary: Draw the line, then leave.", "summary: Draw it out, then go.")["ok"]
    assert delete_from_page(k, page, "Spend bursts after a line increase.\n")["ok"]
    text = (tmp_path / f"{page}.md").read_text()
    assert "Cash advances repeated" in text and "Spend bursts after" not in text
    assert pages(tmp_path)[page].summary == "Draw it out, then go."
    assert "not in" in change_in_page(k, page, "no such passage", "x")["error"]
    assert "lose its title" in delete_from_page(k, page, "title: Credit bust-out\n")["error"]
    # Not the keeper's to write: the cases summary, the engines, anything outside domains.
    assert "made from the subdomain's cases" in add_to_page(k, "domains/fraud/takeover/cases/summary", "x")["error"]
    assert "not a domain page" in create_page(k, "cognitive/new", "t", "s", "# t")["error"]
    # A case page is named by its case id - searchable, and linked by it.
    assert "named by its case id" in create_page(k, "domains/credit_risk/cards/cases/two cases", "Two", "s", "# Two")["error"]
    # It has its key points, findings and patterns - the patterns as named bullets.
    no_sections = create_page(k, "domains/credit_risk/cards/cases/C-2231", "Two", "A case.", "# Two\n\nCash daily.")
    assert "three sections" in no_sections["error"] and "## Key points" in no_sections["error"]
    prose = _case("Two", "x").replace("* **x** - how it shows in the domain.", "Cash daily.")
    assert "as bullets" in create_page(k, "domains/credit_risk/cards/cases/C-2231", "Two", "A case.", prose)["error"]
    assert create_page(k, "domains/credit_risk/cards/cases/C-2231", "Two", "A case.", _case("Two", "Cash every day"))["ok"]
    assert "three sections" in delete_from_page(k, "domains/credit_risk/cards/cases/C-2231", "## Findings\n")["error"]
    assert pages(tmp_path)["domains/credit_risk/cards/cases/C-2231"].case_id == "C-2231"
    assert search("C-2231", Access("credit_risk/cards"), root=tmp_path)["results"][0]["page"] == "domains/credit_risk/cards/cases/C-2231"
    assert read("C-2231", Access("credit_risk/cards"), tmp_path)["case_id"] == "C-2231"
    gone = delete_page(k, page, "folded into another page")
    assert gone["ok"] and gone["linked_from"] == ["domains/credit_risk/cards/index"]
    assert "indexes pages" in delete_page(k, "domains/credit_risk/cards/index", "x")["error"]
    assert [e["op"] for e in k.edits] == ["point_added", "added", "changed", "deleted", "created", "removed"]


def test_a_long_page_is_split_by_moving_its_points_with_their_ids_and_counts(tmp_path, monkeypatch):
    from agent.points import count, points
    from agent.tools.wiki_tools import Keeper, create_page, kb, move_points, wiki_read
    from agent.tools.wiki_tools.kb import add_point
    from agent.wiki import ensure_wiki

    _wiki(tmp_path)
    ensure_wiki(tmp_path)
    k = Keeper(tmp_path, "x.md")
    page = "domains/credit_risk/cards/bust_out"
    texts = ["Cash advances repeated, week after week.", "Payments from a new bank account.",
             "Spend moves to resellable merchants."]
    ids = [add_point(k, page, t, section="Signs")["point"] for t in texts]
    count(tmp_path, {ids[0]: (2, 1)})
    # Past the limit, a read and an add say the page is long - and how to split it.
    monkeypatch.setattr(kb, "LONG_POINTS", 2)
    assert "is long (3 points" in wiki_read(k, page)["long"] and "move_points" in wiki_read(k, page)["long"]
    assert "long" not in wiki_read(k, "domains/credit_risk/cards/index")
    # Split: a subpage, and the points moved to it as they are - ids, texts, counts.
    sub = "domains/credit_risk/cards/cash_signals"
    assert create_page(k, sub, "Cash signals", "Cash drawn and moved before a bust-out.",
                       "# Cash signals\n\nHow the cash moves.")["ok"]
    moved = move_points(k, ids[:2], sub, section="Signs")
    assert moved["ok"] and moved["moved"] == ids[:2]
    now = points(tmp_path)
    assert now[ids[0]].page == sub and (now[ids[0]].helpful, now[ids[0]].harmful) == (2, 1)
    assert now[ids[0]].text == texts[0] and now[ids[2]].page == page
    assert ids[0] not in (tmp_path / f"{page}.md").read_text()
    assert [e["op"] for e in k.edits[-2:]] == ["points_moved", "points_moved"]
    # Not onto an index, not where it is already, not beside a point that says it.
    assert "index" in move_points(k, [ids[2]], "domains/credit_risk/cards/index")["error"]
    assert f"on {sub} already" in move_points(k, [ids[0]], sub)["error"]
    other = "domains/fraud/takeover/signals"
    assert create_page(k, other, "Takeover signals", "s", "# Takeover signals\n\n## Signs\n\n"
                                                          "- Payments from a new bank account, days after.")["ok"]
    twin = next(p.id for p in points(tmp_path).values() if p.page == other)
    refused = move_points(k, [twin], page)
    assert refused["like"] == ids[1] and "merge_points them instead" in refused["error"]
    assert points(tmp_path)[twin].page == other                         # refused: nothing moved


# A consolidation that finds nothing to fold in: these tests are about the raw files.
_NO_TOPICS = lambda keeper, prompt: None  # noqa: E731


def test_each_raw_file_is_one_commit_and_the_keeper_restores_and_reverts_from_history(tmp_path):
    from agent.wiki import git, pages
    from agent.wiki_ingest import CasesSummary, ingest, pending
    from agent.tools.wiki_tools import (add_to_page, change_in_page, create_page, delete_from_page,
                                         delete_page, finish, move_page, wiki_diff, wiki_history,
                                         wiki_restore, wiki_revert)

    _wiki(tmp_path)
    (tmp_path / "raw" / "dropped.md").write_text("# Cash advances\n\nCustomer C77 drew cash daily before a bust-out.")
    prompts, summarised = [], []

    def first(keeper, prompt):
        prompts.append(prompt)
        create_page(keeper, "domains/credit_risk/cards/cash_extraction", "Cash extraction",
                           "Cash drawn out before a stop.", "# Cash extraction\n\nSee [[bust_out]].")
        add_to_page(keeper, "domains/credit_risk/cards/index", "* [[cash_extraction]] - cash drawn out")
        create_page(keeper, "domains/credit_risk/cards/cases/C77", "Daily cash", "A case.",
                    _case("Daily cash", "Cash every day"))
        finish(keeper, "Add cash extraction and its case")

    def summarise(domain, current, cases):
        summarised.append((domain, current))
        return CasesSummary(summary="Bursts then a stop.", body="# What the cases teach\n\n* bursts")

    done = ingest(None, tmp_path, first, summarise, _NO_TOPICS)
    assert "domains/credit_risk/cards/bust_out" in prompts[0] and "drew cash daily" in prompts[0]
    assert done[0]["commit"] and summarised == [("credit_risk/cards", "(none yet)")]
    assert git(tmp_path, "log", "-1", "--format=%s").strip() == "Add cash extraction and its case"
    assert git(tmp_path, "status", "--porcelain") == "" and pending(tmp_path) == []
    summary = pages(tmp_path)["domains/credit_risk/cards/cases/summary"]
    assert "C77" not in summary.body and "Drawn from 2 cases of [[credit_risk/cards]]." in summary.body
    assert "created `domains/credit_risk/cards/cash_extraction`" in (tmp_path / "log.md").read_text()
    commit = done[0]["commit"]
    # A later file says the earlier one was wrong: the keeper reads the history and undoes it.
    (tmp_path / "raw" / "correction.md").write_text("The cash notes were about another product - drop them.")

    def second(keeper, prompt):
        history = wiki_history(keeper, "domains/credit_risk/cards/cash_extraction")["commits"]
        assert history[0].startswith(commit)
        assert "Cash extraction" in wiki_diff(keeper, commit, "domains/credit_risk/cards/cash_extraction")["diff"]
        assert wiki_revert(keeper, commit)["ok"]
        finish(keeper, "Undo the cash notes: another product")

    ingest(None, tmp_path, second, summarise, _NO_TOPICS)
    wiki = pages(tmp_path)
    assert "domains/credit_risk/cards/cash_extraction" not in wiki and "domains/credit_risk/cards/cases/C77" not in wiki
    assert "domains/credit_risk/cards/cases/summary" in wiki                    # its other case stays
    assert (tmp_path / "raw" / "dropped.md").exists()                     # raw files are not undone
    # And a page can be put back as of any commit.
    (tmp_path / "raw" / "again.md").write_text("Bring the cash page back.")
    ingest(None, tmp_path, lambda k, p: (wiki_restore(k, "domains/credit_risk/cards/cash_extraction", commit),
                                         finish(k, "Restore the cash page")), summarise,
           _NO_TOPICS)
    assert "domains/credit_risk/cards/cash_extraction" in pages(tmp_path)
    assert len(git(tmp_path, "log", "--format=%h").split()) == 4         # seed + three files


def test_a_failed_ingest_keeps_no_edits_and_hand_edits_are_committed_as_such(tmp_path):
    from agent.wiki import ensure_wiki, git
    from agent.wiki_ingest import ingest, pending
    from agent.tools.wiki_tools import (add_to_page, change_in_page, create_page, delete_from_page,
                                         delete_page, finish, move_page, wiki_diff, wiki_history,
                                         wiki_restore, wiki_revert)

    _wiki(tmp_path)
    ensure_wiki(tmp_path)
    (tmp_path / "domains/credit_risk/cards/bust_out.md").write_text("# Edited by hand\n\nx")

    def broken(keeper, prompt):
        create_page(keeper, "domains/credit_risk/cards/half", "Half", "s", "# Half")
        raise RuntimeError("model down")

    done = ingest(None, tmp_path, broken, None, _NO_TOPICS)
    log = git(tmp_path, "log", "--format=%s").splitlines()
    assert log[:2] == ["Could not ingest raw/dropped.md", "Edits by hand outside raw/ - kept as they were made"]
    assert "model down" in done[0]["error"] and not (tmp_path / "domains/credit_risk/cards/half.md").exists()
    assert pending(tmp_path) == []                                       # until the file changes
    (tmp_path / "raw" / "dropped.md").write_text("# changed\n\nspend")
    assert ingest(None, tmp_path, lambda k, p: finish(k, "nothing new"), None, _NO_TOPICS)[0]["edits"] == []


def test_a_case_is_on_one_page_and_moves_to_its_domain_with_its_links(tmp_path):
    from agent.wiki import pages
    from agent.wiki_ingest import CasesSummary, ingest
    from agent.tools.wiki_tools import (add_to_page, change_in_page, create_page, delete_from_page,
                                         delete_page, finish, move_page, wiki_diff, wiki_history,
                                         wiki_restore, wiki_revert)

    _wiki(tmp_path)
    (tmp_path / "domains/fraud/takeover/cases/summary.md").write_text(
        "---\ntitle: What fraud cases teach\nsummary: x\n---\n# What fraud cases teach\n\n"
        "* an old point\n\nDrawn from 1 case of [[fraud]].\n")
    seen, out = [], {}

    def summarise(domain, current, cases):
        seen.append((domain, current))
        return CasesSummary(summary="s", body=f"# What the {domain} cases teach\n\n* kept")

    def first(k, prompt):
        assert create_page(k, "domains/fraud/takeover/cases/CR-1", "A takeover?", "A case.",
                           _case("A takeover?", "Reset then spend"))["ok"]
        add_to_page(k, "domains/fraud/index", "See [[CR-1]] and [[fraud/takeover/cases/CR-1]].")
        out["twice"] = create_page(k, "domains/credit_risk/cards/cases/cr-1", "B", "A case.", "# B")
        finish(k, "a fraud case")

    ingest(None, tmp_path, first, summarise, _NO_TOPICS)
    assert "its page already: domains/fraud/takeover/cases/CR-1" in out["twice"]["error"]
    # The current summary is what an update starts from.
    assert seen == [("fraud/takeover", "# What fraud cases teach\n\n* an old point")]
    (tmp_path / "raw" / "later.md").write_text("CR-1 was a bust-out.")

    def second(k, prompt):
        out["wrong"] = move_page(k, "domains/fraud/takeover/cases/CR-1", "domains/credit_risk/cards/cr_1")
        out["moved"] = move_page(k, "domains/fraud/takeover/cases/CR-1", "domains/credit_risk/cards/cases/CR-1")
        finish(k, "CR-1 is a bust-out: moved to credit_risk")

    seen.clear()
    ingest(None, tmp_path, second, summarise, _NO_TOPICS)
    assert "only a case" in out["wrong"]["error"]
    assert out["moved"]["ok"] and "domains/fraud/index" in out["moved"]["relinked"]
    assert (tmp_path / "domains/fraud/index.md").read_text().count("[[credit_risk/cards/cases/CR-1]]") == 2
    assert sorted(d for d, _ in seen) == ["credit_risk/cards", "fraud/takeover"]       # both domains' cases changed
    assert "Drawn from 2 cases" in pages(tmp_path)["domains/credit_risk/cards/cases/summary"].body
    assert "Drawn from 1 case " in pages(tmp_path)["domains/fraud/takeover/cases/summary"].body   # its takeover


def test_the_keepers_tools_are_bound_to_one_keeper_for_the_sdk(tmp_path):
    import asyncio
    import json

    from agent.tools.wiki_tools import TOOLS, Keeper, for_keeper

    _wiki(tmp_path)
    keeper = Keeper(tmp_path, "x.md")
    tools = for_keeper(keeper)
    assert [t.name for t in tools] == list(TOOLS)
    read = next(t for t in tools if t.name == "wiki_read")
    out = json.loads(asyncio.run(read.on_invoke_tool(None, json.dumps({"page": "credit_risk/cards"}))))
    assert out["ok"] and out["page"] == "domains/credit_risk/cards/index"


def test_an_auto_discovery_draws_the_subdomains_cases_by_mode(no_history, tmp_path, monkeypatch):
    from agent import themes, wiki
    from agent.modes import NO_MODEL

    root = tmp_path / "wiki"
    for pid, pattern in [("credit_risk/cards/cases/CR-7", "Minimum pay slide"),
                         ("credit_risk/loans/cases/L-1", "Refinance loop")]:
        path = root / "domains" / f"{pid}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("---\ntitle: A case\nsummary: s\n---\n" + _case("A case", pattern) + "\n")
    (root / "domains/credit_risk/cards/cases/summary.md").write_text(
        "---\ntitle: What the cases teach\nsummary: s\n---\n# What the cases teach\n\n"
        "* **Scores lagged spend.** Spikes came without a change in score.\n"
        "* Concentration went under-read. Spend clustered at one merchant.\n")
    monkeypatch.setattr(wiki, "WIKI_DIR", root)
    monkeypatch.setattr(no_history.cfg.agent.wiki, "domain", "credit_risk/cards")
    monkeypatch.setattr(no_history.cfg.agent.wiki, "case_domain", "credit_risk/cards")
    themes.save(no_history, ["payment counts", "minimum pay slide"])
    # With the model: what the cases teach together, then the cases' patterns - and, the
    # cases being few, the made themes too (the one already there said once).
    pool = themes.pool(no_history)
    assert [t["theme"] for t in pool["themes"]] == ["Scores lagged spend", "Concentration went under-read",
                                                    "Minimum pay slide", "payment counts"]
    assert pool["themes"][0]["page"] == "domains/credit_risk/cards/cases/summary"
    assert pool["examples"] == ["payment counts", "minimum pay slide"]     # the form's examples
    session = _session(no_history, themes.OPEN, explore=True, params=RunParams(K=2, levels=["L1"]))
    drawn = [themes.draw_theme(session)]
    for r in (1, 2):
        session.round = r
        drawn.append(themes.draw_theme(session))
    assert all(d.get("case") or d.get("page") for d in drawn)            # the wiki's before a made one
    assert any("read it in its page" in d["next"] for d in drawn if d.get("page"))
    session.round = 3
    assert themes.draw_theme(session)["theme"] == "payment counts"
    # With no model: the cases' patterns only, a case at random.
    monkeypatch.setattr(type(no_history), "mode", property(lambda self: NO_MODEL))
    assert [(t["theme"], t["case"]) for t in themes.pool(no_history)["themes"]] == \
        [("Minimum pay slide", "domains/credit_risk/cards/cases/CR-7")]


def test_a_run_drawn_from_chosen_cases_reads_them_and_not_the_areas_others(no_history, tmp_path,
                                                                           monkeypatch):
    from agent import themes, wiki
    from agent.agent import _cases_message

    root = tmp_path / "wiki"
    for pid, pattern in [("credit_risk/cards/cases/CR-7", "Minimum pay slide"),
                         ("credit_risk/cards/cases/CR-8", "Cash advance burst"),
                         ("credit_risk/cards/cases/CR-9", "Line increase then default"),
                         ("fraud/takeover/cases/F-2", "Takeover then spend")]:
        path = root / "domains" / f"{pid}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("---\ntitle: A case\nsummary: s\n---\n" + _case("A case", pattern) + "\n")
    (root / "domains/credit_risk/cards/cases/summary.md").write_text(
        "---\ntitle: What the cases teach\nsummary: s\n---\n# What the cases teach\n\nTogether.\n")
    (root / "domains/credit_risk/cards/cases/CR-0.md").write_text(
        "---\ntitle: No patterns\nsummary: s\n---\n# No patterns\n\n## Key points\n\nx\n")
    monkeypatch.setattr(wiki, "WIKI_DIR", root)
    monkeypatch.setattr(no_history.cfg.agent.wiki, "domain", "credit_risk/cards")
    # Unset, a run's cases come from the model's home (agent.wiki.case_domain).
    monkeypatch.setattr(no_history.cfg.agent.wiki, "case_domain", None)
    assert wiki.case_domain(no_history.cfg) == "credit_risk/cards"
    themes.save(no_history, ["payment counts"])
    # The form's list: cases with patterns, by area - the use case's area only.
    assert [c["case_id"] for c in themes.case_list()] == ["CR-7", "CR-8", "CR-9", "F-2"]
    assert [c["case_id"] for c in themes.case_list("credit_risk/cards")] == ["CR-7", "CR-8", "CR-9"]
    # Chosen ids are checked: known, of the use case's area, with patterns to draw.
    for bad, said in [(["CR-404"], "no case page"),
                      (["CR-7", "F-2"], "F-2 is not of credit_risk/cards"),
                      (["CR-0"], "no Patterns")]:
        with pytest.raises(ValueError, match=said):
            RunParams(cases=bad, levels=["L1"]).resolve(no_history)
    session = _session(no_history, "Cases: CR-7, CR-8 - look at cash", explore=True,
                       params=RunParams(K=2, levels=["L1"], cases=["cr-7", "CR-8"]))
    assert session.params.cases == ["CR-7", "CR-8"]
    # The area's other cases are held out; the chosen ones, the summary and other areas' rules stay.
    access = session.access()
    held = wiki.read("domains/credit_risk/cards/cases/CR-9", access, root)
    assert not held["ok"] and "held out" in held["error"]
    assert wiki.read("domains/credit_risk/cards/cases/CR-7", access, root)["ok"]
    assert wiki.read("domains/credit_risk/cards/cases/summary", access, root)["ok"]
    assert not wiki.read("domains/fraud/takeover/cases/F-2", access, root)["ok"]   # cross-domain, as ever
    assert "CR-9" not in wiki.brief_index(access, root)
    # Its themes are the chosen cases' patterns only - no made themes, no other case.
    assert {t["theme"] for t in themes.pool(no_history, session.params.cases)["themes"]} \
        == {"Minimum pay slide", "Cash advance burst"}
    drawn = {themes.draw_theme(session)["theme"]}
    session.round = 1
    drawn.add(themes.draw_theme(session)["theme"])
    session.round = 2
    assert drawn == {"Minimum pay slide", "Cash advance burst"}
    assert not themes.draw_theme(session)["ok"]                     # every pattern drawn: report
    message = _cases_message(session)
    assert "CR-7, CR-8, of credit_risk/cards" in message and "held out" in message
    assert "The analyst adds: look at cash" in message
    # Recorded with the run, and a run's chosen cases do not count as a theme explored.
    session.start()
    assert session.events[-1]["params"]["cases"] == ["CR-7", "CR-8"]
    assert "cases: cr-7, cr-8 - look at cash" not in themes.explored(no_history)


def test_a_run_drawn_from_all_the_subdomains_cases_takes_every_one(no_history, tmp_path, monkeypatch):
    from agent import themes, wiki
    from agent.agent import _cases_message
    from validation.config import AgentConfig

    root = tmp_path / "wiki"
    for pid, pattern in [("credit_risk/cards/cases/CR-7", "Minimum pay slide"),
                         ("credit_risk/cards/cases/CR-8", "Cash advance burst"),
                         ("credit_risk/loans/cases/L-1", "Refinance loop")]:
        path = root / "domains" / f"{pid}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("---\ntitle: A case\nsummary: s\n---\n" + _case("A case", pattern) + "\n")
    monkeypatch.setattr(wiki, "WIKI_DIR", root)
    monkeypatch.setattr(no_history.cfg.agent.wiki, "domain", "credit_risk/pot")
    monkeypatch.setattr(no_history.cfg.agent.wiki, "case_domain", "credit_risk/cards")
    # case_domain is one subdomain - a domain is refused when the config loads.
    with pytest.raises(ValueError, match="must be one subdomain"):
        AgentConfig(wiki={"case_domain": "credit_risk"})
    session = _session(no_history, "Cases of credit_risk/cards - look at cash", explore=True,
                       params=RunParams(K=2, levels=["L1"], case_area="credit_risk/cards/"))
    assert session.params.cases == ["CR-7", "CR-8"] and session.params.case_area == "credit_risk/cards"
    # Another subdomain, or ids of one: refused, saying why.
    with pytest.raises(ValueError, match="draws its runs from the cases of agent.wiki.case_domain"):
        RunParams(case_area="credit_risk/loans", levels=["L1"]).resolve(no_history)
    with pytest.raises(ValueError, match="L-1 is not of credit_risk/cards"):
        RunParams(cases=["CR-7", "L-1"], levels=["L1"]).resolve(no_history)
    # Every case of the subdomain is read - even with the home elsewhere; its themes are their patterns.
    access = session.access()
    assert wiki.read("domains/credit_risk/cards/cases/CR-8", access, root)["ok"]
    assert {t["theme"] for t in themes.pool(no_history, session.params.cases)["themes"]} \
        == {"Minimum pay slide", "Cash advance burst"}
    message = _cases_message(session)
    assert "reviewed cases of credit_risk/cards - all 2" in message and "held out" not in message
    assert "The analyst adds: look at cash" in message
    # Recorded with its ids, which a reopened run keeps - a case added since is not drawn in.
    session.start()
    assert session.events[-1]["params"]["case_area"] == "credit_risk/cards"
    again = RunParams(case_area="credit_risk/cards", cases=["CR-7"], levels=["L1"]).resolve(no_history)
    assert again.cases == ["CR-7"] and again.case_area == "credit_risk/cards"
    # No subdomain at all: no cases to draw.
    monkeypatch.setattr(no_history.cfg.agent.wiki, "case_domain", None)
    monkeypatch.setattr(no_history.cfg.agent.wiki, "domain", None)
    with pytest.raises(ValueError, match="no subdomain to draw reviewed cases from"):
        RunParams(cases=["CR-7"], levels=["L1"]).resolve(no_history)


def test_the_themes_read_what_the_wiki_knows(no_history, tmp_path, monkeypatch):
    from agent import themes, wiki

    root = tmp_path / "wiki"
    for pid, title, body in [
            ("credit_risk/cards/signals", "Signals", "- [kp-0001] (+2/-1) **Pay-rate cliff** - a sudden fall"),
            ("credit_risk/cards/cases/summary", "What the cases teach", "- Spend bursts came late."),
            ("fraud/takeover/contact", "Contact changes", "Details change before spend.")]:
        path = root / "domains" / f"{pid}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"---\ntitle: {title}\nsummary: {title} in short.\n---\n# {title}\n\n{body}\n")
    for i in range(3):
        path = root / "domains/credit_risk/cards/cases" / f"CR-{i}.md"
        path.write_text(f"---\ntitle: Case {i}\nsummary: s\n---\n" + _case(f"Case {i}", f"Pattern {i}") + "\n")
    monkeypatch.setattr(wiki, "WIKI_DIR", root)
    monkeypatch.setattr(no_history.cfg.agent.wiki, "domain", "credit_risk/cards")
    monkeypatch.setattr(no_history.cfg.agent.wiki, "case_domain", "credit_risk/cards")
    known = themes.wiki_digest(no_history)
    # The subdomain's pages with their points, without ids or counts; what its cases
    # teach; each case's key points and patterns, not its id; other areas in a line each.
    assert "* Pay-rate cliff - a sudden fall" in known and "kp-0001" not in known and "+2/-1" not in known
    assert "* Spend bursts came late." in known
    assert "Reviewed cases:\n" in known and "Pattern 0" in known and "Pattern 2" in known and "CR-1" not in known
    assert "Other areas, to borrow from:\n* Contact changes (fraud/takeover)" in known
    assert "What the wiki knows:" in themes.context_of(no_history)
    # More cases than fit: a sample - the same one while the cases stay the same.
    small = themes.wiki_digest(no_history, limit=500)
    assert "Reviewed cases (" in small and " of 3, at random):" in small
    assert small == themes.wiki_digest(no_history, limit=500)


def test_four_domains_with_subdomains_and_the_home_is_a_subdomain(tmp_path):
    from agent.tools.wiki_tools import Keeper, create_page, delete_page
    from agent.wiki import DOMAINS, Access, ensure_wiki, pages, read

    ensure_wiki(tmp_path)
    assert {p.id for p in pages(tmp_path).values() if p.kind == "domain"} \
        == {f"domains/{d}/index" for d in DOMAINS}                       # seeded
    k = Keeper(tmp_path, "x.md")
    assert "the domains are" in create_page(k, "domains/collections/index", "t", "s", "# t")["error"]
    assert create_page(k, "domains/credit_risk/cards/index", "Cards", "A use case.",
                       "# Cards\n\nSee [[bust_out]] and [[spend_shape]].")["ok"]
    assert create_page(k, "domains/credit_risk/cards/bust_out", "Bust-out", "s", "# Bust-out\n\nx")["ok"]
    assert create_page(k, "domains/credit_risk/spend_shape", "Spend shape",
                       "Across the domain.", "# Spend shape\n\nx")["ok"]           # a domain's own page
    assert create_page(k, "domains/credit_risk/loans/cases/L-1", "A case", "s", _case("A case", "p"))["ok"]
    assert create_page(k, "domains/credit_risk/cards/cases/C-1", "A case", "s", _case("A case", "q"))["ok"]
    wiki = pages(tmp_path)
    assert wiki["domains/credit_risk/cards/bust_out"].domain == "credit_risk/cards"
    assert wiki["domains/credit_risk/cards/index"].kind == "subdomain"
    # A subdomain's name links its index; a page name, its subdomain's page, then its domain's.
    home = Access("credit_risk/cards")
    assert read("cards", home, tmp_path)["page"] == "domains/credit_risk/cards/index"
    assert [l["page"] for l in read("cards", home, tmp_path)["links"]] \
        == ["domains/credit_risk/cards/bust_out", "domains/credit_risk/spend_shape"]
    # The home subdomain's cases are open; a sibling subdomain's are not, unless opened.
    assert read("C-1", home, tmp_path)["ok"] and not read("L-1", home, tmp_path)["ok"]
    assert read("L-1", Access("credit_risk"), tmp_path)["ok"]     # a domain holds its subdomains
    assert "indexes pages" in delete_page(k, "domains/credit_risk/index", "x")["error"]


def test_a_use_case_with_no_model_builds_on_the_cases_and_compares_them(tmp_path):
    """data.no_model: the cases' file is all the data - its rows are what features run
    on, each source is the cases' own history, nothing is screened, and Comparison's
    two groups are the file's own (its target: 1 a positive case, 0 a negative)."""
    import copy
    import shutil

    import pandas as pd

    from agent.analyses import enabled
    from agent.composer import compose
    from agent.evaluate import feature_pool
    from agent.preliminary import preliminary

    # Data of its own: other tests rename the shared workspace's sources.
    cfg = copy.deepcopy(_workspace_at(generate(tmp_path / "syn" / "data", n_customers=600, seed=3)).cfg)
    cfg.data.no_model = True
    cfg.agent.run_dir = str(tmp_path / "runs")
    cfg.discovery.additional_data.linkage_dir = str(tmp_path / "linkage")
    folder = tmp_path / "cases"
    shutil.copytree(cfg.discovery.additional_data.target_cases.dir, folder)
    # The cases' folder is all the data: each table beside its sample JSON - no
    # additional data folder.
    for sample in Path(cfg.discovery.additional_data.dir).glob("*_data_sample.json"):
        shutil.copy(sample, folder)
    cfg.discovery.additional_data.dir = None
    cfg.discovery.additional_data.target_cases.dir = str(folder)
    cfg.analyses = None                       # its own config's choice: none - what it may run
    assert [a.name for a in enabled(cfg)] == ["comparison"]           # only what needs no model

    def ready():
        ws = Workspace.from_config(cfg)
        session = _session(ws, "payments vs spend", params=RunParams(K=2))
        for source in ("payments", "spends"):
            linked = propose_linkage(session, source, LINK, "event_dt")
            assert linked["ok"], linked
        return ws, session

    ws, session = ready()
    cases = pd.read_csv(folder / "transactions.csv")
    assert len(ws.screen) == len(cases) and "customer_id" not in ws.base_features   # the case's id parts
    assert ws.sources()["payments"].data_path == folder / "payments.parquet"         # the cases' own table
    assert "transactions" not in ws.sources()                                        # the cases, not a table
    brief = compose(session)
    assert "## The cases" in brief and "No screen and no model" in brief and "Gini gain above" not in brief
    # Nothing screened: a script that runs and gives the cases values is verified.
    reply = screen_feature(session, "pay_to_spend_90d", "d", "L2", PAY_TO_SPEND)
    assert reply["verified"] and reply["gini_gain"] is None and reply["coverage"] == 1.0
    key = f"{session.run_id}:pay_to_spend_90d"
    assert key in {f["key"] for f in feature_pool(ws)}

    # No target in the file: the cases alone.
    alone = preliminary(ws, [key])
    assert alone["groups"] == {"positive": 24, "negative": 0} and alone["pairs"] == []
    assert any("no `default` column" in n for n in alone["notes"])
    assert alone["negatives"]["pay_to_spend_90d"]["n"] > 0              # normalised against the cases
    # A target in the file: its 1s against its 0s, as many of each.
    cases["default"] = (cases["customer_id"] % 2 == 0).astype(int)
    cases.to_csv(folder / "transactions.csv", index=False)
    ws, session = ready()
    both = preliminary(ws, [key])
    assert both["groups"] == {"positive": 12, "negative": 12} and len(both["pairs"]) == 12
    assert "customer_id" not in both["compare_choices"] and "utilization" in both["compare_choices"]


def test_the_brief_says_how_much_history_base_holds_and_an_empty_feature_names_the_slips():
    """A customer's earlier base rows are a history only as deep as base holds them;
    a rolling 6 over two rows is missing everywhere. The brief says the depth, read
    from the ids, and a feature with no value names the two usual slips."""
    from types import SimpleNamespace
    from agent.composer.sections import history_depth
    import numpy as np
    import pandas as pd
    from agent.tools.screen import _empty

    shallow = pd.DataFrame({"id": ["7_20240101_A", "7_20240201_A", "8_20240101_A"]})
    said = history_depth(SimpleNamespace(screen=shallow, id_col="id"))
    assert "1 to 2 as-of rows" in said and "read a source" in said
    deep = pd.DataFrame({"id": [f"7_2024{m:02d}01" for m in range(1, 13)]})
    assert "read a source" not in history_depth(SimpleNamespace(screen=deep, id_col="id"))
    assert history_depth(SimpleNamespace(screen=pd.DataFrame({"id": ["a", "b"]}), id_col="id")) == ""

    assert "map it by the id" in _empty([np.nan, np.nan], [], 2)
    assert "map it by the id" not in _empty([1.0, 1.0], [], 2)


def test_the_brief_says_how_much_history_each_linked_source_and_aggregate_holds(no_history):
    """Beside a linked source's columns and a monthly aggregate's, the brief says how
    many rows a screen id has and how far back before its as-of date they reach - read
    from the linked rows - so a window is not written longer than the data."""
    import re

    from agent.composer.sections import columns
    from agent.tools.aggregate import define_aggregate

    session = _session(no_history, "spend history", params=RunParams(K=3, sources=["spends"]))
    assert propose_linkage(session, "spends", LINK, "event_dt")["ok"]
    assert define_aggregate(session, "spends_by_month", "spends", "month",
                            "monthly spend", BY_MONTH, key="customer_id")["ok"]
    said = columns(session)
    found = re.findall(r"history per screen id: \d+% of ids have rows; those have \d+ to \d+ rows "
                       r"\(median \d+\), reaching back a median \d+ days", said)
    assert len(found) == 2, said
