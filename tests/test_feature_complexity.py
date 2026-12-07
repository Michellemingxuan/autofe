"""Construction complexity (agent.complexity): counts read from a feature's script."""

from agent.complexity import construction

BASE = ["credit_limit", "utilization", "revolving_bal", "bureau_score", "income_est"]


def test_l1_ratio_is_order_two_depth_zero():
    code = '''
def build(spark, sources, base):
    out = base[["id"]].copy()
    out["f"] = base["revolving_bal"] / base["credit_limit"]
    return out
'''
    c = construction(code, BASE, placing=["id"])
    assert c["inputs"] == 2 and c["input_columns"] == ["credit_limit", "revolving_bal"]
    assert c["operators"] == 1 and c["by_kind"]["arithmetic"] == 1
    assert c["depth"] == 0 and c["tables"] == 0 and c["time_windows"] == 0


def test_l1_conditional_and_missingness_count_by_kind():
    code = '''
def build(spark, sources, base):
    out = base[["id"]].copy()
    hi = (base["utilization"] > 0.8) & base["bureau_score"].isna()
    out["f"] = np.where(hi, np.log1p(base["income_est"]), 0.0)
    return out
'''
    c = construction(code, BASE, placing=["id"])
    assert c["inputs"] == 3
    k = c["by_kind"]
    assert k["logic"] == 3            # >, &, isna
    assert k["conditional"] == 1      # np.where
    assert k["transform"] == 1        # log1p
    assert c["depth"] == 0


def test_windowed_sum_on_a_source_is_depth_one_with_one_window():
    code = '''
def build(spark, sources, base):
    s = sources["spends"]
    recent = s[s["txn_date"] >= s["as_of"] - pd.Timedelta(days=90)]
    out = recent.groupby("id")["amount"].sum().rename("f").reset_index()
    out = base[["id"]].merge(out, on="id", how="left").fillna({"f": 0.0})
    return out
'''
    c = construction(code, [*BASE, "id", "as_of", "txn_date", "amount"], sources=["spends"],
                     placing=["id", "txn_date"])
    assert c["input_columns"] == ["amount"]   # id, as_of and the time column place rows
    assert c["depth"] == 1 and c["tables"] == 1
    assert c["time_windows"] == 1
    assert c["by_kind"]["aggregation"] == 1


def test_ages_compared_with_numbers_are_windows():
    code = '''
def build(spark, sources, base):
    m = sources["spends_by_month"]
    age = (m["as_of"] - m["month"]).dt.days
    out = base[["id"]].set_index("id")
    out["recent"] = m[age < 92].groupby("id")["spend"].sum() / 3
    out["before"] = m[(age >= 92) & (age < 365)].groupby("id")["spend"].sum() / 9
    out["f"] = np.where(out["before"] > 0, out["recent"].fillna(0) / out["before"], np.nan)
    return out[["f"]].reset_index()
'''
    month = {"code": 'def aggregate(spark, raw):\n    return raw.groupby(["id", "period_end"], '
                     'as_index=False).agg(spend=("amount", "sum"))\n', "period": "month"}
    c = construction(code, ["id", "as_of", "month", "spend", "period_end"],
                     aggregates={"spends_by_month": month}, placing=["id", "month"])
    assert c["time_windows"] == 2             # 92 and 365
    assert c["depth"] == 2                    # a monthly summary, summarised again
    assert c["aggregate_operators"] == 1      # the named "sum"
    assert c["tables"] == 1


def test_per_transaction_aggregate_is_depth_one():
    code = '''
def build(spark, sources, base):
    a = sources["spends_7d"]
    out = base[["id"]].merge(a.groupby("id", as_index=False)["spend_7d"].max(), on="id", how="left")
    return out.rename(columns={"spend_7d": "f"})
'''
    spec = {"code": "", "period": "transaction", "window_days": 7}
    c = construction(code, ["id", "spend_7d"], aggregates={"spends_7d": spec}, placing=["id"])
    assert c["depth"] == 1 and c["time_windows"] == 1


def test_unparseable_code_is_none():
    assert construction("def build(:", BASE) is None


def test_the_counts_group_into_three_levels():
    from agent.complexity import level, over

    assert level({"operators": 1, "inputs": 2, "depth": 0, "time_windows": 0}) == "simple"
    # The pay-to-spend shape: six operations - simple; eight - moderate.
    assert level({"operators": 6, "inputs": 1, "depth": 1, "time_windows": 1}) == "simple"
    assert level({"operators": 8, "inputs": 1, "depth": 1, "time_windows": 1}) == "moderate"
    # A summary of a by-month aggregate: stacked twice - complex, however short.
    assert level({"operators": 2, "inputs": 1, "depth": 2, "time_windows": 2}) == "complex"
    assert over({"operators": 8, "inputs": 3, "depth": 0}, "simple") == ["operators 8 > 6", "inputs 3 > 2"]
    assert over({"operators": 60}, "complex") == []
    ratio = construction('def build(base):\n    out = base[["id"]].copy()\n'
                         '    out["f"] = base["a"] / base["b"]\n    return out\n', ["a", "b"])
    assert ratio["level"] == "simple"
