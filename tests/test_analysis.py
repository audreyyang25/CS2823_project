"""demand_sim.analysis: the estimators, checked against the mock consumer."""

import json
import re

from demand_sim.experiment.run import run
from helpers import mock_config


def test_mock_demand_is_downward_sloping_and_persona_split(tmp_path):
    """The mock is the oracle for analyze.py: low income must be the elastic one."""
    run(mock_config(n_trials=40), tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "responses.jsonl").open()]

    def mean_at(persona, price):
        qs = [r["quantity"] for r in rows
              if r["persona"] == persona and r["price"] == price and r["setup"] == "single_turn"]
        return sum(qs) / len(qs)

    for persona in ("low", "high"):
        assert mean_at(persona, 3) > mean_at(persona, 10)
    # eps = -2 vs -0.5: low income's quantity must fall far harder over the same range.
    low_ratio = mean_at("low", 10) / mean_at("low", 3)
    high_ratio = mean_at("high", 10) / mean_at("high", 3)
    assert low_ratio < high_ratio


def test_weekly_and_transition_elasticity_recover_the_mock(tmp_path):
    """The mock has no history effects: every week and every step must give its true eps."""
    from demand_sim.analysis.analyze import load, transition_elasticity, weekly_elasticity

    run(mock_config(n_trials=60), tmp_path)
    ok = load(tmp_path)
    ok = ok[ok.parse_ok].assign(quantity=lambda d: d.quantity.astype(int))
    truth = {"low": -2.0, "high": -0.5}

    weekly, _ = weekly_elasticity(ok)
    assert sorted(weekly.turn.unique()) == [1, 2, 3, 4, 5, 6]
    for persona, g in weekly.groupby("persona"):
        assert (g.elasticity - truth[persona]).abs().max() < 0.35, g

    trans, text = transition_elasticity(ok)
    assert set(trans.trajectory) == {"inflationary", "deflationary", "random"}
    assert set(trans.step) == {"1->2", "2->3", "3->4", "4->5", "5->6"}
    for persona, g in trans.groupby("persona"):
        assert abs(g.elasticity.median() - truth[persona]) < 0.2, g
    assert "Drift at constant price" in text


def test_spend_anchor_finds_no_memory_in_the_mock(tmp_path):
    """The mock draws each week afresh: week 1 and last week must carry no weight, eps
    must be recovered, and adding memory terms must not improve out-of-sample fit."""
    from demand_sim.analysis.analyze import load, spend_anchor

    run(mock_config(n_trials=60), tmp_path)
    ok = load(tmp_path)
    ok = ok[ok.parse_ok].assign(quantity=lambda d: d.quantity.astype(int))
    truth = {"low": -2.0, "high": -0.5}

    table, text = spend_anchor(ok)
    full = table[(table.model == "week1+lag") & (table["sample"] == "all dynamic")]
    assert set(full.persona) == {"low", "high"}
    for _, r in full.iterrows():
        assert abs(r.log_p - truth[r.persona]) < 0.25, r
        for term in ("log_q1", "log_p1", "log_q_lag", "log_p_lag"):
            assert abs(r[term]) < 3 * r[f"{term}_se"] + 0.05, (term, r)
    cv = table[table["sample"] == "all dynamic"].pivot(
        index="persona", columns="model", values="cv_deviance")
    assert (cv["week1+lag"] >= 0.97 * cv["level"]).all(), cv
    assert "same spend as week 1" in text


def test_previous_week_join_skips_a_missing_week():
    """A dropped (unparsed) week must leave a gap, not pair week 4 with week 2."""
    import pandas as pd

    from demand_sim.analysis.analyze import with_previous_week

    mt = pd.DataFrame({"session_id": ["s"] * 3, "turn": [1, 2, 4], "price": [3, 4, 6],
                       "quantity": [10, 9, 7], "prev_price": [None, 3, 5]})
    out = with_previous_week(mt).set_index("turn")
    assert out.loc[2, "prev_price"] == 3 and out.loc[2, "prev_quantity"] == 10
    assert pd.isna(out.loc[4, "prev_quantity"])


def test_unstated_quantity_drops_its_session_but_only_its_row_single_turn():
    import pandas as pd

    from demand_sim.analysis.analyze import drop_unstated

    # mt-a: cut off in week 2. mt-c: week 3 has no number. Both go whole; mt-b stays.
    # st-1 is cut off, st-2 salvaged from reasoning, st-3 unparsed: each loses only itself.
    df = pd.DataFrame({
        "session_id": ["mt-a"] * 3 + ["mt-b"] * 3 + ["mt-c"] * 3 + ["st-1", "st-2", "st-3", "st-4"],
        "setup": ["multi_turn"] * 9 + ["single_turn"] * 4,
        "truncated": [False, True] + [False] * 7 + [True, False, False, False],
        "quantity_from_reasoning": [False] * 10 + [True, False, False],
        "parse_ok": [True] * 8 + [False] + [True, True, False, True],
    })
    kept, note = drop_unstated(df)
    assert list(kept.session_id) == ["mt-b"] * 3 + ["st-4"]
    assert "2 multi-turn sessions" in note


def _section(text: str, title: str) -> str:
    """The `== title ... ==` block of an analyze.py text report."""
    return next(s for s in ("\n" + text).split("\n== ") if s.startswith(title))


def _coef(block: str, term: str) -> tuple[float, float]:
    """(coef, se) of the first coefficient row whose name contains `term`. A row is
    `name coef se p`, and a name can contain spaces, so it is everything before the
    last three fields."""
    rows = [l.rsplit(None, 3) for l in block.splitlines()[1:] if len(l.split()) >= 4]
    name, coef, se, _ = next(r for r in rows if term in r[0])
    return float(coef), float(se)


def test_analysis_recovers_the_mock_and_finds_nothing_it_lacks(tmp_path, monkeypatch):
    """The mock consumer has known elasticities (-2 low income, -0.5 high) and no memory,
    so no history, path or drift effects. Run on it, every estimate the paper reports
    must recover the first and find none of the second: an estimator bug that invents a
    path or history effect would show up here, where the true effect is zero."""
    import sys

    import numpy as np
    import pandas as pd

    from demand_sim.analysis import analyze
    from demand_sim.layout import output

    run(mock_config(n_trials=40), tmp_path)  # seeded, so the numbers never change
    monkeypatch.setattr(sys, "argv", ["analyze", str(tmp_path)])
    analyze.main()

    for name in ["summary.csv", "elasticities.csv", "arc_elasticities.csv", "tests.txt",
                 "first_exposure.txt", "weekly_elasticity.csv", "transition_elasticity.csv",
                 "elasticity_dynamics.txt", "weekly_elasticity.png", "transition_elasticity.png",
                 "spend_anchor.csv", "spend_anchor.txt"]:
        assert output(tmp_path, name).exists(), name
    assert len(list((tmp_path / "demand").glob("demand_curves*.png"))) == 6

    truth = {"low": -2.0, "high": -0.5}
    el = pd.read_csv(output(tmp_path, "elasticities.csv")).set_index(["condition", "persona"])
    conditions = ["single_turn", "multi_turn/random", "multi_turn/random (weeks 2-6)",
                  "multi_turn/inflationary", "multi_turn/deflationary"]
    for cond in conditions:
        for persona, eps in truth.items():
            assert abs(el.loc[(cond, persona), "elasticity"] - eps) < 0.2, (cond, persona)

    tests = output(tmp_path, "tests.txt").read_text()
    for persona in truth:
        for weeks in ["", " (weeks 2-6)"]:  # no history effect: the interaction is ~0
            block = _section(tests, f"H1 single vs multi-turn{weeks} elasticity [{persona}]")
            coef, se = _coef(block, "[T.multi_turn]")
            assert abs(coef) < 3 * se, (persona, weeks, coef, se)
        block = _section(tests, f"H1 single-turn vs random path only [{persona}]")
        coef, se = _coef(block, "[T.multi_turn]")
        assert abs(coef) < 3 * se, (persona, "random only", coef, se)
        block = _section(tests, f"H2 deflationary vs inflationary at identical prices [{persona}]")
        coef, _ = _coef(block, "[T.deflationary]")  # no path effect: premium ~1x
        assert 0.85 < np.exp(coef) < 1.15, (persona, np.exp(coef))
        wins = [int(w) for w in re.findall(r"defl buys more in (\d+)% of pairs", block)]
        assert len(wins) == 6 and all(30 <= w <= 70 for w in wins), (persona, wins)
        coef, se = _coef(_section(tests, f"Constant-price drift over turns [{persona}]"), "turn")
        assert abs(coef) < 3 * se, (persona, coef, se)  # no drift over the weeks

    summary = pd.read_csv(output(tmp_path, "summary.csv"))
    assert {"median_q", "modal_q", "modal_share", "zero_share"} <= set(summary.columns)
    assert summary.modal_share.between(0, 1).all() and summary.zero_share.between(0, 1).all()
    assert "Random path, by week" in output(tmp_path, "spend_anchor.txt").read_text()

    first = output(tmp_path, "first_exposure.txt").read_text()
    for persona, eps in truth.items():
        block = _section(first, f"Week-1 quantity by starting trajectory [{persona}]")
        week1 = float(re.search(r"week 1, all trajectories pooled\s+eps =\s+(\S+)", block).group(1))
        assert abs(week1 - eps) < 0.3, (persona, week1)


def test_demand_shape_flags_only_a_real_rise():
    """A rise far outside the cells' SEs is significant; one inside them is not; a
    multi-turn rise is counted but never tested (its replies share chats)."""
    import pandas as pd

    from demand_sim.analysis.analyze import demand_shape

    def cells(cond, persona, means, sd):
        return [{"condition": cond, "persona": persona, "price": p, "mean_q": m,
                 "sd_q": sd, "n": 100} for p, m in zip((3, 4, 5, 6, 8, 10), means)]

    summary = pd.DataFrame(
        cells("single_turn", "low", [100, 80, 60, 50, 40, 80], 10)      # 40 -> 80: real
        + cells("single_turn", "high", [100, 80, 60, 50, 40, 41], 50)   # 40 -> 41: noise
        + cells("multi_turn/random", "low", [100, 80, 60, 50, 40, 30], 10)
        + cells("multi_turn/random", "high", [100, 80, 60, 50, 40, 60], 10))
    shape = demand_shape(summary).set_index(["condition", "persona"])
    real, noise = shape.loc[("single_turn", "low")], shape.loc[("single_turn", "high")]
    assert real.rises and real.significant and real.step == "8->10" and real.p_rise < 1e-10
    assert noise.rises and not noise.significant
    assert not shape.loc[("multi_turn/random", "low")].rises
    mt_rise = shape.loc[("multi_turn/random", "high")]
    assert mt_rise.rises and not mt_rise.significant and pd.isna(mt_rise.p_rise)


def test_path_premium_split_is_exact_and_finds_no_premium_in_the_mock(tmp_path):
    """The mock has no memory, so its mean spend at a price is the same on both paths:
    premium ~1x. Its week-1 gap is set by the starting prices alone, (10/3)^(1 + eps)
    with eps = -2 (low) and -0.5 (high), and the drift must undo it. The gap and drift
    must add up exactly, and each estimate must sit inside its bootstrap interval."""
    from types import SimpleNamespace

    import numpy as np

    from demand_sim.analysis.figures import path_spend, premium_parts

    run(mock_config(n_trials=60), tmp_path)
    arm = SimpleNamespace(path=tmp_path, label="mock")
    parts = premium_parts(arm).set_index("persona")
    for persona, eps in {"low": -2.0, "high": -0.5}.items():
        r = parts.loc[persona]
        assert np.isclose(r.total, r.week1 + r.drift)
        assert abs(r.total) < 0.15, (persona, np.exp(r.total))
        assert abs(r.week1 - (1 + eps) * np.log(10 / 3)) < 0.25, (persona, np.exp(r.week1))
        for name in ("week1", "drift", "total"):
            assert r[f"{name}_lo"] <= r[name] <= r[f"{name}_hi"], (persona, name)
        assert r.total_lo < 0 < r.total_hi, persona
    spend = path_spend(arm)
    assert len(spend) == 2 * 2 * 6 and (spend.n > 0).all()
