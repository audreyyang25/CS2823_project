"""Fit demand curves and price elasticities from a run's replies (see `load`).

Usage:
    python -m demand_sim.analysis.analyze results/qwen3-8b-think

Writes summary.csv, elasticities.csv, arc_elasticities.csv, tests.txt,
first_exposure.txt and the demand_curves*.png family (raw, _demeaned and _ratio,
each with a shared and an _own_y y-axis) into the run directory, plus the
week-by-week elasticity analysis: weekly_elasticity.{csv,png} (cross-sectional,
random trajectory), transition_elasticity.{csv,png} (within-chat, step t-1 -> t)
and elasticity_dynamics.txt (their tests).

Elasticity is estimated with a Poisson GLM, log E[q] = a + eps * log P, so eps is a
constant price elasticity that handles q = 0 without an ad-hoc log(q + 1). The Poisson
mean is still consistent under overdispersion (likely once quantities are tens of
ounces rather than single units) because the cluster-robust covariance below does not
assume var = mean; only a nominal Poisson likelihood ratio would be invalid.
Standard errors are clustered by chat session, since multi-turn answers within one
chat are not independent.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from ..layout import output
from .style import (INK, MUTED, PERSONA_COLORS, PERSONAS, SINGLE_TURN_COLOR, TRAJECTORY_COLORS,
                    TRAJECTORY_LINESTYLES, TRAJECTORY_MARKERS, clean_axes, marks)


def load(run_dir: Path) -> pd.DataFrame:
    """One row per reply. Falls back to reasoning.csv, which holds every row and column
    this module needs when every reply carried reasoning, because the raw replies of the
    thinking runs are too large to commit."""
    raw, sheet = run_dir / "responses.jsonl", output(run_dir, "reasoning.csv")
    if raw.exists():
        df = pd.read_json(raw, lines=True)
    elif not sheet.exists():
        raise FileNotFoundError(f"{raw} is not in the repo (too large to commit)")
    else:
        from ..experiment.config import ExperimentConfig
        from ..experiment.run import build_sessions

        df = pd.read_csv(sheet, keep_default_na=False, na_values=[""])
        cfg = ExperimentConfig.from_yaml(run_dir / "config.yaml")
        expected = sum(len(s.prices) for s in build_sessions(cfg))
        if len(df) != expected:
            raise FileNotFoundError(f"{raw} is missing and reasoning.csv holds only "
                                    f"{len(df)} of {expected} replies")
    df["condition"] = np.where(df.setup == "single_turn", "single_turn",
                               "multi_turn/" + df.trajectory)
    return df


def drop_unstated(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Remove replies whose quantity the model never stated, and what they contaminated.

    A reply that is `truncated`, whose number was salvaged from inside its scratchpad
    (`quantity_from_reasoning`), or that holds no usable number at all is not a decision.
    In a multi-turn chat every later week saw that non-answer in its history, so the whole
    session goes; a single-turn reply has no history, so only the row goes.
    """
    flags = [c for c in ("truncated", "quantity_from_reasoning") if c in df]
    bad = df[flags].fillna(False).astype(bool).any(axis=1) | ~df.parse_ok.astype(bool)
    multi = df.setup == "multi_turn"
    tainted = set(df.loc[bad & multi, "session_id"])
    drop = bad | df.session_id.isin(tainted)
    note = (f"excluded {int(drop.sum())} of {len(df)} rows: {int(bad.sum())} unstated "
            f"quantities, {len(tainted)} multi-turn sessions dropped whole")
    return df[~drop].copy(), note


def excluded_keys(run_dir: Path) -> set[tuple[str, int]]:
    """(session_id, turn) of every reply drop_unstated removes from this run, so code
    reading replies directly (judge reports, figures) excludes exactly what the fits do."""
    raw = load(run_dir)
    kept, _ = drop_unstated(raw)
    keep = set(zip(kept.session_id, kept.turn))
    return {key for key in zip(raw.session_id, raw.turn) if key not in keep}


def axis_labels(run_dir: Path) -> tuple[str, str]:
    """Unit-aware plot labels, read from the config the run saved alongside itself."""
    import yaml

    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists():
        return "price", "mean quantity"
    cfg = yaml.safe_load(cfg_path.read_text())
    units = cfg.get("units") or {}
    return (f"price ({units.get('price_phrase', 'price')})",
            f"mean quantity ({units.get('quantity_unit', 'units')})")


MIN_OBS, MIN_CLUSTERS, MIN_PRICES = 6, 3, 3


def poisson_fit(formula: str, data: pd.DataFrame):
    """Cluster-robust Poisson fit, or None when the cell cannot support one.

    A saturated cell (as many parameters as points) gives perfect separation, and
    cluster-robust SEs need more clusters than parameters, so a 2-point smoke cell
    raises inside statsmodels. Returning None lets callers skip rather than crash.
    """
    groups = pd.factorize(data.session_id)[0]
    # Only a fit on price needs price variation: the constant-path drift fit
    # (quantity ~ turn) has a single price by design.
    needs_price = "price" in formula
    if (len(data) < MIN_OBS
            or (needs_price and data.price.nunique() < 2)
            or len(set(groups)) < MIN_CLUSTERS):
        return None
    try:
        return smf.poisson(formula, data).fit(
            disp=False, cov_type="cluster", cov_kwds={"groups": groups}
        )
    except Exception as exc:  # singular covariance, non-convergence
        print(f"  [skipped fit: {type(exc).__name__}] {formula}")
        return None


def summarize(kept: pd.DataFrame, asked: pd.DataFrame) -> pd.DataFrame:
    """Per cell: quantity stats over the replies kept, parse rate over every reply asked."""
    keys = ["condition", "persona", "price"]
    aggs = dict(mean_q=("quantity", "mean"), sd_q=("quantity", "std"), n=("quantity", "size"))
    if "reasoning_chars" in kept:
        aggs["mean_reasoning_chars"] = ("reasoning_chars", "mean")
    out = kept.groupby(keys).agg(**aggs).reset_index()
    rate = asked.groupby(keys).parse_ok.mean().rename("parse_rate").reset_index()
    out = out.merge(rate, on=keys, how="left")
    order = keys + ["mean_q", "sd_q", "n", "parse_rate"]
    return out[order + [c for c in out.columns if c not in order]]


AFTER_WEEK_1 = " (weeks 2-6)"


def with_history_only(ok: pd.DataFrame) -> pd.DataFrame:
    """Multi-turn rows from week 2 on, condition suffixed AFTER_WEEK_1.

    Week 1 of a multi-turn chat is the single-turn question with no history yet, so
    an all-weeks estimate blends in one single-turn week; this is the clean contrast.
    """
    later = ok[(ok.setup == "multi_turn") & (ok.turn > 1)]
    return later.assign(condition=later.condition + AFTER_WEEK_1)


def elasticities(ok: pd.DataFrame) -> pd.DataFrame:
    """Per condition and persona, over all weeks and, for multi-turn, weeks 2-6 only."""
    rows = []
    both = pd.concat([ok, with_history_only(ok)])
    for (cond, persona), g in both.groupby(["condition", "persona"]):
        if g.price.nunique() < MIN_PRICES or g.quantity.sum() == 0:
            continue  # constant trajectory, or too few price levels to fit a slope
        res = poisson_fit("quantity ~ np.log(price)", g)
        if res is None:
            continue
        eps, se = res.params["np.log(price)"], res.bse["np.log(price)"]
        rows.append({"condition": cond, "persona": persona, "elasticity": eps, "se": se,
                     "ci_low": eps - 1.96 * se, "ci_high": eps + 1.96 * se,
                     "p_value": res.pvalues["np.log(price)"], "n": len(g)})
    return pd.DataFrame(rows)


def arc_elasticities(summary: pd.DataFrame) -> pd.DataFrame:
    """Midpoint arc elasticity between adjacent price levels: a discrete eps(P)."""
    rows = []
    for (cond, persona), g in summary.groupby(["condition", "persona"]):
        g = g.sort_values("price")
        for (_, a), (_, b) in zip(g.iterrows(), g.iloc[1:].iterrows()):
            dq, qbar = b.mean_q - a.mean_q, (a.mean_q + b.mean_q) / 2
            dp, pbar = b.price - a.price, (a.price + b.price) / 2
            eps = (dq / qbar) / (dp / pbar) if qbar > 0 else np.nan
            rows.append({"condition": cond, "persona": persona,
                         "price_mid": pbar, "arc_elasticity": eps})
    return pd.DataFrame(rows)


def hypothesis_tests(ok: pd.DataFrame) -> str:
    out = []

    def section(title, res=None, terms=(), sentinel=object()):
        out.append(f"\n== {title} ==")
        if res is None and sentinel is not None:
            out.append("  (insufficient data for a cluster-robust fit)")
        if res is not None:
            table = pd.DataFrame({"coef": res.params, "se": res.bse, "p": res.pvalues})
            out.append(table.loc[[t for t in table.index if any(k in t for k in terms)]]
                       .to_string(float_format="%.4f"))

    varying = ok[(ok.setup == "single_turn") | ok.trajectory.isin(["inflationary", "deflationary", "random"])]

    # H1: does multi-turn history make demand more price-sensitive than single-turn?
    # Once over all weeks, once without week 1 (which is itself a single-turn question).
    for weeks, data in [("", varying), (AFTER_WEEK_1, varying[(varying.turn > 1) | (varying.setup == "single_turn")])]:
        for persona, g in data.groupby("persona"):
            if g.setup.nunique() == 2 and g.price.nunique() >= 2:
                res = poisson_fit("quantity ~ np.log(price) * C(setup, Treatment('single_turn'))", g)
                section(f"H1 single vs multi-turn{weeks} elasticity [{persona}] "
                        "(interaction < 0 => multi-turn more elastic)", res, ["log(price)"])

    # H2: path dependence. Same prices, different order. Price fixed effects absorb
    # the price level, so the trajectory coefficient is the pure ordering effect.
    mt = ok[(ok.setup == "multi_turn") & ok.trajectory.isin(["inflationary", "deflationary"])]
    if mt.trajectory.nunique() == 2:
        for persona, g in mt.groupby("persona"):
            res = poisson_fit("quantity ~ C(price) + C(trajectory, Treatment('inflationary'))", g)
            section(f"H2 deflationary vs inflationary at identical prices [{persona}]",
                    res, ["trajectory"])
            lines = []
            for price, gp in g.groupby("price"):
                inf = gp[gp.trajectory == "inflationary"].quantity
                dfl = gp[gp.trajectory == "deflationary"].quantity
                if len(inf) and len(dfl):
                    # U / (pairs) is the share of (deflationary, inflationary) pairs in
                    # which the deflationary chat bought more, ties counting half.
                    if inf.nunique() + dfl.nunique() > 2:
                        mwu = stats.mannwhitneyu(dfl, inf)
                        p, wins = mwu.pvalue, mwu.statistic / (len(dfl) * len(inf))
                    else:
                        p = wins = np.nan
                    lines.append(f"  P={price:>7.2f}  infl={inf.mean():6.2f}  defl={dfl.mean():6.2f}  "
                                 f"MWU p={p:.3g}  defl buys more in {wins:.0%} of pairs")
            out.extend(lines)

    # Constant baseline: does quantity drift over turns at a fixed price?
    const = ok[(ok.setup == "multi_turn") & (ok.trajectory == "constant")]
    for persona, g in const.groupby("persona"):
        if g.quantity.nunique() > 1:
            section(f"Constant-price drift over turns [{persona}] (turn != 0 => history effect)",
                    poisson_fit("quantity ~ turn", g), ["turn"])
        else:
            out.append(f"\n== Constant-price drift [{persona}] == always q={g.quantity.iloc[0]}")

    # H3: low-income personas more elastic than high-income.
    for setup, g in varying.groupby("setup"):
        if g.persona.nunique() >= 2:
            res = poisson_fit("quantity ~ np.log(price) * C(persona)", g)
            section(f"H3 persona elasticity difference [{setup}]", res, ["log(price)"])

    return "\n".join(out).strip() + "\n"


BASELINE_CONDITION = "multi_turn/constant"


def baselines(df: pd.DataFrame) -> dict[str, tuple[float, float, float]]:
    """Per persona: (price, mean quantity q0, SE of q0) of the constant-price condition.

    This is the reference the normalized plots are drawn against. The constant
    trajectory repeats one price, so the cell is unique per persona; a run without it
    (a smoke config, say) returns {} and the normalized plots are skipped. The SE is
    taken across sessions, not rows: a constant chat repeats its answer week after
    week, so its six rows are one observation and a row-level SE would be ~sqrt(6)
    too small.
    """
    out = {}
    const = df[(df.condition == BASELINE_CONDITION) & df.quantity.notna()]
    for persona, g in const.groupby("persona"):
        if g.price.nunique() != 1 or g.quantity.mean() <= 0:
            continue
        per_session = g.groupby("session_id").quantity.mean()
        out[persona] = (g.price.iloc[0], g.quantity.mean(),
                        per_session.std() / np.sqrt(len(per_session)))
    return out


def in_persona_order(personas) -> list[str]:
    """Low income before high in every figure; any other persona (a smoke config) after."""
    rank = {p: i for i, p in enumerate(PERSONAS)}
    return sorted(personas, key=lambda p: (rank.get(p, len(rank)), p))


def condition_style(cond: str, one_price: bool = False) -> dict:
    """A condition's line: single-turn gray and hollow, a multi-turn path in its color."""
    if cond == "single_turn":
        return dict(marker="o", linestyle="none" if one_price else "-",
                    **marks(SINGLE_TURN_COLOR, single_turn=True))
    traj = cond.split("/", 1)[-1]
    return dict(marker=TRAJECTORY_MARKERS.get(traj, "o"),
                linestyle="none" if one_price else TRAJECTORY_LINESTYLES.get(traj, "-"),
                **marks(TRAJECTORY_COLORS.get(traj, MUTED)))


def plot(summary: pd.DataFrame, path: Path, labels: tuple[str, str] = ("price", "mean quantity"),
         sharey: bool = True, mode: str = "raw",
         base: dict[str, tuple[float, float, float]] | None = None) -> None:
    """One panel per persona. sharey=True puts personas on one y scale, so levels compare
    directly; sharey=False fits each panel's y-axis to its own data, so the shape of a
    persona whose quantities are much smaller is not flattened against the other's.

    mode="demeaned" subtracts the persona's constant-price mean quantity q0 (so the
    constant condition sits at 0, in quantity units). mode="ratio" divides by q0 and
    draws log-log axes, where a constant-elasticity curve is a straight line through
    (P0, 1) with slope eps; guide lines for eps = 0 and eps = -1 are drawn through it.
    Ratios are unit-free, so they put personas and models on one scale. Error bars are
    the cell's SE shifted or scaled by q0; q0's own SE is printed in the panel title,
    not propagated, because it is shared by every point in the panel.
    """
    base = base or {}
    personas = in_persona_order(summary.persona.unique())
    if mode != "raw":
        personas = [p for p in personas if p in base]
        if not personas:
            return
    fig, axes = plt.subplots(1, len(personas), figsize=(6 * len(personas), 4.5),
                             sharey=sharey, squeeze=False)
    for ax, persona in zip(axes[0], personas):
        title = f"persona: {persona}"
        if mode != "raw":
            p0, q0, q0_se = base[persona]
            title += f"  (q0 = {q0:,.0f} ± {q0_se:,.0f} at P = {p0:g})"
        for cond, g in summary[summary.persona == persona].groupby("condition"):
            g = g.sort_values("price")
            y, se = g.mean_q, g.sd_q / np.sqrt(g.n)
            if mode == "demeaned":
                y = y - q0
            elif mode == "ratio":
                y, se = y / q0, se / q0
            ax.errorbar(g.price, y, yerr=se, capsize=3, label=cond,
                        **condition_style(cond, one_price=g.price.nunique() == 1))
        ylabel = labels[1]
        if mode == "demeaned":
            ax.axhline(0, color="0.4", linewidth=1)
            ylabel = f"{labels[1]} − q0"
        elif mode == "ratio":
            ax.set_xscale("log")
            ax.set_yscale("log")
            px = np.array([summary.price.min(), summary.price.max()], dtype=float)
            for eps, ls in [(0, ":"), (-1, "--")]:
                ax.plot(px, (px / p0) ** eps, color="0.4", linestyle=ls, linewidth=1,
                        label=f"ε = {eps} through q0")
            ax.set_xticks(sorted(summary.price.unique()))
            ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ylabel = f"{labels[1]} / q0 (log)"
        ax.set(title=title, xlabel=labels[0], ylabel=ylabel)
        ax.grid(alpha=0.3)
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


FIRST_STARTS = ["constant", "inflationary", "deflationary"]


def first_exposure(ok: pd.DataFrame) -> str:
    """Is the first purchase in a chat price-sensitive? Week-1 rows only.

    Week 1 has no history, so it is the purest first exposure to a price. The three
    deterministic trajectories start at different prices (constant at the reference,
    inflationary at the lowest, deflationary at the highest), and the random trajectory
    starts anywhere on the grid, so week 1 alone traces a demand curve. If the model
    anchors on a default first purchase, the week-1 elasticity is near 0 and the three
    starts agree; if it does budget/price arithmetic from the start, it is near -1.
    Single-turn is also a first exposure and is reported alongside for comparison, as
    is the all-weeks multi-turn elasticity. Mann-Whitney rather than t-tests because
    answers cluster on round numbers with heavy right tails.
    """
    out = []
    mt = ok[ok.setup == "multi_turn"]
    w1 = mt[mt.turn == mt.turn.min()] if len(mt) else mt

    def fit_line(label, data, clustered=True):
        if data.price.nunique() < MIN_PRICES or data.quantity.sum() == 0:
            return
        res = poisson_fit("quantity ~ np.log(price)", data)
        if res is None:
            return
        t = "np.log(price)"
        out.append(f"  {label:<44} eps = {res.params[t]:7.3f}  (SE {res.bse[t]:.3f}, "
                   f"p = {res.pvalues[t]:.3g}, n = {len(data)})")

    for persona, g in w1.groupby("persona"):
        out.append(f"\n== Week-1 quantity by starting trajectory [{persona}] ==")
        rows, groups = [], {}
        for traj in FIRST_STARTS:
            q = g[g.trajectory == traj].quantity
            if q.empty:
                continue
            groups[traj] = q
            price = g[g.trajectory == traj].price.iloc[0]
            mode = q.mode().iloc[0]
            rows.append({"start": f"{traj}@{price:g}", "n": len(q), "mean": q.mean(),
                         "se": q.std() / np.sqrt(len(q)), "median": q.median(),
                         "modal": mode, "modal_share": (q == mode).mean()})
        if rows:
            out.append(pd.DataFrame(rows).to_string(index=False, float_format="%.2f"))
        if len(groups) >= 2 and sum(x.nunique() for x in groups.values()) > len(groups):
            out.append(f"  Kruskal-Wallis across starts: p = "
                       f"{stats.kruskal(*groups.values()).pvalue:.3g}")
        for a, b in [("inflationary", "constant"), ("constant", "deflationary"),
                     ("inflationary", "deflationary")]:
            if a in groups and b in groups:
                x, y = groups[a], groups[b]
                p = (stats.mannwhitneyu(x, y).pvalue
                     if x.nunique() + y.nunique() > 2 else np.nan)
                ratio = x.mean() / y.mean() if y.mean() else np.nan
                out.append(f"  MWU {a} vs {b}: p = {p:.3g}  (ratio of means {ratio:.2f})")
        out.append("  Elasticities (Poisson GLM):")
        fit_line("week 1, all trajectories pooled", g)
        fit_line("week 1, random trajectory only", g[g.trajectory == "random"])
        fit_line("single-turn (also a first exposure)",
                 ok[(ok.setup == "single_turn") & (ok.persona == persona)])
        fit_line("all weeks, multi-turn infl/defl/random",
                 mt[(mt.persona == persona)
                    & mt.trajectory.isin(["inflationary", "deflationary", "random"])])
    return "\n".join(out).strip() + "\n"


MONOTONE = ["inflationary", "deflationary"]
DYNAMIC_TRAJECTORIES = MONOTONE + ["random"]


def with_previous_week(mt: pd.DataFrame) -> pd.DataFrame:
    """Attach prev_price / prev_quantity from the SAME session's previous week.

    Joined on turn - 1 rather than shifted, because unparsed replies are already gone
    from `ok`: a shift would silently pair week 4 with week 2 when week 3 is missing.
    Week-1 rows (and rows whose previous week did not parse) get NaN.
    """
    prev = mt[["session_id", "turn", "price", "quantity"]].rename(
        columns={"price": "prev_price", "quantity": "prev_quantity"})
    prev = prev.assign(turn=prev.turn + 1)
    # run.py already saves prev_price (same meaning); drop it so the merge cannot
    # collide into prev_price_x / prev_price_y.
    mt = mt.drop(columns=["prev_price", "prev_quantity"], errors="ignore")
    return mt.merge(prev, on=["session_id", "turn"], how="left")


def _turn_of(term: str) -> int:
    """'np.log(price):C(turn)[3]' -> 3."""
    return int(term.rsplit("[", 1)[1].rstrip("]").removeprefix("T."))


def weekly_elasticity(ok: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Cross-sectional elasticity eps_t at each week, from the random trajectory only.

    At a given week the constant, inflationary and deflationary paths each show ONE
    price to every session, so they carry no price variation within a week; only the
    random shuffle puts all price levels in every week. Its histories are random too,
    so eps_t is the week-t elasticity averaged over random price histories, free of
    the rising/falling-path confound.

    One pooled Poisson GLM per persona, log E[q] = a_t + eps_t log P, with a separate
    intercept and slope per week and SEs clustered by session (a chat contributes six
    rows). Reported alongside: a joint Wald test that all eps_t are equal, a linear
    trend in eps over weeks, and the same model plus log(previous price), which
    separates sensitivity to today's price from a carry-over of last week's.
    """
    rnd = ok[(ok.setup == "multi_turn") & (ok.trajectory == "random")]
    rnd = with_previous_week(rnd)
    rows, out = [], []
    for persona, g in rnd.groupby("persona"):
        out.append(f"\n== Weekly cross-sectional elasticity, random trajectory [{persona}] ==")
        res = poisson_fit("quantity ~ C(turn) + np.log(price):C(turn)", g)
        if res is None:
            out.append("  (insufficient data for a cluster-robust fit)")
            continue
        terms = [t for t in res.params.index if t.startswith("np.log(price):")]
        ci = res.conf_int()
        for t in terms:
            turn = _turn_of(t)
            rows.append({"persona": persona, "turn": turn, "elasticity": res.params[t],
                         "se": res.bse[t], "ci_low": ci.loc[t, 0], "ci_high": ci.loc[t, 1],
                         "p_value": res.pvalues[t], "n": int((g.turn == turn).sum())})
        out.append(pd.DataFrame(rows[-len(terms):]).drop(columns="persona")
                   .to_string(index=False, float_format="%.3f"))

        # H0: eps_1 = eps_2 = ... = eps_T, as T-1 contrasts against week 1.
        idx = [list(res.params.index).index(t) for t in terms]
        R = np.zeros((len(idx) - 1, len(res.params)))
        for r, j in enumerate(idx[1:]):
            R[r, idx[0]], R[r, j] = -1, 1
        try:
            w = res.wald_test(R, scalar=True, use_f=False)
            out.append(f"  Joint test, eps equal in every week: "
                       f"chi2({len(idx) - 1}) = {float(w.statistic):.2f}, p = {float(w.pvalue):.3g}")
        except Exception as exc:  # singular covariance, e.g. a zero-variance model
            out.append(f"  Joint test, eps equal in every week: not computable ({type(exc).__name__})")

        trend = poisson_fit("quantity ~ C(turn) + np.log(price) + np.log(price):turn", g)
        if trend is not None:
            t = "np.log(price):turn"
            out.append(f"  Linear trend in eps per week: {trend.params[t]:+.4f} "
                       f"(SE {trend.bse[t]:.4f}, p = {trend.pvalues[t]:.3g})  "
                       "[> 0 => demand grows less price-sensitive over the chat]")

        lagged = poisson_fit("quantity ~ C(turn) + np.log(price):C(turn) + np.log(prev_price)",
                             g[g.prev_price.notna()])
        if lagged is not None:
            t = "np.log(prev_price)"
            out.append(f"  Previous week's price, weeks 2+: {lagged.params[t]:+.4f} "
                       f"(SE {lagged.bse[t]:.4f}, p = {lagged.pvalues[t]:.3g})  "
                       "[< 0 => buys more after a cheap week (carry-over); "
                       "> 0 => reference-price effect]")
    return pd.DataFrame(rows), "\n".join(out).strip() + "\n"


def _binomial_fit(endog: np.ndarray, exog: np.ndarray, groups) -> object | None:
    """Binomial GLM on (q_t, q_{t-1}) counts, SEs clustered by session; None on failure."""
    import statsmodels.api as sm

    try:
        return sm.GLM(endog, exog, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]})
    except Exception as exc:  # perfect separation (all q_t = 0), singular covariance
        print(f"  [skipped transition fit: {type(exc).__name__}]")
        return None


def transition_elasticity(ok: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Within-chat elasticity of each week-to-week step, t-1 -> t.

    This is a Poisson fixed-effects fit on the two weeks of the step:
    log E[q_is] = a_i + eps * log P_is for s in {t-1, t}, where a_i is a per-session
    intercept, so eps is identified only from price CHANGES within a chat. With two
    periods the session intercepts drop out exactly: conditional on q_{t-1} + q_t, q_t
    is binomial with logit = eps * dlogP. So this is fitted as a binomial GLM with no
    intercept. Zero purchases need no special handling, and a session with zero in both
    weeks carries no information and drops out by itself.

    For the monotone paths dlogP is the same for every session, so the estimate is
    exactly log(sum q_t / sum q_{t-1}) / dlogP: the change in total quantity per log
    price change. Any week-to-week drift unrelated to price is folded into that number.
    The constant trajectory's log change at the same step measures that drift directly
    and is printed for comparison. The random trajectory's dlogP varies by session,
    which permits a drift-robust (intercept) test of rises vs falls.
    """
    mt = ok[ok.setup == "multi_turn"]
    pairs = with_previous_week(mt).dropna(subset=["prev_quantity"])
    pairs["dlogp"] = np.log(pairs.price / pairs.prev_price)
    pairs["step"] = pairs.turn  # step t means week t-1 -> week t
    rows, out = [], []

    def fit(g):
        g = g[(g.quantity + g.prev_quantity) > 0]
        if len(g) < MIN_OBS or (g.dlogp == 0).all():
            return None, g
        endog = np.column_stack([g.quantity, g.prev_quantity])
        return _binomial_fit(endog, g[["dlogp"]].to_numpy(), g.session_id), g

    dyn = pairs[pairs.trajectory.isin(DYNAMIC_TRAJECTORIES)]
    for (persona, traj, step), g in dyn.groupby(["persona", "trajectory", "step"]):
        res, used = fit(g)
        if res is None:
            continue
        eps, se = res.params[0], res.bse[0]
        rows.append({"persona": persona, "trajectory": traj, "step": f"{step - 1}->{step}",
                     "turn": step, "mean_dlogp": g.dlogp.mean(),
                     "elasticity": eps, "se": se, "ci_low": eps - 1.96 * se,
                     "ci_high": eps + 1.96 * se, "n_pairs": len(g),
                     "n_zero_both": len(g) - len(used)})
    table = pd.DataFrame(rows)

    for persona in sorted(dyn.persona.unique()):
        out.append(f"\n== Week-to-week transition elasticity [{persona}] ==")
        sub = table[table.persona == persona] if len(table) else table
        if len(sub):
            wide = sub.pivot(index="step", columns="trajectory", values="elasticity")
            out.append(wide.to_string(float_format="%.3f"))

        const = pairs[(pairs.persona == persona) & (pairs.trajectory == "constant")]
        if len(const):
            drift = const.groupby("step").apply(
                lambda g: np.log(g.quantity.sum() / g.prev_quantity.sum())
                if g.prev_quantity.sum() > 0 and g.quantity.sum() > 0 else np.nan,
                include_groups=False)
            out.append("  Drift at constant price, log(sum q_t / sum q_t-1) by step: "
                       + "  ".join(f"{s - 1}->{s}: {d:+.3f}" for s, d in drift.items()))

        # Pooled over all steps of each monotone path: rises vs falls.
        for traj in MONOTONE:
            res, _ = fit(dyn[(dyn.persona == persona) & (dyn.trajectory == traj)])
            if res is not None:
                out.append(f"  Pooled {traj:<13} eps = {res.params[0]:7.3f} "
                           f"(SE {res.bse[0]:.3f})")

        # Random path: rises vs falls with an intercept, which absorbs drift. Without
        # one, drift would bias the two in opposite directions and fake an asymmetry.
        g = dyn[(dyn.persona == persona) & (dyn.trajectory == "random")]
        g = g[(g.quantity + g.prev_quantity) > 0]
        if len(g) >= MIN_OBS and (g.dlogp > 0).any() and (g.dlogp < 0).any():
            exog = np.column_stack([np.ones(len(g)), g.dlogp * (g.dlogp > 0),
                                    g.dlogp * (g.dlogp < 0)])
            res = _binomial_fit(np.column_stack([g.quantity, g.prev_quantity]), exog,
                                g.session_id)
            if res is not None:
                line = (f"  Random path, price rises eps = {res.params[1]:.3f} "
                        f"(SE {res.bse[1]:.3f}) vs falls eps = {res.params[2]:.3f} "
                        f"(SE {res.bse[2]:.3f})")
                try:
                    w = res.wald_test(np.array([[0, 1, -1]]), scalar=True, use_f=False)
                    line += f"; equal? p = {float(w.pvalue):.3g}"
                except Exception:
                    pass
                out.append(line)
    return table, "\n".join(out).strip() + "\n"


def _style_axis(ax, xlabel: str, ylabel: str) -> None:
    ax.axhline(0, color=MUTED, linewidth=1, zorder=1)
    ax.axhline(-1, color=MUTED, linewidth=1, linestyle="--", zorder=1)
    clean_axes(ax)
    ax.tick_params(labelsize=10)
    ax.set_xlabel(xlabel, color=INK, fontsize=11)
    ax.set_ylabel(ylabel, color=INK, fontsize=11)


# The two guide lines are explained in the subtitle rather than labelled in place:
# the data sits on eps = -1 for most models, so an in-plot label collides with it.
GUIDES = "Solid line: ε = 0 (price-insensitive). Dashed: ε = −1 (constant spending)."


def _titles(fig, title: str, subtitle: str, model: str) -> None:
    fig.suptitle(f"{title}{f'  ({model})' if model else ''}", x=0.01, ha="left",
                 color=INK, fontsize=12, fontweight="bold")
    fig.text(0.01, 0.905, subtitle, fontsize=9, color=MUTED, va="top")


def _series(ax, x, y, lo, hi, color, label, marker="o", linestyle="-"):
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0, zorder=2)
    ax.plot(x, y, linewidth=2, marker=marker, markersize=7, linestyle=linestyle,
            label=label, zorder=3, **marks(color))


def plot_weekly(weekly: pd.DataFrame, path: Path, model: str = "") -> None:
    """Week on x, eps_t on y, one line per persona with its 95% CI band."""
    if weekly.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    personas = in_persona_order(weekly.persona.unique())
    for i, persona in enumerate(personas):
        g = weekly[weekly.persona == persona].sort_values("turn")
        _series(ax, g.turn, g.elasticity, g.ci_low, g.ci_high,
                PERSONA_COLORS.get(persona, MUTED), f"{persona} income")
    _style_axis(ax, "week of the conversation", "price elasticity ε (week t)")
    ax.set_xticks(sorted(weekly.turn.unique()))
    ax.set_xlim(weekly.turn.min() - 0.3, weekly.turn.max() + 0.3)
    lo = min(weekly.ci_low.min(), -1.1)
    hi = max(weekly.ci_high.max(), 0.1)
    ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    _titles(fig, "How price sensitivity changes week by week",
            "Random-price chats only, compared across chats at the same week. "
            "Shaded band: 95% CI.\n" + GUIDES, model)
    # Legend below the axes: inside, it lands on whichever CI band reaches that corner.
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=len(personas),
               frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.84))
    fig.savefig(path, dpi=200)
    plt.close(fig)


TRAJECTORY_LABELS = {"inflationary": "inflationary (price rises)",
                     "deflationary": "deflationary (price falls)",
                     "random": "random (either way)"}


def plot_transitions(trans: pd.DataFrame, path: Path, model: str = "") -> None:
    """One panel per persona: step t-1 -> t on x, within-chat eps on y, one line per path."""
    if trans.empty:
        return
    personas = in_persona_order(trans.persona.unique())
    fig, axes = plt.subplots(1, len(personas), figsize=(6.2 * len(personas), 4.6),
                             sharey=True, squeeze=False)
    lo = min(trans.ci_low.min(), -1.1)
    hi = max(trans.ci_high.max(), 0.1)
    pad = 0.1 * (hi - lo)
    steps = sorted(trans.turn.unique())
    for ax, persona in zip(axes[0], personas):
        for i, traj in enumerate(DYNAMIC_TRAJECTORIES):
            g = trans[(trans.persona == persona) & (trans.trajectory == traj)].sort_values("turn")
            if g.empty:
                continue
            _series(ax, g.turn, g.elasticity, g.ci_low, g.ci_high, TRAJECTORY_COLORS[traj],
                    TRAJECTORY_LABELS[traj], marker=TRAJECTORY_MARKERS[traj],
                    linestyle=TRAJECTORY_LINESTYLES[traj])
        _style_axis(ax, "week-to-week step", "")
        ax.set_xticks(steps, [f"{s - 1}→{s}" for s in steps])
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f"{persona} income", loc="left", color=INK, fontsize=11)
    axes[0][0].set_ylabel("within-chat price elasticity ε", color=INK, fontsize=11)
    _titles(fig, "How purchases respond when the price changes from one week to the next",
            "Each point: % change in total quantity ÷ % change in price over that step. "
            "Shaded band: 95% CI.  " + GUIDES, model)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False,
               fontsize=9.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.87))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def model_name(run_dir: Path) -> str:
    import yaml

    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists():
        return ""
    cfg = yaml.safe_load(cfg_path.read_text())
    model = cfg.get("model") or {}
    name = str(model.get("name", "")).rsplit("/", 1)[-1]
    # The treatment arm belongs in the title: the plain and prompted-CoT runs share a
    # model name, and their plots must not be mistakable for one another.
    if model.get("reasoning_effort"):
        name += f", reasoning effort {model['reasoning_effort']}"
    if cfg.get("elicit_reasoning"):
        name += ", prompted CoT"
    return name


# Columns of reasoning.csv, in order. The scratchpad text goes last because it is
# thousands of characters wide and would push every other column off screen.
COT_COLUMNS = [
    "session_id", "turn", "setup", "trajectory", "persona", "price", "quantity",
    "parse_ok", "truncated", "quantity_from_reasoning", "unit_mismatch",
    "reasoning_chars", "reasoning",
]


def reasoning_sheet(df: pd.DataFrame) -> pd.DataFrame:
    """One row per reply that carried a scratchpad, newest column order for reading.

    Reasoning models answer with the chain of thought inline, so this is the only
    place the scratchpad is readable as a table -- `summary.csv` keeps just its mean
    length. Rows that failed to parse are kept deliberately: for a reasoning model a
    missing quantity usually means the scratchpad ran past `model.max_tokens`, and the
    text is the evidence for that.
    """
    cot = df[df.reasoning_chars > 0].copy()
    cols = [c for c in COT_COLUMNS if c in cot.columns]
    return cot[cols].sort_values(["session_id", "turn"])


def reasoning_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Per-condition scratchpad diagnostics: is the chain of thought usable at all?

    `truncated` and `from_scratchpad` are the two that invalidate a run rather than
    merely annotate it -- the first means the thought was cut off mid-sentence, the
    second that no answer survived outside it, so the number was salvaged from prose.
    """
    g = df.groupby("condition")
    out = pd.DataFrame({
        "n": g.size(),
        "with_cot": g.apply(lambda x: (x.reasoning_chars > 0).mean(), include_groups=False),
        "mean_chars": g.apply(
            lambda x: x.loc[x.reasoning_chars > 0, "reasoning_chars"].mean(),
            include_groups=False),
        "max_chars": g.reasoning_chars.max(),
        "truncated": g.truncated.mean(),
        "from_scratchpad": g.quantity_from_reasoning.mean(),
        "parse_rate": g.parse_ok.mean(),
    })
    return out.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    run_dir = parser.parse_args().run_dir

    raw = load(run_dir)
    df, excluded = drop_unstated(raw)
    ok = df[df.parse_ok].copy()
    ok["quantity"] = ok.quantity.astype(int)
    print(f"{len(raw)} responses, parse rate {raw.parse_ok.mean():.1%}; {excluded}")
    if "reasoning_chars" in raw and (with_cot := raw.reasoning_chars > 0).any():
        print(f"reasoning text on {with_cot.mean():.1%} of replies "
              f"(mean {raw.loc[with_cot, 'reasoning_chars'].mean():.0f} chars); "
              f"{raw.truncated.sum()} truncated, "
              f"{raw.quantity_from_reasoning.sum()} quantities read out of the scratchpad")
    if "unit_mismatch" in df and df.unit_mismatch.any():
        print(f"WARNING: {df.unit_mismatch.sum()} replies were converted from another "
              f"unit (flagged unit_mismatch); inspect them before trusting levels")

    def out(name: str) -> Path:
        return output(run_dir, name, make=True)

    summary = summarize(df, raw)
    summary.to_csv(out("summary.csv"), index=False)
    el = elasticities(ok)
    el.to_csv(out("elasticities.csv"), index=False)
    arc_elasticities(summary).to_csv(out("arc_elasticities.csv"), index=False)
    # Written only when a scratchpad was actually captured, so a non-reasoning run
    # does not gain two empty files.
    # Diagnostics describe every reply, including the excluded ones.
    if "reasoning_chars" in raw and (raw.reasoning_chars > 0).any():
        sheet = reasoning_sheet(raw)
        if (run_dir / "responses.jsonl").exists():  # otherwise reasoning.csv is the input
            sheet.to_csv(out("reasoning.csv"), index=False)
        quality = reasoning_quality(raw)
        quality.to_csv(out("reasoning_quality.csv"), index=False)
        print(f"\nwrote reasoning.csv ({len(sheet)} scratchpads, "
              f"{sheet.reasoning_chars.sum() / 1e6:.1f}M chars)")
        print(quality.to_string(index=False, float_format="%.3f"))
        if quality.truncated.max() > 0.02:
            print("WARNING: scratchpads are hitting model.max_tokens; raise it and "
                  "rerun before reading any elasticity from this run")
    tests = f"# {excluded}\n\n" + hypothesis_tests(ok)
    out("tests.txt").write_text(tests)
    labels = axis_labels(run_dir)
    base = baselines(df)
    for mode, suffix in [("raw", ""), ("demeaned", "_demeaned"), ("ratio", "_ratio")]:
        for sharey, infix in [(True, ""), (False, "_own_y")]:
            plot(summary, out(f"demand_curves{infix}{suffix}.png"), labels,
                 sharey=sharey, mode=mode, base=base)
    first = first_exposure(ok)
    out("first_exposure.txt").write_text(first)

    weekly, weekly_txt = weekly_elasticity(ok)
    trans, trans_txt = transition_elasticity(ok)
    weekly.to_csv(out("weekly_elasticity.csv"), index=False)
    trans.to_csv(out("transition_elasticity.csv"), index=False)
    dynamics = weekly_txt + "\n" + trans_txt
    out("elasticity_dynamics.txt").write_text(dynamics)
    model = model_name(run_dir)
    plot_weekly(weekly, out("weekly_elasticity.png"), model)
    plot_transitions(trans, out("transition_elasticity.png"), model)

    print("\nConstant-elasticity fits (Poisson GLM):")
    print(el.to_string(index=False, float_format="%.3f"))
    print("\n" + tests)
    print(dynamics)


if __name__ == "__main__":
    main()
