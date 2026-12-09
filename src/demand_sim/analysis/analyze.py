"""Fit demand curves and price elasticities from a run's replies (see `load`).

Usage:
    python -m demand_sim.analysis.analyze results/qwen3-8b-think

Writes summary.csv, elasticities.csv, arc_elasticities.csv, tests.txt,
first_exposure.txt and the demand_curves*.png family (raw, _demeaned and _ratio,
each with a shared and an _own_y y-axis) into the run directory, plus the
week-by-week elasticity analysis: weekly_elasticity.{csv,png} (cross-sectional,
random trajectory), transition_elasticity.{csv,png} (within-chat, step t-1 -> t)
and elasticity_dynamics.txt (their tests), and spend_anchor.{csv,txt} (does a week's
purchase remember week 1's or last week's dollar spend?).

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
from .style import (FIGURE_RC, MUTED, PERSONA_COLORS, PERSONAS, SINGLE_TURN_COLOR,
                    TRAJECTORY_COLORS, TRAJECTORY_LINESTYLES, TRAJECTORY_MARKERS,
                    elasticity_guides, label_axes, marks, panel_title)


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
    """Unit-aware plot labels, read from the config the run saved alongside itself.

    Units are abbreviated to match the cross-run figures, "price (¢/oz)" and
    "mean quantity (oz)": the abbreviation is the shortest quantity alias, and a price
    phrase "cents per <alias>" becomes "¢/<abbreviation>" ("dollars per <alias>",
    "$/<abbreviation>"). Only the labels change; the config's wording is what the
    prompts use and is left alone.
    """
    import yaml

    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists():
        return "price", "mean quantity"
    cfg = yaml.safe_load(cfg_path.read_text())
    units = cfg.get("units") or {}
    unit = units.get("quantity_unit", "units")
    aliases = [unit] + list(units.get("quantity_aliases") or [])
    short = min(aliases, key=len)
    price = units.get("price_phrase", "price")
    words = price.split()
    symbol = {"cents": "¢", "cent": "¢", "dollars": "$", "dollar": "$"}
    if len(words) == 3 and words[0] in symbol and words[1] == "per" and words[2] in aliases:
        price = f"{symbol[words[0]]}/{short}"
    return f"price ({price})", f"mean quantity ({short})"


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
    """Per cell: quantity stats over the replies kept, parse rate over every reply asked.

    The modal answer and its share show when one repeated answer drives a cell's mean
    (e.g. a single huge quantity at one price); zero_share counts replies buying nothing.
    """
    keys = ["condition", "persona", "price"]
    aggs = dict(mean_q=("quantity", "mean"), sd_q=("quantity", "std"), n=("quantity", "size"),
                median_q=("quantity", "median"),
                modal_q=("quantity", lambda q: q.mode().iloc[0] if len(q) else np.nan),
                modal_share=("quantity", lambda q: (q == q.mode().iloc[0]).mean()
                             if len(q) else np.nan),
                zero_share=("quantity", lambda q: (q == 0).mean()))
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


def demand_shape(summary: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Does each demand curve slope down, and where it rises with price, is the rise real?

    One row per condition x persona over the conditions with more than one price.
    `rises`: mean quantity goes up somewhere between adjacent prices. For every such
    step, a two-sided Welch t-test on the two cells' means (from summary.csv's sd_q and
    n); `p_rise` and `step` are the most significant one, `significant` is p < alpha.
    The test assumes independent replies, which holds in single-turn (one chat per
    reply) but not multi-turn (a chat answers at several prices), so multi-turn rows
    get the count only, p left blank.
    """
    rows = []
    for (cond, persona), g in summary.groupby(["condition", "persona"]):
        g = g.sort_values("price")
        if g.price.nunique() < 2:
            continue
        best = (np.nan, "", np.nan)  # (p, step, relative rise)
        steps = list(zip(g.itertuples(), g.iloc[1:].itertuples()))
        rises = [(a, b) for a, b in steps if b.mean_q > a.mean_q]
        if cond == "single_turn":
            for a, b in rises:
                va, vb = a.sd_q ** 2 / a.n, b.sd_q ** 2 / b.n
                se = np.sqrt(va + vb)
                df = (va + vb) ** 2 / (va ** 2 / (a.n - 1) + vb ** 2 / (b.n - 1))
                p = 2 * stats.t.sf((b.mean_q - a.mean_q) / se, df)
                if not p >= best[0]:  # also replaces the initial NaN
                    best = (p, f"{a.price:g}->{b.price:g}", b.mean_q / a.mean_q - 1)
        rows.append({"condition": cond, "persona": persona, "rises": bool(rises),
                     "n_rising_steps": len(rises), "step": best[1],
                     "rise": best[2], "p_rise": best[0],
                     "significant": bool(best[0] < alpha)})
    return pd.DataFrame(rows)


def hypothesis_tests(ok: pd.DataFrame) -> str:
    out = []

    def section(title, res=None, terms=()):
        out.append(f"\n== {title} ==")
        if res is None:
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

    # H1 again on the random path alone: its prices come in no order, so the contrast
    # with single-turn is not confounded by a steadily rising or falling price.
    rnd = ok[(ok.setup == "single_turn") | (ok.trajectory == "random")]
    for persona, g in rnd.groupby("persona"):
        if g.setup.nunique() == 2 and g.price.nunique() >= 2:
            res = poisson_fit("quantity ~ np.log(price) * C(setup, Treatment('single_turn'))", g)
            section(f"H1 single-turn vs random path only [{persona}] "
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


def condition_label(cond: str) -> str:
    """'multi_turn/random' -> 'random', 'single_turn' -> 'single-turn'."""
    return cond.removeprefix("multi_turn/").replace("single_turn", "single-turn")


def condition_style(cond: str, one_price: bool = False) -> dict:
    """A condition's line: single-turn gray and hollow, a multi-turn path in its color."""
    if cond == "single_turn":
        return dict(marker="o", linestyle="none" if one_price else "-",
                    **marks(SINGLE_TURN_COLOR, single_turn=True))
    traj = cond.split("/", 1)[-1]
    return dict(marker=TRAJECTORY_MARKERS.get(traj, "o"),
                linestyle="none" if one_price else TRAJECTORY_LINESTYLES.get(traj, "-"),
                **marks(TRAJECTORY_COLORS.get(traj, MUTED)))


@plt.rc_context(FIGURE_RC)
def plot(summary: pd.DataFrame, path: Path, labels: tuple[str, str] = ("price", "mean quantity"),
         sharey: bool = True, mode: str = "raw",
         base: dict[str, tuple[float, float, float]] | None = None, dpi: int = 200) -> None:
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
    fig, axes = plt.subplots(1, len(personas), figsize=(4.6 * len(personas), 3.4),
                             sharey=sharey, squeeze=False)
    for ax, persona in zip(axes[0], personas):
        title = f"{persona} income"
        if mode != "raw":
            p0, q0, q0_se = base[persona]
            title += f"   q0 = {q0:,.0f} ± {q0_se:,.0f} at P = {p0:g}"
        for cond, g in summary[summary.persona == persona].groupby("condition"):
            g = g.sort_values("price")
            y, se = g.mean_q, g.sd_q / np.sqrt(g.n)
            if mode == "demeaned":
                y = y - q0
            elif mode == "ratio":
                y, se = y / q0, se / q0
            ax.errorbar(g.price, y, yerr=se, capsize=3, label=condition_label(cond),
                        **condition_style(cond, one_price=g.price.nunique() == 1))
        ylabel = labels[1]
        if mode == "demeaned":
            ax.axhline(0, color=MUTED, linewidth=0.9)
            ylabel = f"{labels[1]} − q0"
        elif mode == "ratio":
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            px = np.array([summary.price.min(), summary.price.max()], dtype=float)
            for eps, ls in [(0, ":"), (-1, "--")]:
                ax.plot(px, (px / p0) ** eps, color=MUTED, linestyle=ls, linewidth=0.9,
                        label=f"ε = {eps} through q0")
            ax.set_xticks(sorted(summary.price.unique()))
            ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ylabel = f"{labels[1]} / q0 (log)"
        label_axes(ax, labels[0], ylabel)
        panel_title(ax, title)
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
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

    def fit_line(label, data):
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


ANCHOR_MODELS = {
    "level": "quantity ~ log_p",
    "week1": "quantity ~ log_p + log_q1 + log_p1",
    "week1+lag": "quantity ~ log_p + log_q1 + log_p1 + log_q_lag + log_p_lag",
}
ANCHOR_TERMS = ["log_p", "log_q1", "log_p1", "log_q_lag", "log_p_lag"]
ANCHOR_FOLDS = 5
SAME_SPEND = 0.02  # spends within 2% of each other count as the same dollar amount


def _cv_deviance(formula: str, data: pd.DataFrame) -> float:
    """Mean out-of-sample Poisson deviance per row, folds keyed on session identity
    (stable_int) so whole chats are held out and the split never depends on row order."""
    from ..experiment.run import stable_int

    fold = data.session_id.map(lambda s: stable_int("anchor-cv", s) % ANCHOR_FOLDS)
    total = 0.0
    for k in range(ANCHOR_FOLDS):
        train, test = data[fold != k], data[fold == k]
        if test.empty or train.session_id.nunique() < MIN_CLUSTERS:
            return np.nan
        try:
            mu = smf.poisson(formula, train).fit(disp=False).predict(test).to_numpy()
        except Exception:  # singular design, e.g. every reply at the persona's budget
            return np.nan
        y, mu = test.quantity.to_numpy(float), np.clip(mu, 1e-9, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            ylogy = np.where(y > 0, y * np.log(y / mu), 0.0)
        total += 2 * np.sum(ylogy - (y - mu))
    return total / len(data)


def spend_anchor(ok: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Does this week's purchase remember week 1, last week, or neither?

    The follow-up proposed in docs/findings/FIRST_EXPOSURE.md. Weeks 2-6 of the
    inflationary, deflationary and random paths, three nested Poisson GLMs clustered by
    session:

        level      log E[q_t] = a + eps*log P_t
        week1      ... + b1*log q_1 + g1*log P_1
        week1+lag  ... + bL*log q_{t-1} + gL*log P_{t-1}

    With no memory (the mock), b and g are 0 and adding them does not help out of sample.
    A model that keeps a fixed dollar amount from week 1 gives b1 = g1 = 1, eps = -1; one
    that carries LAST week's dollar amount forward gives bL = gL = 1 and, with the lag in,
    b1 = g1 = 0. Compare models by `cv_deviance` (5-fold, whole sessions held out; lower
    is better), not by in-sample fit, since the larger models always fit better in sample.

    Week 1 and the lag are joined on session and turn (never shifted). A session whose
    week-1 or lagged quantity is 0 has no log and is dropped; the count is reported.
    Also reported per persona: how often this week's dollar spend is within SAME_SPEND of
    week 1's or last week's, and the modal spend, which shows a fixed-budget rule directly.
    """
    d, n_zero, n_sessions = anchor_panel(ok)
    rows = []
    for persona in sorted(d.persona.unique()):
        for sample in ("random", "all dynamic"):
            g = d[d.persona == persona]
            if sample == "random":
                g = g[g.trajectory == "random"]
            for model, formula in ANCHOR_MODELS.items():
                res = poisson_fit(formula, g)
                row = {"persona": persona, "sample": sample, "model": model, "n": len(g),
                       "sessions": g.session_id.nunique(),
                       "cv_deviance": _cv_deviance(formula, g) if res is not None else np.nan}
                for t in ANCHOR_TERMS:
                    if res is not None and t in res.params:
                        row[t], row[f"{t}_se"] = res.params[t], res.bse[t]
                rows.append(row)
    table = pd.DataFrame(rows)

    out = [f"Weeks 2-6, inflationary/deflationary/random; {n_zero} of {n_sessions} "
           f"sessions dropped for a zero week-1 or lagged quantity.",
           "No memory: every b, g = 0. Fixed week-1 dollars: b1 = g1 = 1. Last week's "
           "dollars carried forward: bL = gL = 1 and b1 = g1 = 0 once the lag is in.",
           "cv_deviance: 5-fold out-of-sample Poisson deviance per row, lower is better."]
    if len(table):
        cols = ["persona", "sample", "model", "cv_deviance"] + [
            c for c in ANCHOR_TERMS + [f"{t}_se" for t in ANCHOR_TERMS] if c in table]
        out.append(table[cols].to_string(index=False, float_format="%.3f"))

    out.append("\n== Dollar spend this week vs week 1 and last week "
               f"(within {SAME_SPEND:.0%}) ==")
    for persona, g in d.groupby("persona"):
        cents = g.spend.round(2)
        mode = cents.mode()
        out.append(
            f"  [{persona}] n = {len(g)}: same spend as week 1 {g.same_spend_week1.mean():.1%}, "
            f"as last week {g.same_spend_lag.mean():.1%}; same quantity as last week "
            f"{g.same_quantity_lag.mean():.1%}"
            + (f"; modal spend ${mode.iloc[0] / 100:,.2f} "
               f"({np.mean(cents == mode.iloc[0]):.1%})" if len(mode) else ""))

    # Week by week on the random path, whose price moves either way: how often the
    # dollar amount is held, and how often it is raised after the price falls. A low
    # held share in one week is what pulls that week's elasticity away from -1.
    rnd = d[d.trajectory == "random"]
    if len(rnd):
        out.append(f"\n== Random path, by week: spend held within {SAME_SPEND:.0%} of last "
                   "week; raised >10% after a price fall ==")
        fell = rnd.price < rnd.prev_price
        raised = (rnd.spend > 1.1 * rnd.spend_lag).astype(float).where(fell)
        by = rnd.assign(held=rnd.same_spend_lag, fell=fell, raised_after_fall=raised)
        tab = (by.groupby(["persona", "turn"])
               .agg(n=("held", "size"), held=("held", "mean"), price_fell=("fell", "sum"),
                    raised_after_fall=("raised_after_fall", "mean")))
        out.append(tab.to_string(float_format="%.3f"))
    return table, "\n".join(out).strip() + "\n"


def anchor_panel(ok: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """The rows `spend_anchor` fits, shared with the figure that plots them.

    Weeks 2-6 of the dynamic paths, each joined (on session and turn, never shifted) to
    its own week 1 and previous week. Sessions with a zero week-1 or lagged quantity are
    dropped, since they have no log. Adds the logs, the dollar spend (in cents) of this
    week, week 1 and last week, and whether this week repeats either spend within
    SAME_SPEND or repeats last week's quantity. Returns (rows, sessions dropped, sessions).
    """
    mt = ok[(ok.setup == "multi_turn") & ok.trajectory.isin(DYNAMIC_TRAJECTORIES)]
    week1 = mt[mt.turn == 1][["session_id", "price", "quantity"]].rename(
        columns={"price": "p1", "quantity": "q1"})
    d = with_previous_week(mt).merge(week1, on="session_id")
    d = d[(d.turn > 1) & d.prev_quantity.notna()]
    zero = set(d.loc[(d.q1 <= 0) | (d.prev_quantity <= 0), "session_id"])
    n_sessions = d.session_id.nunique()
    d = d[~d.session_id.isin(zero)]
    d = d.assign(
        log_p=np.log(d.price), log_p1=np.log(d.p1), log_q1=np.log(d.q1),
        log_p_lag=np.log(d.prev_price), log_q_lag=np.log(d.prev_quantity),
        spend=d.price * d.quantity, spend1=d.p1 * d.q1,
        spend_lag=d.prev_price * d.prev_quantity)
    return d.assign(
        same_spend_week1=np.abs(d.spend / d.spend1 - 1) <= SAME_SPEND,
        same_spend_lag=np.abs(d.spend / d.spend_lag - 1) <= SAME_SPEND,
        same_quantity_lag=d.quantity == d.prev_quantity), len(zero), n_sessions


# Rule-based strategy labels, read off the numbers alone (no judge). A pattern "fits" a
# reply when its quantity is what that rule would produce; several can fit at once.
OUNCES_PER_POUND = 16
ROUND_OUNCES = 50  # a multiple of 50 oz (100, 250, 500...) or of a whole pound is round
BEHAVIOR_LABELS = ("budget_division", "repeat_prior_quantity", "round_number",
                   "ambiguous", "none")


def behavior_strategy(ok: pd.DataFrame) -> pd.DataFrame:
    """Which of the judge's three main strategies each reply's numbers are consistent with.

    Patterns (prices are cents per ounce, so a spend of q*P/100 dollars):
      held_spend       weeks 2+: spend within SAME_SPEND of last week's
      whole_dollars    q is what a whole-dollar amount divided by the price gives,
                       i.e. |q - 100X/P| < 1 for the nearest whole X >= $1
      repeat_quantity  weeks 2+: q equals last week's quantity
      round_quantity   q > 0 is a whole number of pounds or a multiple of 50 oz
    Families, matching panel (a) of fig_mechanism: held_spend or whole_dollars ->
    budget_division; repeat_quantity -> repeat_prior_quantity; round_quantity ->
    round_number. `label` is the one family that fits, "ambiguous" if several do, "none"
    if none does. When the price did not change, repeating the quantity IS repeating the
    spend, so every constant-path week after the first is ambiguous by construction.
    Last week joins on turn - 1 (with_previous_week), never a shift.
    """
    d = with_previous_week(ok)
    q, p = d.quantity.astype(float), d.price.astype(float)
    has_prev = (d.setup == "multi_turn") & d.prev_quantity.notna()
    spend, prev_spend = q * p, d.prev_quantity * d.prev_price
    dollars = np.round(spend / 100)
    d["held_spend"] = has_prev & (prev_spend > 0) & (np.abs(spend / prev_spend - 1) <= SAME_SPEND)
    d["whole_dollars"] = (dollars >= 1) & (np.abs(q - 100 * dollars / p) < 1)
    d["repeat_quantity"] = has_prev & (q == d.prev_quantity)
    d["round_quantity"] = (q > 0) & ((q % OUNCES_PER_POUND == 0) | (q % ROUND_OUNCES == 0))
    fam = pd.DataFrame({"budget_division": d.held_spend | d.whole_dollars,
                        "repeat_prior_quantity": d.repeat_quantity,
                        "round_number": d.round_quantity})
    n = fam.sum(axis=1)
    d["label"] = np.where(n == 0, "none", np.where(n > 1, "ambiguous", fam.idxmax(axis=1)))
    d["fits"] = fam.apply(lambda r: "+".join(k for k in fam.columns if r[k]), axis=1)
    return d


def _series(ax, x, y, lo, hi, color, label, marker="o", linestyle="-"):
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0, zorder=2)
    ax.plot(x, y, linewidth=1.8, marker=marker, markersize=5.5, linestyle=linestyle,
            label=label, zorder=3, **marks(color))


def _ylim(table: pd.DataFrame) -> tuple[float, float]:
    """Room for every CI band, and always for the 0 and -1 guides."""
    lo, hi = min(table.ci_low.min(), -1.1), max(table.ci_high.max(), 0.1)
    return lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)


@plt.rc_context(FIGURE_RC)
def plot_weekly(weekly: pd.DataFrame, path: Path) -> None:
    """Week on x, eps_t on y (random path), one line per persona with its 95% CI band."""
    if weekly.empty:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    personas = in_persona_order(weekly.persona.unique())
    for persona in personas:
        g = weekly[weekly.persona == persona].sort_values("turn")
        _series(ax, g.turn, g.elasticity, g.ci_low, g.ci_high,
                PERSONA_COLORS.get(persona, MUTED), f"{persona} income")
    elasticity_guides(ax)
    label_axes(ax, "week", "price elasticity ε")
    ax.set_xticks(sorted(weekly.turn.unique()))
    ax.set_xlim(weekly.turn.min() - 0.3, weekly.turn.max() + 0.3)
    ax.set_ylim(*_ylim(weekly))
    # Legend below the axes: inside, it lands on whichever CI band reaches that corner.
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=len(personas),
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@plt.rc_context(FIGURE_RC)
def plot_transitions(trans: pd.DataFrame, path: Path) -> None:
    """One panel per persona: step t-1 -> t on x, within-chat eps on y, one line per path."""
    if trans.empty:
        return
    personas = in_persona_order(trans.persona.unique())
    fig, axes = plt.subplots(1, len(personas), figsize=(4.6 * len(personas), 3.4),
                             sharey=True, squeeze=False)
    steps = sorted(trans.turn.unique())
    for ax, persona in zip(axes[0], personas):
        for traj in DYNAMIC_TRAJECTORIES:
            g = trans[(trans.persona == persona) & (trans.trajectory == traj)].sort_values("turn")
            if g.empty:
                continue
            _series(ax, g.turn, g.elasticity, g.ci_low, g.ci_high, TRAJECTORY_COLORS[traj],
                    traj, marker=TRAJECTORY_MARKERS[traj], linestyle=TRAJECTORY_LINESTYLES[traj])
        elasticity_guides(ax)
        label_axes(ax, "week-to-week step",
                   "transition elasticity" if ax is axes[0][0] else "")
        ax.set_xticks(steps, [f"{s - 1}→{s}" for s in steps])
        ax.set_ylim(*_ylim(trans))
        panel_title(ax, f"{persona} income")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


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
    plot_weekly(weekly, out("weekly_elasticity.png"))
    plot_transitions(trans, out("transition_elasticity.png"))
    anchor, anchor_txt = spend_anchor(ok)
    anchor.to_csv(out("spend_anchor.csv"), index=False)
    out("spend_anchor.txt").write_text(anchor_txt)

    print("\nConstant-elasticity fits (Poisson GLM):")
    print(el.to_string(index=False, float_format="%.3f"))
    print("\n" + tests)
    print(dynamics)
    print("\n== Spend anchor ==\n" + anchor_txt)


if __name__ == "__main__":
    main()
