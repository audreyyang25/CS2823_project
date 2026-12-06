"""Every cross-run figure: the paper's six and the three robustness figures.

    python -m demand_sim.analysis.figures            # -> results/figures/
    python -m demand_sim.analysis.figures <out_dir>

One function per figure. They read each run's analyze.py and judge outputs, plus
row-level replies (responses.jsonl, or reasoning.csv where the raw file is not
committed) with the same exclusions as the fits. results/figures/README.md maps each
file to its function.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..experiment.config import ExperimentConfig
from ..layout import output
from .analyze import (SAME_SPEND, anchor_panel, axis_labels, demand_shape, drop_unstated,
                      excluded_keys, load, plot, poisson_fit)
from .runs import load_runs
from .style import (FIGURE_RC, PERSONAS, label_axes, panel_title,
                    ARM_MARKERS, FAMILY_COLORS, GRID, INK, MUTED, OTHER_COLOR, PERSONA_COLORS,
                    REASONING_LINESTYLES, STRATEGY_COLORS, TRAJECTORY_COLORS,
                    TRAJECTORY_LINESTYLES, TRAJECTORY_MARKERS, TRAJECTORIES, marks)

RESULTS = Path(__file__).resolve().parents[3] / "results"

# The two figure families were drawn with different base styles; each keeps its own.
PAPER_RC = FIGURE_RC
ROBUSTNESS_RC = {"font.size": 9, "font.family": "sans-serif", "axes.edgecolor": MUTED,
                 "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK}

PCOL, TCOL, TMARK, TLS = (PERSONA_COLORS, TRAJECTORY_COLORS, TRAJECTORY_MARKERS,
                          TRAJECTORY_LINESTYLES)
TRAJ = list(TRAJECTORIES)

# Every figure lists the arms top to bottom in results/runs.yaml order (a test enforces
# its rule: GPT first, Qwen3 by size, reasoning before no reasoning within a model),
# with a divider wherever the model changes.
ARMS = load_runs(RESULTS)
LABELS = [f"{r.label} (lead)" if r.role == "lead" else r.label for r in ARMS]
LEAD_RUN = next(r for r in ARMS if r.role == "lead")
LEAD = LEAD_RUN.path
DIVIDERS = [k for k in range(1, len(ARMS)) if ARMS[k].model != ARMS[k - 1].model]


def family(run):
    return "qwen" if run.is_qwen else "gpt"


def arm_style(run, runs):
    """Color by model family; a marker of its own, by position in `runs`."""
    return dict(color=FAMILY_COLORS[family(run)], marker=ARM_MARKERS[runs.index(run)])


PANELS = [
    ("multi_turn/random", "low", "Multi-turn, random prices\nlow income"),
    ("multi_turn/random", "high", "Multi-turn, random prices\nhigh income"),
    ("single_turn", "low", "Single-turn\nlow income"),
    ("single_turn", "high", "Single-turn\nhigh income"),
]
GAP = 0.8  # extra vertical space between the Qwen block and the OpenAI block


# ------------------------------------------------------------------ shared helpers
def mean_ci(v):
    v = np.asarray(v, float)
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    return m, m - 1.96 * se, m + 1.96 * se


def logy(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mt.NullFormatter())


def save(fig, out: Path, name: str, dpi: int = 220):
    fig.savefig(out / f"{name}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def judged(run):
    """A run's judge labels, minus the replies the analysis excludes."""
    out = pd.read_csv(output(run.path, "judgements.csv"))
    bad = excluded_keys(run.path)
    return out[[x not in bad for x in zip(out.session_id, out.turn)]]


def lead_multi_turn():
    lead, _ = drop_unstated(load(LEAD))
    ok = lead[lead.parse_ok & lead.quantity.notna()]
    return ok[ok.setup == "multi_turn"].copy()


def h2(run):
    """Deflationary-vs-inflationary (coef, se, p) per persona, from the run's tests.txt."""
    txt = (output(run.path, "tests.txt")).read_text(encoding="utf8")
    out = {}
    for sec in re.split(r"\n(?===)", txt):
        if sec.strip().startswith("== H2"):
            who = re.search(r"\[(\w+)\]", sec).group(1)
            m = re.search(r"deflationary\]\s+(\S+)\s+(\S+)\s+(\S+)", sec)
            out[who] = tuple(float(x) for x in m.groups())
    return out


# ------------------------------------------------------------------ paper figures
DEMAND_CURVES_RUN = "gpt-4o-mini-direct"


def fig_demand_curves(out: Path):
    """The example demand curves (gpt-4o-mini, no reasoning; mean ± SE): the run's own
    demand_curves_own_y.png, drawn at poster resolution (400 dpi, ~230 ppi at 16 in)."""
    run = next(r for r in ARMS if r.dir == DEMAND_CURVES_RUN)
    summary = pd.read_csv(output(run.path, "summary.csv"))
    plot(summary, out / "demand_curves.png", axis_labels(run.path), sharey=False, dpi=400)


def demand_shape_table(out: Path):
    """Not a figure: analyze.demand_shape for every arm, written to demand_shape.csv, with
    the counts the paper quotes in demand_shape.txt (single-turn curves that rise with
    price, and how many rises are significant; multi-turn curves that slope down)."""
    tab = pd.concat([demand_shape(pd.read_csv(output(r.path, "summary.csv")))
                     .assign(arm=r.label) for r in ARMS], ignore_index=True)
    tab = tab[["arm"] + [c for c in tab.columns if c != "arm"]]
    tab.to_csv(out / "demand_shape.csv", index=False)
    st = tab[tab.condition == "single_turn"]
    mt_ = tab[tab.condition.isin([f"multi_turn/{t}" for t in
                                  ("inflationary", "deflationary", "random")])]
    sig = st[st.significant].sort_values("p_rise")
    lines = [
        "Demand-curve shape, every arm (analyze.demand_shape on each summary.csv).",
        f"Single-turn curves where demand rises somewhere as price rises: "
        f"{st.rises.sum()}/{len(st)}",
        f"  ... with a significant rise (Welch t, adjacent prices, p < 0.05): "
        f"{len(sig)}/{len(st)}; also below 0.05/5 (Bonferroni over a curve's 5 steps): "
        f"{(sig.p_rise < 0.01).sum()}",
    ]
    lines += [f"    {r.arm}, {r.persona}: {r.step}¢, {r.rise:+.0%}, p = {r.p_rise:.2g}"
              for r in sig.itertuples()]
    lines.append(f"Multi-turn curves (inflationary, deflationary, random) that never rise: "
                 f"{(~mt_.rises).sum()}/{len(mt_)}")
    lines += [f"    rises: {r.arm}, {r.persona}, {r.condition}"
              for r in mt_[mt_.rises].itertuples()]
    (out / "demand_shape.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


def fig_sensitivity_weekly(out: Path, vertical: bool = False):
    """Single-turn vs week-by-week elasticity, lead model: personas side by side, or
    stacked (`vertical`, for a single-column layout)."""
    el_lead = pd.read_csv(output(LEAD, "elasticities.csv"))
    weekly = pd.read_csv(output(LEAD, "weekly_elasticity.csv"))
    if vertical:
        fig, axes = plt.subplots(2, 1, figsize=(4.8, 5.6), sharex=True, sharey=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
    for ax, persona in zip(axes, ["low", "high"]):
        c = PCOL[persona]
        st = el_lead[(el_lead.condition == "single_turn") & (el_lead.persona == persona)].iloc[0]
        ax.errorbar([0], [st.elasticity], yerr=[[st.elasticity - st.ci_low], [st.ci_high - st.elasticity]],
                    fmt="o", markersize=6, capsize=3, zorder=3, **marks(c, single_turn=True))
        ax.axvspan(-0.45, 0.45, color=GRID, alpha=0.5, zorder=0, linewidth=0)
        w = weekly[weekly.persona == persona].sort_values("turn")
        ax.fill_between(w.turn, w.ci_low, w.ci_high, color=c, alpha=0.15, linewidth=0, zorder=2)
        ax.plot(w.turn, w.elasticity, marker="o", linewidth=2, markersize=6, zorder=3, **marks(c))
        ax.axhline(0, color=MUTED, linewidth=0.9)
        ax.axhline(-1, color=MUTED, linewidth=0.9, linestyle="--")
        ax.set_xticks(range(0, 7), ["single\nturn"] + [f"wk {t}" for t in range(1, 7)])
        ax.set_xlim(-0.6, 6.4)
        label_axes(ax, "", "price elasticity ε" if vertical or persona == "low" else "")
        panel_title(ax, f"{persona} income")
    save(fig, out, "sensitivity_weekly_vertical" if vertical else "sensitivity_weekly")


def fig_sensitivity_weekly_vertical(out: Path):
    """fig_sensitivity_weekly with the personas stacked."""
    fig_sensitivity_weekly(out, vertical=True)


def fig_path_ratio(out: Path):
    """Quantity relative to the fitted demand curve, by week and path, lead model."""
    mtd = lead_multi_turn()
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 4.6), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [1, 2.4]})
    for j, persona in enumerate(["low", "high"]):
        top, bot = axes[0, j], axes[1, j]
        g = mtd[mtd.persona == persona].copy()
        fitd = g[g.trajectory.isin(["inflationary", "deflationary", "random"])]
        fit = poisson_fit("quantity ~ np.log(price)", fitd).params
        a, eps = fit["Intercept"], fit["np.log(price)"]
        g["ratio"] = g.quantity / np.exp(a + eps * np.log(g.price))
        for traj in TRAJ:
            h = g[g.trajectory == traj]
            if traj != "random":
                p = h.groupby("turn").price.first()
                top.plot(p.index, p.values, marker=TMARK[traj], markersize=4,
                         linewidth=1.4, linestyle=TLS[traj],
                         **{**marks(TCOL[traj]), "markeredgewidth": 0})
            rows = [(t, *mean_ci(s.ratio)) for t, s in h.groupby("turn")]
            t, m, lo, hi = map(np.array, zip(*rows))
            bot.fill_between(t, lo, hi, color=TCOL[traj], alpha=0.13, linewidth=0, zorder=2)
            bot.plot(t, m, marker=TMARK[traj], linestyle=TLS[traj], markersize=5.5,
                     linewidth=1.9, label=traj, zorder=3, **marks(TCOL[traj]))
        bot.axhline(1, color=MUTED, linewidth=0.9)
        label_axes(top, ylabel="price (¢/oz)" if persona == "low" else "")
        top.set_yticks([3, 6, 10])
        panel_title(top, f"{persona} income")
        label_axes(bot, "week", r"$q \,/\, \hat q(P)$  (log)" if persona == "low" else "")
        logy(bot)
        bot.set_xticks(range(1, 7), [f"wk {t}" for t in range(1, 7)])
        bot.set_xlim(0.7, 6.3)
        bot.set_yticks([0.25, 0.5, 1, 2, 4])
        bot.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}×"))
    axes[1, 1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.align_ylabels(axes[:, 0])
    save(fig, out, "path_ratio")


def fig_path_premium(out: Path, vertical: bool = False):
    """Deflationary premium at identical prices, every arm; `vertical` is a portrait
    version (saves at about 6.2 x 6.0 in, for the poster) with the legend above the plot."""
    fig, ax = plt.subplots(figsize=(5.9, 6.6) if vertical else (6.2, 3.9))
    ys = np.arange(len(ARMS))[::-1].astype(float)
    for k, run in enumerate(ARMS):
        res = h2(run)
        for persona, off in [("low", 0.15), ("high", -0.15)]:
            coef, se, p = res[persona]
            lo, hi = np.exp(coef - 1.96 * se), np.exp(coef + 1.96 * se)
            y = ys[k] + off
            ax.plot([lo, hi], [y, y], color=PCOL[persona], linewidth=1.6, zorder=2)
            ax.plot(np.exp(coef), y, "o", color=PCOL[persona], markersize=5.5,
                    markeredgecolor="white", markeredgewidth=1, zorder=3,
                    label=f"{persona} income" if k == 0 else None)
    ax.axvline(1, color=MUTED, linewidth=0.9)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4, 8, 16], ["0.5×", "1×", "2×", "4×", "8×", "16×"])
    ax.xaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_yticks(ys, LABELS)
    for lbl, run in zip(ax.get_yticklabels(), ARMS):
        lbl.set_color(INK if run.reasoning != "none" else MUTED)
    for yb in [ys[k - 1] - 0.5 for k in DIVIDERS]:
        ax.axhline(yb, color=GRID, linewidth=0.8)
    ax.axhspan(ys[0] - 0.5, ys[0] + 0.5, color=GRID, alpha=0.45, zorder=0, linewidth=0)
    label_axes(ax, "deflationary ÷ inflationary quantity at the same price (log)", "", grid="x")
    if vertical:
        ax.set_ylim(ys[-1] - 0.6, ys[0] + 0.6)
        ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  ncol=2)
        save(fig, out, "path_premium_vertical")
    else:
        ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.93))
        save(fig, out, "path_premium")


def fig_path_premium_vertical(out: Path):
    """fig_path_premium in portrait."""
    fig_path_premium(out, vertical=True)


PREMIUM_BOOT = 2000  # bootstrap draws for the path-premium CIs


def _premium_logs(si, sd, price_i, price_d):
    """(log week-1 gap, log drift) from per-week spend summaries of the two paths.

    `si`, `sd` are arrays (..., weeks) of the inflationary and deflationary spend
    summary in week order; `price_i`, `price_d` the price each path shows each week.
    The drift averages, over the prices both paths reach, each path's change from its
    own week 1, so log gap + log drift is exactly the mean log spend ratio at equal prices.
    """
    pairs = [(i, list(price_d).index(p)) for i, p in enumerate(price_i) if p in list(price_d)]
    ii, dd = np.array([a for a, _ in pairs]), np.array([b for _, b in pairs])
    with np.errstate(divide="ignore", invalid="ignore"):
        week1 = np.log(sd[..., 0] / si[..., 0])
        drift = (np.log(sd[..., dd] / sd[..., [0]])
                 - np.log(si[..., ii] / si[..., [0]])).mean(axis=-1)
    return week1, drift


def _spend_matrix(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """One path's spend as a (chats x weeks) matrix, and the price of each week."""
    w = g.pivot_table(index="session_id", columns="turn", values="spend", aggfunc="first")
    w = w.reindex(columns=sorted(w.columns))
    return w.to_numpy(float), g.groupby("turn").price.first().reindex(w.columns).to_numpy(float)


def premium_parts(run) -> pd.DataFrame:
    """Split each persona's path premium into the week-1 spend gap and later drift.

    Mean dollar spend S per (path, week). At a price both paths reach, the inflationary
    chat in week i and the deflationary chat in week d, the quantity ratio is the spend
    ratio (the price cancels), and exactly

        log S_D(d)/S_I(i) = log S_D(1)/S_I(1)                      week-1 gap
                          + log S_D(d)/S_D(1) - log S_I(i)/S_I(1)   drift

    `total` and `drift` average over the shared prices with equal weights, so `total` is
    close to, not the same as, the H2 coefficient in path_premium.png (a Poisson fit
    with price fixed effects, which weights prices by quantity). `week1_qty` is the part
    of the week-1 gap not explained by the starting prices: 0 when both paths open with
    the same quantity, -log(10/3) when they open with the same dollars.

    `*_lo`, `*_hi`: 95% percentile bootstrap intervals, resampling whole chats within
    each path (PREMIUM_BOOT draws, fixed seed). `total_median` is the same premium from
    median instead of mean spend, which a few huge answers cannot move; it is infinite
    when a path's median spend is 0 in some week.
    """
    r, _ = drop_unstated(load(run.path))
    r = r[(r.setup == "multi_turn") & r.trajectory.isin(["inflationary", "deflationary"])
          & r.quantity.notna()]
    r = r.assign(spend=r.quantity * r.price / 100.0)
    rng = np.random.default_rng(0)
    rows = []
    for persona, g in r.groupby("persona"):
        assert (g.groupby(["trajectory", "turn"]).price.nunique() == 1).all()
        mi, pi = _spend_matrix(g[g.trajectory == "inflationary"])
        md, pdf = _spend_matrix(g[g.trajectory == "deflationary"])
        week1, drift = _premium_logs(np.nanmean(mi, 0), np.nanmean(md, 0), pi, pdf)
        mw1, mdr = _premium_logs(np.nanmedian(mi, 0), np.nanmedian(md, 0), pi, pdf)
        bi = np.nanmean(mi[rng.integers(0, len(mi), (PREMIUM_BOOT, len(mi)))], axis=1)
        bd = np.nanmean(md[rng.integers(0, len(md), (PREMIUM_BOOT, len(md)))], axis=1)
        bw1, bdr = _premium_logs(bi, bd, pi, pdf)
        row = dict(arm=run.label, persona=persona, week1=week1,
                   week1_price=np.log(pdf[0] / pi[0]),
                   week1_qty=week1 - np.log(pdf[0] / pi[0]),
                   drift=drift, total=week1 + drift, total_median=mw1 + mdr,
                   start_spend_infl=np.nanmean(mi[:, 0]), start_spend_defl=np.nanmean(md[:, 0]),
                   chats_infl=len(mi), chats_defl=len(md))
        for name, draws in [("week1", bw1), ("drift", bdr), ("total", bw1 + bdr)]:
            row[f"{name}_lo"], row[f"{name}_hi"] = np.nanpercentile(draws, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def path_spend(run) -> pd.DataFrame:
    """Mean and median dollar spend per persona, path and week on the two monotone
    paths: the numbers behind the worked example of the path premium."""
    r, _ = drop_unstated(load(run.path))
    r = r[(r.setup == "multi_turn") & r.trajectory.isin(["inflationary", "deflationary"])
          & r.quantity.notna()]
    r = r.assign(spend=r.quantity * r.price / 100.0)
    t = (r.groupby(["persona", "trajectory", "turn"])
         .agg(price=("price", "first"), mean_quantity=("quantity", "mean"),
              mean_spend=("spend", "mean"), median_spend=("spend", "median"),
              n=("spend", "size")).reset_index())
    return t.assign(arm=run.label)[["arm"] + list(t.columns)]


def fig_path_premium_parts(out: Path):
    """Where each arm's path premium comes from, as a waterfall per arm and persona: the
    upper bar is the gap in week-1 dollar spend between the two paths, the lower bar the
    drift after week 1, and the dot their sum with its 95% bootstrap interval. The
    dashed line marks 10/3, the gap when both paths open with the same quantity.
    Numbers in path_premium_parts.csv; the spend per path and week in path_spend.csv.
    Needs every arm's replies, including the Qwen3 no-thinking ones."""
    parts = pd.concat([premium_parts(run) for run in ARMS], ignore_index=True)
    parts.to_csv(out / "path_premium_parts.csv", index=False, float_format="%.4f")
    pd.concat([path_spend(run) for run in ARMS], ignore_index=True).to_csv(
        out / "path_spend.csv", index=False, float_format="%.4f")
    start_gap = parts.week1_price.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), sharey=True, sharex=True)
    ys = np.arange(len(ARMS))[::-1].astype(float)
    for ax, persona in zip(axes, PERSONAS):
        c = PCOL[persona]
        for k, run in enumerate(ARMS):
            p = parts[(parts.arm == run.label) & (parts.persona == persona)].iloc[0]
            y = ys[k]
            ax.barh(y + 0.17, p.week1, height=0.3, color=c, zorder=2)
            ax.barh(y - 0.17, p.drift, left=p.week1, height=0.3, color=c, alpha=0.4,
                    hatch="////", edgecolor="white", linewidth=0, zorder=2)
            ax.plot([p.total_lo, p.total_hi], [y - 0.17] * 2, color=INK, linewidth=1,
                    zorder=3)
            ax.plot(p.total, y - 0.17, "o", color=INK, markersize=5,
                    markeredgecolor="white", markeredgewidth=0.9, zorder=3)
        ax.axvline(0, color=MUTED, linewidth=0.9, zorder=1)
        ax.axvline(start_gap, color=MUTED, linewidth=0.9, ls=(0, (4, 3)), zorder=1)
        for yb in [ys[k - 1] - 0.5 for k in DIVIDERS]:
            ax.axhline(yb, color=GRID, linewidth=0.8)
        ax.axhspan(ys[0] - 0.5, ys[0] + 0.5, color=GRID, alpha=0.45, zorder=0, linewidth=0)
        ticks = [0.25, 0.5, 1, 2, 4, 8, 16]
        ax.set_xticks(np.log(ticks), [f"{t:g}×" for t in ticks])
        label_axes(ax, "deflationary ÷ inflationary (log)", "", grid="x")
        ax.set_title(f"{persona} income", fontsize=9, color=INK, loc="left")
    axes[0].set_yticks(ys, LABELS)
    for lbl, run in zip(axes[0].get_yticklabels(), ARMS):
        lbl.set_color(INK if run.reasoning != "none" else MUTED)
    axes[0].set_ylim(ys[-1] - 0.6, ys[0] + 0.6)
    lo, hi = min(parts.week1.min(), parts.total.min()), max(parts.week1.max(), parts.total.max())
    axes[0].set_xlim(min(lo, np.log(0.25)) - 0.15, max(hi, np.log(16)) + 0.15)
    axes[1].annotate("week-1 gap if\nprice ignored", (start_gap, ys[0] + 0.55), xytext=(4, 0),
                     textcoords="offset points", fontsize=7, color=MUTED, va="top")
    handles = [Patch(color=MUTED, label="week-1 spend gap"),
               Patch(facecolor=MUTED, alpha=0.4, hatch="////", edgecolor="white",
                     label="drift after week 1"),
               Line2D([], [], marker="o", ls="", color=INK, markeredgecolor="white",
                      label="premium (sum)")]
    fig.legend(handles=handles, frameon=False, fontsize=8, ncol=3, loc="lower center",
               bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout()
    save(fig, out, "path_premium_parts")


def last_price(run):
    """Previous-week-price coefficient (coef, se, p) per persona, from the run's
    elasticity_dynamics.txt: log E[q] = a_t + eps_t log P + g log P_{t-1}, random path,
    weeks 2+, SEs clustered by session (analyze.weekly_elasticity)."""
    txt = output(run.path, "elasticity_dynamics.txt").read_text(encoding="utf8")
    out = {}
    for sec in re.split(r"\n(?===)", txt):
        m = re.search(r"Previous week's price, weeks 2\+: (\S+) \(SE (\S+), p = (\S+)\)", sec)
        if m:
            who = re.search(r"\[(\w+)\]", sec).group(1)
            out[who] = tuple(float(x) for x in m.groups())
    return out


def fig_last_price(out: Path):
    """Does last week's price move this week's quantity? Every arm, random path.

    Companion to fig_path_premium: a path premium with a near-zero coefficient here
    is not a reaction to the previous price. fig_spend_memory shows what is carried
    over instead: last week's dollar spend."""
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    ys = np.arange(len(ARMS))[::-1].astype(float)
    for k, run in enumerate(ARMS):
        res = last_price(run)
        for persona, off in [("low", 0.15), ("high", -0.15)]:
            if persona not in res:
                continue
            coef, se, _ = res[persona]
            y = ys[k] + off
            ax.plot([coef - 1.96 * se, coef + 1.96 * se], [y, y], color=PCOL[persona],
                    linewidth=1.6, zorder=2)
            ax.plot(coef, y, "o", color=PCOL[persona], markersize=5.5,
                    markeredgecolor="white", markeredgewidth=1, zorder=3,
                    label=f"{persona} income" if k == 0 else None)
    ax.axvline(0, color=MUTED, linewidth=0.9)
    ax.set_xlim(-2.6, 1.0)
    ax.set_yticks(ys, LABELS)
    for lbl, run in zip(ax.get_yticklabels(), ARMS):
        lbl.set_color(INK if run.reasoning != "none" else MUTED)
    for yb in [ys[k - 1] - 0.5 for k in DIVIDERS]:
        ax.axhline(yb, color=GRID, linewidth=0.8)
    ax.axhspan(ys[0] - 0.5, ys[0] + 0.5, color=GRID, alpha=0.45, zorder=0, linewidth=0)
    label_axes(ax, "coefficient on log(last week's price), this week's price held fixed",
               "", grid="x")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, out, "last_price")


NEAR_SPEND = 0.25  # the looser "kept roughly the same budget" band in fig_spend_memory


def _no_memory_share(g: pd.DataFrame, tol: float) -> float:
    """Share of rows whose spend is within `tol` of ANOTHER chat's last-week spend, over
    every other chat in the same persona, path and week (so the same price history on
    the monotone paths). What a model with no memory of its own spending would score;
    exact, so no random draw."""
    s, lag = g.spend.to_numpy(float), g.spend_lag.to_numpy(float)
    if len(s) < 2:
        return np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        near = np.abs(np.log(s[:, None] / lag[None, :])) <= np.log1p(tol)
    np.fill_diagonal(near, False)
    return near.sum() / (len(s) * (len(s) - 1))


def spend_memory(run, budget: dict[str, float]) -> pd.DataFrame | None:
    """Per persona, over weeks 2-6 of the dynamic paths: shares of weeks that repeat
    last week's dollar spend (within SAME_SPEND) at the persona's whole budget or at some
    other amount, that stay within NEAR_SPEND of it, that repeat last week's quantity,
    and the no-memory baseline for the NEAR_SPEND share. The rows are
    analyze.anchor_panel's, so the numbers match spend_anchor.txt. None when the run's
    replies are not in the repo."""
    try:
        r, _ = drop_unstated(load(run.path))
    except FileNotFoundError:
        return None
    ok = r[r.parse_ok].assign(quantity=lambda d: d.quantity.astype(int))
    d, _, _ = anchor_panel(ok)
    at_budget = np.abs(d.spend / 100 / d.persona.map(budget) - 1) <= SAME_SPEND
    with np.errstate(divide="ignore", invalid="ignore"):
        near = np.abs(np.log(d.spend / d.spend_lag)) <= np.log1p(NEAR_SPEND)
    d = d.assign(budget_repeat=d.same_spend_lag & at_budget,
                 own_repeat=d.same_spend_lag & ~at_budget, near_repeat=near)
    out = d.groupby("persona")[["own_repeat", "budget_repeat", "near_repeat",
                                "same_quantity_lag"]].mean()
    cells = d.groupby(["persona", "trajectory", "turn"])
    base = pd.DataFrame({"share": cells.apply(_no_memory_share, NEAR_SPEND,
                                              include_groups=False),
                         "n": cells.size()}).reset_index()
    out["no_memory_near"] = base.groupby("persona").apply(
        lambda b: np.average(b.share, weights=b.n), include_groups=False)
    return out


def fig_spend_memory(out: Path):
    """What carries over from week to week: the dollar amount, not the quantity.

    Every arm, weeks 2-6 of the dynamic paths, where the price changes every week.
    Bars: share of weeks spending within SAME_SPEND of last week's dollars, split into
    the persona's whole weekly budget (hatched) and an amount of the model's own (solid).
    Outline: within NEAR_SPEND, which counts a budget kept but nudged. Gray x: the same
    NEAR_SPEND share against another chat's last week (no memory). Black tick: share of
    weeks buying exactly last week's quantity."""
    personas = ExperimentConfig.from_yaml(LEAD_RUN.config).personas
    budget = {p: personas[p].budget for p in ("low", "high")}
    # Arms whose replies are not in the repo are left out (named in a footnote); the
    # rest keep runs.yaml order.
    data = {run.dir: spend_memory(run, budget) for run in ARMS}
    arms = [r for r in ARMS if data[r.dir] is not None]
    missing = [r.label for r in ARMS if data[r.dir] is None]
    fig, ax = plt.subplots(figsize=(6.6, 0.42 * len(arms) + 1.2))
    ys = np.arange(len(arms))[::-1].astype(float)
    h = 0.3
    for k, run in enumerate(arms):
        shares = data[run.dir]
        for persona, off in [("low", h / 2 + 0.02), ("high", -h / 2 - 0.02)]:
            if persona not in shares.index:
                continue
            s = shares.loc[persona] * 100
            y = ys[k] + off
            ax.barh(y, s.near_repeat, height=h, fill=False, edgecolor=PCOL[persona],
                    linewidth=1.0, zorder=1)
            ax.plot(s.no_memory_near, y, marker="x", color=MUTED, markersize=5.5,
                    markeredgewidth=1.4, linestyle="", zorder=4)
            ax.barh(y, s.own_repeat, height=h, color=PCOL[persona], zorder=2,
                    label=f"{persona} income" if k == 0 else None)
            ax.barh(y, s.budget_repeat, left=s.own_repeat, height=h, color="white",
                    edgecolor=PCOL[persona], hatch="/////", linewidth=0.8, zorder=2)
            ax.plot(s.same_quantity_lag, y, marker="|", color=INK, markersize=9,
                    markeredgewidth=1.8, zorder=4)
    ax.set_xlim(0, 100)
    ax.set_ylim(ys[-1] - 0.6, ys[0] + 0.6)
    ax.set_yticks(ys, [LABELS[ARMS.index(r)] for r in arms])
    for lbl, run in zip(ax.get_yticklabels(), arms):
        lbl.set_color(INK if run.reasoning != "none" else MUTED)
    for k in range(1, len(arms)):
        if arms[k].model != arms[k - 1].model:
            ax.axhline(ys[k - 1] - 0.5, color=GRID, linewidth=0.8)
    if arms[0].role == "lead":
        ax.axhspan(ys[0] - 0.5, ys[0] + 0.5, color=GRID, alpha=0.45, zorder=0, linewidth=0)
    label_axes(ax, "weeks that repeat last week's dollar spend (%)", "", grid="x")
    if missing:
        fig.text(0.01, 0.01, "Not shown (replies not in the repo): " + ", ".join(missing),
                 fontsize=6.5, color=MUTED, ha="left", va="bottom")
    handles, labels = ax.get_legend_handles_labels()
    handles += [Patch(facecolor=MUTED, edgecolor=MUTED),
                Patch(facecolor="white", edgecolor=MUTED, hatch="/////"),
                Patch(fill=False, edgecolor=MUTED),
                Line2D([], [], marker="x", color=MUTED, linestyle="", markersize=5.5,
                       markeredgewidth=1.4),
                Line2D([], [], marker="|", color=INK, linestyle="", markersize=9,
                       markeredgewidth=1.8)]
    labels += [f"same dollars (within {SAME_SPEND:.0%})", "…at the persona's whole budget",
               f"roughly the same (within {NEAR_SPEND:.0%})",
               f"within {NEAR_SPEND:.0%} by chance (no memory)",
               "same quantity as last week"]
    ax.legend(handles, labels, frameon=False, fontsize=7.5, loc="upper left",
              bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout(rect=(0, 0.05 if missing else 0, 1, 1))
    save(fig, out, "spend_memory")


def fig_persona(out: Path, vertical: bool = False):
    """Persona fidelity: elasticity by persona, and quantity levels, every arm.
    `vertical` drops the single-turn panel and stacks the other two (poster)."""
    if vertical:
        fig, axes = plt.subplots(2, 1, figsize=(6.2, 7.0))
        panels = [(axes[0], "multi_turn/random", "(a) elasticity, multi-turn random")]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), sharey=True,
                                 gridspec_kw={"width_ratios": [1, 1, 1.05]})
        panels = [(axes[0], "single_turn", "(a) elasticity, single-turn"),
                  (axes[1], "multi_turn/random", "(b) elasticity, multi-turn random")]
    y = np.arange(len(ARMS))[::-1].astype(float)
    h = 0.36
    xlo, xhi = -2.6, 0.9
    for ax, cond, ttl in panels:
        for k, run in enumerate(ARMS):
            e = pd.read_csv(output(run.path, "elasticities.csv"))
            for persona, off in [("low", h / 2), ("high", -h / 2)]:
                r = e[(e.condition == cond) & (e.persona == persona)].iloc[0]
                yk = y[k] + off
                ax.barh(yk, np.clip(r.elasticity, xlo, xhi), height=h, color=PCOL[persona],
                        alpha=0.85, zorder=2, label=f"{persona} income" if k == 0 else None)
                ax.plot([max(r.ci_low, xlo), min(r.ci_high, xhi)], [yk] * 2, color=INK,
                        linewidth=0.9, zorder=3)
                # A CI (or estimate) past the panel edge is marked, never silently cut.
                for bound, edge, mark, ha in [(r.ci_low, xlo, "<", "left"),
                                              (r.ci_high, xhi, ">", "right")]:
                    if (bound < edge) if mark == "<" else (bound > edge):
                        ax.plot(edge, yk, marker=mark, color=INK, markersize=4, zorder=4,
                                clip_on=False)
                        ax.text(edge + (0.08 if mark == "<" else -0.08), yk + h * 0.55,
                                f"{bound:.2f}".replace("-", "−"), ha=ha, va="center", fontsize=6.5, color=INK)
        ax.axvline(0, color=MUTED, linewidth=0.9)
        ax.axvline(-1, color=MUTED, linewidth=0.9, linestyle="--")
        ax.set_xlim(xlo, xhi)
        label_axes(ax, "price elasticity ε", "", grid="x")
        panel_title(ax, ttl)
    for a_ in (axes if vertical else axes[:1]):
        a_.set_yticks(y, LABELS)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    ax = axes[-1]
    for k, run in enumerate(ARMS):
        s = pd.read_csv(output(run.path, "summary.csv"))
        c = s[s.condition == "multi_turn/constant"]
        q = {p: c[c.persona == p].mean_q.mean() for p in ("low", "high")}
        for persona, off in [("low", h / 2), ("high", -h / 2)]:
            ax.barh(y[k] + off, q[persona], height=h, color=PCOL[persona], alpha=0.85, zorder=2)
        ax.text(max(q.values()) * 1.15, y[k], f"{q['high'] / q['low']:.1f}×", va="center",
                fontsize=7.5, color=INK)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlim(10, 3e5)
    label_axes(ax, "mean quantity at 6¢/oz, constant path (oz, log)", "", grid="x")
    panel_title(ax, f"({'b' if vertical else 'c'}) quantity level; label = high ÷ low")
    for a_ in axes:
        for yb in [y[k - 1] - 0.5 for k in DIVIDERS]:
            a_.axhline(yb, color=GRID, linewidth=0.8)
        a_.axhspan(y[0] - 0.5, y[0] + 0.5, color=GRID, alpha=0.45, zorder=0, linewidth=0)
    fig.tight_layout(h_pad=1.5) if vertical else fig.tight_layout(w_pad=1.2)
    save(fig, out, "persona_vertical" if vertical else "persona")


def fig_persona_vertical(out: Path):
    """fig_persona without the single-turn panel, stacked."""
    fig_persona(out, vertical=True)


def fig_transition(out: Path):
    """Week-to-week (transition) elasticity by path, lead model."""
    trans = pd.read_csv(output(LEAD, "transition_elasticity.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
    for ax, persona in zip(axes, ["low", "high"]):
        for k, traj in enumerate(["inflationary", "deflationary", "random"]):
            g = trans[(trans.persona == persona) & (trans.trajectory == traj)].sort_values("turn")
            x = g.turn + (k - 1) * 0.08
            ax.errorbar(x, g.elasticity, yerr=[g.elasticity - g.ci_low, g.ci_high - g.elasticity],
                        marker=TMARK[traj], linestyle=TLS[traj], markersize=5.5, linewidth=1.8,
                        capsize=0, elinewidth=1, label=traj, zorder=3, **marks(TCOL[traj]))
        ax.axhline(0, color=MUTED, linewidth=0.9)
        ax.axhline(-1, color=MUTED, linewidth=0.9, linestyle="--")
        steps = sorted(trans.turn.unique())
        ax.set_xticks(steps, [f"{s - 1}→{s}" for s in steps])
        label_axes(ax, "week-to-week step", "transition elasticity" if persona == "low" else "")
        panel_title(ax, f"{persona} income")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, out, "transition")


MECHANISM_CONDITIONS = {"single": "single_turn", "random": "multi_turn/random",
                        "inflationary": "multi_turn/inflationary",
                        "deflationary": "multi_turn/deflationary"}


def target_slope(d):
    x, y = np.log(d.price.to_numpy(float)), np.log(d.spend_target_usd.to_numpy(float))
    return np.polyfit(x, y, 1)[0]


def fig_mechanism(out: Path):
    """(a) the lead model's strategies by condition; (b) elasticity implied by the stated
    spending target against the measured one, every judged arm. Also writes
    mechanism_points.csv and prints the agreement."""
    judged_arms = [r for r in ARMS if (output(r.path, "judgements.csv")).exists()]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    j = judged(LEAD_RUN)
    j = j[j.judge_parse_ok == True]
    j["cond"] = np.where(j.setup == "single_turn", "single-turn", j.trajectory)
    # The judge files most held spends under budget_division (it misses ~85% of them on the
    # moving paths; JUDGE_FINDINGS_gpt5mini.md §3), so the two labels are shown as one
    # family. How often the amount is last week's comes from analyze.spend_anchor instead.
    j["primary_strategy"] = j.primary_strategy.replace("repeat_prior_spend", "budget_division")
    order = ["single-turn", "random", "inflationary", "deflationary", "constant"]
    strat = [(key, label, STRATEGY_COLORS[key]) for key, label in [
        ("budget_division", "dollar amount ÷ price"),
        ("repeat_prior_quantity", "repeat prior quantity"),
        ("round_number", "round number")]]
    share = pd.crosstab(j.cond, j.primary_strategy, normalize="index").reindex(order)
    left = np.zeros(len(order))
    yy = np.arange(len(order))[::-1]
    for key, lab, col in strat:
        v = share.get(key, pd.Series(0, index=order)).to_numpy() * 100
        ax.barh(yy, v, left=left, color=col, height=0.62, label=lab, zorder=2)
        dark = key == "budget_division"
        for yi, (l, w) in enumerate(zip(left, v)):
            if w >= 9:
                ax.text(l + w / 2, yy[yi], f"{w:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if dark else INK)
        left += v
    ax.barh(yy, 100 - left, left=left, color=OTHER_COLOR, height=0.62, label="other", zorder=2)
    ax.set_yticks(yy, order)
    ax.set_xlim(0, 100)
    label_axes(ax, "share of gpt-5-mini replies (%)", "", grid=None)
    panel_title(ax, "(a) primary strategy, by condition")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))

    ax = axes[1]
    pts = []
    for run in judged_arms:
        name = run.label
        jj = judged(run)
        jj = jj[(jj.judge_parse_ok == True) & (jj.spend_target_usd > 0)]
        el = pd.read_csv(output(run.path, "elasticities.csv"))
        for cname, cond in MECHANISM_CONDITIONS.items():
            for persona in ("low", "high"):
                sub = jj[(jj.persona == persona) & ((jj.setup == "single_turn") if cname == "single"
                                                    else (jj.trajectory == cname))]
                r = el[(el.condition == cond) & (el.persona == persona)].iloc[0]
                pts.append((name, cname, persona, r.elasticity, target_slope(sub) - 1))
        p = pd.DataFrame([q for q in pts if q[0] == name], columns=["arm", "c", "p", "eps", "pred"])
        st = arm_style(run, judged_arms)
        ax.scatter(p.eps, p.pred, color=st["color"], marker=st["marker"], s=30,
                   edgecolor="white", linewidth=0.7, label=name, zorder=3)
    points = pd.DataFrame(pts, columns=["arm", "c", "p", "eps", "pred"])
    points.to_csv(out / "mechanism_points.csv", index=False)
    # Limits from the data (never fixed), so no point can fall outside the panel.
    vals = pd.concat([points.eps, points.pred])
    lim = (min(-2.4, np.floor((vals.min() - 0.1) * 4) / 4),
           max(-0.2, np.ceil((vals.max() + 0.1) * 4) / 4))
    ax.plot(lim, lim, color=MUTED, linewidth=0.9, linestyle="--", zorder=1)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    label_axes(ax, "measured elasticity ε (Poisson GLM)", "stated-target slope − 1", grid="both")
    panel_title(ax, "(b) elasticity implied by the stated budget")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout(w_pad=2)
    save(fig, out, "mechanism")
    inr = points[(points.eps > lim[0]) & (points.eps < lim[1])]
    print("mechanism r =", np.corrcoef(points.eps, points.pred)[0, 1].round(3),
          "| in range r =", np.corrcoef(inr.eps, inr.pred)[0, 1].round(3),
          "n=", len(points), len(inr),
          "| median |diff| =", (points.eps - points.pred).abs().median().round(3))
    print(points[(points.eps <= lim[0]) | (points.eps >= lim[1])].round(2).to_string())


STRATEGY_NAMES = {"budget_division": "dollar amount ÷ price",
                  "repeat_prior_quantity": "repeat prior quantity",
                  "round_number": "round number"}
CONDITION_ORDER = ["single-turn", "random", "inflationary", "deflationary", "constant"]
AMBIGUOUS_HATCH = dict(facecolor="white", edgecolor=MUTED, hatch="////", linewidth=0)


def _strategy_bars(ax, labels: pd.DataFrame, extra: list[tuple[str, str, dict]], title: str):
    """Stacked shares by condition in fig_mechanism's style: the three strategies in
    STRATEGY_COLORS, then `extra` as (key, legend label, bar style)."""
    share = pd.crosstab(labels.cond, labels.label, normalize="index").reindex(CONDITION_ORDER)
    yy = np.arange(len(CONDITION_ORDER))[::-1]
    left = np.zeros(len(yy))
    segs = [(k, STRATEGY_NAMES[k], dict(color=STRATEGY_COLORS[k])) for k in STRATEGY_NAMES]
    for key, lab, style in segs + extra:
        v = share.get(key, pd.Series(0, index=CONDITION_ORDER)).fillna(0).to_numpy() * 100
        ax.barh(yy, v, left=left, height=0.62, label=lab, zorder=2, **style)
        for yi, (l, w) in enumerate(zip(left, v)):
            if w >= 9:
                ax.text(l + w / 2, yy[yi], f"{w:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if key == "budget_division" else INK,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6)
                        if key == "ambiguous" else None)
        left += v
    ax.set_yticks(yy, CONDITION_ORDER)
    ax.set_xlim(0, 100)
    label_axes(ax, "share of gpt-5-mini replies (%)", "", grid=None)
    panel_title(ax, title)


def fig_strategy_check(out: Path):
    """The judge's strategy labels (fig_mechanism panel a) against labels read off the
    numbers alone (analyze.behavior_strategy), lead run: (a) judge, (b) rules, both by
    condition; (c) row-normalised cross-tab of the two. Writes strategy_check.csv (the
    cross-tab counts) and strategy_check.txt (agreement, overall and by condition)."""
    from .analyze import BEHAVIOR_LABELS, behavior_strategy

    raw, _ = drop_unstated(load(LEAD))
    ok = raw[raw.parse_ok & raw.quantity.notna()]
    rules = behavior_strategy(ok)
    j = judged(LEAD_RUN)
    j = j[j.judge_parse_ok == True]
    # Same merge as fig_mechanism: the judge files most held spends as budget_division.
    j["judge"] = j.primary_strategy.replace("repeat_prior_spend", "budget_division")
    j.loc[~j.judge.isin(list(STRATEGY_NAMES)), "judge"] = "other"
    d = j[["session_id", "turn", "judge"]].merge(
        rules[["session_id", "turn", "setup", "trajectory", "label", "fits"]],
        on=["session_id", "turn"], how="inner", validate="one_to_one")
    d["cond"] = np.where(d.setup == "single_turn", "single-turn", d.trajectory)

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    _strategy_bars(axes[0], d.assign(label=d.judge),
                   [("other", "other", dict(color=OTHER_COLOR))],
                   "(a) LLM judge, from the reasoning")
    _strategy_bars(axes[1], d,
                   [("ambiguous", "several fit", AMBIGUOUS_HATCH),
                    ("none", "none fits", dict(color=OTHER_COLOR))],
                   "(b) rules, from quantity and price only")
    axes[1].set_yticklabels([])
    handles = [Patch(color=STRATEGY_COLORS[k], label=v) for k, v in STRATEGY_NAMES.items()]
    handles += [Patch(label="several fit (rules)", **AMBIGUOUS_HATCH),
                Patch(color=OTHER_COLOR, label="other (judge) / none fits (rules)")]
    fig.legend(handles=handles, frameon=False, fontsize=7.5, ncol=5, loc="upper center",
               bbox_to_anchor=(0.36, 0.02))

    ax = axes[2]
    rows = list(STRATEGY_NAMES) + ["other"]
    cols = list(BEHAVIOR_LABELS)
    counts = pd.crosstab(d.judge, d.label).reindex(index=rows, columns=cols, fill_value=0)
    pct = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0) * 100
    # Gray, not indigo: indigo means "strategy" in every figure, and here color is a share.
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("share", ["white", MUTED])
    ax.imshow(pct.fillna(0).to_numpy(), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for r in range(len(rows)):
        for c in range(len(cols)):
            v = pct.iat[r, c]
            if counts.iat[r, c]:
                ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 55 else INK)
    short = {"budget_division": "dollar ÷\nprice", "repeat_prior_quantity": "repeat\nquantity",
             "round_number": "round\nnumber", "ambiguous": "several\nfit",
             "none": "none\nfits", "other": "other"}
    ax.set_xticks(range(len(cols)), [short[c] for c in cols], fontsize=7.5)
    ax.set_yticks(range(len(rows)),
                  [f"{short[r]}".replace("\n", " ") + f"  (n={counts.loc[r].sum()})"
                   for r in rows], fontsize=7.5)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0, labelcolor=INK)
    ax.set_xlabel("rules' label", color=INK)
    panel_title(ax, "(c) judge's label (rows) vs rules' (% of row)")
    fig.tight_layout(w_pad=2)
    save(fig, out, "strategy_check")

    counts.to_csv(out / "strategy_check.csv")
    main3 = d[d.judge != "other"]
    consistent = [jl in f.split("+") for jl, f in zip(main3.judge, main3.fits)]
    main3 = main3.assign(consistent=consistent,
                         unique=main3.label.isin(list(STRATEGY_NAMES)))
    lines = [f"Lead run ({LEAD_RUN.label}): {len(d)} judged replies kept by the analysis.",
             "consistent: the judge's label is among the patterns the numbers fit "
             "(analyze.behavior_strategy). agree: the rules give exactly one label and it "
             "is the judge's. Judge 'other' rows are left out of both.",
             f"{'condition':14s} {'n':>5s} {'consistent':>11s} {'one fits':>9s} "
             f"{'agree|one':>10s} {'several':>8s} {'none':>6s}"]
    for cond in CONDITION_ORDER + ["all"]:
        g = main3 if cond == "all" else main3[main3.cond == cond]
        u = g[g.unique]
        lines.append(f"{cond:14s} {len(g):5d} {g.consistent.mean():11.1%} "
                     f"{g.unique.mean():9.1%} {(u.label == u.judge).mean():10.1%} "
                     f"{(g.label == 'ambiguous').mean():8.1%} {(g.label == 'none').mean():6.1%}")
    lines.append("\nWhich patterns fit together (rules, all replies):")
    lines.append(d.fits.replace("", "(none)").value_counts().to_string())
    txt = "\n".join(lines) + "\n"
    (out / "strategy_check.txt").write_text(txt, encoding="utf8")
    print(txt)


# ------------------------------------------------------------------ robustness figures
def robustness_elasticity(out: Path):
    """Elasticity with 95% CI for every arm, one panel per condition x persona, plus the
    same numbers as a table (robustness_elasticity.csv)."""
    frames = []
    for i, run in enumerate(ARMS):
        e = pd.read_csv(output(run.path, "elasticities.csv"))
        e["arm"], e["mode"], e["order"] = run.label, run.reasoning, i
        frames.append(e)
    df = pd.concat(frames, ignore_index=True)
    ys, y = [], 0.0
    for i, run in enumerate(ARMS):
        if i and run.is_qwen != ARMS[i - 1].is_qwen:
            y += GAP
        ys.append(y)
        y += 1

    fig, axes = plt.subplots(1, len(PANELS), figsize=(11.5, 4.4), sharey=True)
    for ax, (cond, persona, title) in zip(axes, PANELS):
        sub = df[(df.condition == cond) & (df.persona == persona)]
        ax.axvline(-1, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.axvline(0, color=GRID, lw=1, zorder=0)
        c, single = PCOL[persona], cond == "single_turn"
        for _, r in sub.iterrows():
            yr = ys[int(r["order"])]
            ax.plot([r.ci_low, r.ci_high], [yr, yr], color=c, lw=2,
                    solid_capstyle="round", zorder=2)
            ax.plot(r.elasticity, yr, marker="o", ms=6, ls="none", zorder=3,
                    **marks(c, single_turn=single))
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlim(-3.6, 1.4)
        ax.set_xticks([-3, -2, -1, 0, 1])
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r.label for r in ARMS])
    for lbl, run in zip(axes[0].get_yticklabels(), ARMS):
        lbl.set_color(INK if run.reasoning != "none" else MUTED)
    axes[0].set_ylim(max(ys) + 0.7, -0.7)  # first arm on top
    # Panel titles name the income and elicitation, so the legend only explains the guide.
    fig.supxlabel("Price elasticity ε", fontsize=9, y=0.06)
    fig.legend(handles=[Line2D([0], [0], color=MUTED, lw=1, ls=(0, (4, 3)),
                               label="ε = −1 (constant expenditure)")],
               loc="lower center", frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, out, "robustness_elasticity", dpi=200)

    # The same numbers as a table, for the text and for readers who can't use the figure.
    tab = df[df.apply(lambda r: (r.condition, r.persona) in {(c, p) for c, p, _ in PANELS}, axis=1)]
    tab = tab.assign(cell=tab.apply(
        lambda r: f"{r.elasticity:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]", axis=1))
    wide = tab.pivot_table(index=["order", "arm", "mode"], columns=["condition", "persona"],
                           values="cell", aggfunc="first").droplevel("order")
    wide.to_csv(out / "robustness_elasticity.csv")


def median_spend(run, trajectory: str = "random") -> pd.DataFrame:
    r, _ = drop_unstated(load(run.path))
    r = r[(r.setup == "multi_turn") & (r.trajectory == trajectory) & r.quantity.notna()]
    r = r.assign(spend=r.quantity * r.price / 100.0)
    return r.groupby(["persona", "price"]).spend.median().reset_index()


# Row captions for spend_vs_price_paths: which way the weeks run along the price axis.
PATH_DIRECTION = {"inflationary": "weeks run →", "deflationary": "weeks run ←"}


def spend_vs_price(out: Path, paths: tuple[str, ...] = ("random",),
                   name: str = "spend_vs_price"):
    """Median weekly spending against price, one pair of rows (low, high income) per
    price path; random path by default. A flat line is unit elasticity by construction.
    Rows of one persona share a y-axis, so paths compare directly. A median of $0 has no
    log and is left out. Needs every arm's replies, including the Qwen3 no-thinking ones."""
    qwen = [r for r in ARMS if r.is_qwen]
    openai = [r for r in ARMS if not r.is_qwen]
    groups = [("OpenAI", [(r.label.removeprefix("gpt-"), r) for r in openai]),
              ("Qwen3, thinking", [(r.size, r) for r in qwen if r.role != "control"]),
              ("Qwen3, no thinking", [(r.size, r) for r in qwen if r.role == "control"])]
    spend = {(r.dir, path): median_spend(r, path)
             for _, members in groups for _, r in members for path in paths}
    # Every arm shares the personas (a test checks), so the lead's config gives the budgets.
    personas = ExperimentConfig.from_yaml(LEAD_RUN.config).personas
    budget = {p: round(personas[p].budget) for p in ("low", "high")}
    rows = [(path, persona) for path in paths for persona in ("low", "high")]
    # Rows are personas, so each line takes its row's income color; the arms in a panel
    # differ by marker, and a no-reasoning arm by its dashed line.
    fig, axes = plt.subplots(len(rows), 3, figsize=(10, 2.8 * len(rows)), sharex=True,
                             squeeze=False)
    for col, (gtitle, members) in enumerate(groups):
        for i, (label, run) in enumerate(members):
            for row, (path, persona) in enumerate(rows):
                ax = axes[row, col]
                m = spend[(run.dir, path)]
                d = m[(m.persona == persona) & (m.spend > 0)]
                ax.plot(d.price, d.spend, marker=ARM_MARKERS[i], lw=2, ms=6,
                        ls=REASONING_LINESTYLES[run.reasoning], label=label, zorder=3,
                        **marks(PCOL[persona]))
        for row, (path, persona) in enumerate(rows):
            ax = axes[row, col]
            ax.axhline(budget[persona], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
            ax.set_yscale("log")
            ax.grid(axis="y", color=GRID, lw=0.6, which="both", zorder=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if row == 0:
                ax.set_title(gtitle, fontsize=9, color=INK, loc="left", pad=22)
                ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=3,
                          bbox_to_anchor=(0, 1.0), borderaxespad=0.2, handlelength=1.6,
                          columnspacing=1.0)
            if col == 0:
                arrow = f", {PATH_DIRECTION[path]}" if path in PATH_DIRECTION else ""
                lead = f"{path} path{arrow}\n" if len(paths) > 1 else ""
                ax.set_ylabel(f"{lead}{persona} income\nmedian weekly spend ($)")
            if row == len(rows) - 1:
                ax.set_xlabel("Price (¢/oz)")
            ax.set_xticks([3, 4, 5, 6, 8, 10])
    for persona in ("low", "high"):
        mine = [axes[row, c] for row, (_, p) in enumerate(rows) if p == persona
                for c in range(3)]
        lo = min(a.get_ylim()[0] for a in mine)
        hi = max(a.get_ylim()[1] for a in mine)
        ticks = ([1, 3, 10, 30] if persona == "low" else [3, 10, 30, 100, 1000, 3000]) + [budget[persona]]
        for a in mine:
            a.set_ylim(lo, hi)
            a.set_yticks([t for t in ticks if lo <= t <= hi])
            a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:g}"))
            a.yaxis.set_minor_formatter(plt.NullFormatter())
        for row, (_, p) in enumerate(rows):
            if p == persona:
                axes[row, 2].annotate(f"${budget[persona]} grocery budget",
                                      xy=(10, budget[persona]), xytext=(0, 3),
                                      textcoords="offset points", ha="right", va="bottom",
                                      fontsize=7.5, color=MUTED)
    fig.tight_layout()
    save(fig, out, name, dpi=200)


def spend_vs_price_paths(out: Path):
    """spend_vs_price for the inflationary path (top two rows) and the deflationary path
    (bottom two): the same six prices, visited in opposite orders."""
    spend_vs_price(out, paths=("inflationary", "deflationary"), name="spend_vs_price_paths")


def weekly_elasticity_thinking(out: Path, persona: str = "low"):
    """Week-by-week elasticity on the random path, Qwen3 thinking vs no thinking."""
    thinking = [r for r in ARMS if r.is_qwen and r.reasoning == "native"]
    controls = {r.model: r for r in ARMS if r.is_qwen and r.role == "control"}
    c = PCOL[persona]
    fig, axes = plt.subplots(1, len(thinking), figsize=(10, 3.2), sharey=True)
    for ax, think in zip(axes, thinking):
        for mode, run in (("native", think), ("none", controls[think.model])):
            w = pd.read_csv(output(run.path, "weekly_elasticity.csv"))
            w = w[w.persona == persona]
            off = -0.08 if mode == "none" else 0.08
            ax.fill_between(w.turn + off, w.ci_low, w.ci_high, color=c,
                            alpha=0.15 if mode == "native" else 0.07, lw=0)
            ax.plot(w.turn + off, w.elasticity, marker="o", lw=2, ms=6,
                    ls=REASONING_LINESTYLES[mode], **marks(c),
                    label="No thinking" if mode == "none" else "Thinking")
        ax.axhline(-1, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.axhline(0, color=GRID, lw=1)
        ax.set_title(f"Qwen3-{think.size}", fontsize=9, color=INK, loc="left")
        ax.set_xticks(range(1, 7))
        ax.set_xlabel("Week")
        ax.grid(axis="y", color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(f"Elasticity ε (week t)\n{persona} income, random prices")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left", handlelength=4)
    fig.tight_layout()
    save(fig, out, "weekly_elasticity_thinking", dpi=200)


# ------------------------------------------------------------------ product sweep (appendix)
# configs/products/<name>.yaml -> results/products/<name>/: qwen3-8b-direct, single-turn,
# asked about other products. Grouped by the reason a product was expected to make a
# worse test good than rice, in the order the appendix lists them.
PRODUCT_GROUPS = [
    ("divisible staple", ["rice", "dried-beans", "flour", "potatoes"]),
    ("perishable", ["strawberries", "apples", "milk"]),
    ("necessity", ["eggs", "toilet-paper", "gasoline"]),
    ("discrete, pricey", ["scented-candles", "labubu"]),
]
PRODUCTS_DIR = RESULTS / "products"


def product_runs(root: Path = PRODUCTS_DIR) -> list[tuple[str, str, Path]]:
    """(group, name, run dir) for each product with results, in PRODUCT_GROUPS order."""
    found = [(g, n, root / n) for g, names in PRODUCT_GROUPS for n in names
             if (root / n / "config.yaml").exists()]
    if not found:
        raise FileNotFoundError(f"no product runs under {root}")
    return found


def product_table(out: Path, root: Path = PRODUCTS_DIR) -> pd.DataFrame:
    """Not a figure: products.csv, one row per product x persona, with what decides
    whether a product makes a good test good.

    eps, ci_low, ci_high   single-turn elasticity (the run's elasticities.csv)
    parse_rate             replies with a usable quantity
    unit_mismatch          replies answered in another unit and converted
    q_ref                  median quantity at the reference price, in quantity_unit
    share_le2              answers of 0, 1 or 2: too coarse for a demand curve
    distinct               distinct quantities over all prices
    spend_ref, budget_share  median dollar spend at the reference price, and as a share
                           of the persona's stated weekly budget
    spend_ratio            median spend at the highest price / at the lowest; 1 means the
                           same dollars at every price, which is eps = -1 by arithmetic
    """
    rows = []
    for group, name, path in product_runs(root):
        cfg = ExperimentConfig.from_yaml(path / "config.yaml")
        to_dollars = 0.01 if cfg.units.price_phrase.split()[0] in ("cents", "cent") else 1.0
        ref = cfg.constant_price
        raw = load(path)
        ok, _ = drop_unstated(raw)
        ok = ok[ok.quantity.notna()].assign(spend=lambda d: d.quantity * d.price * to_dollars)
        eps = pd.read_csv(output(path, "elasticities.csv"))
        for persona in PERSONAS:
            r, d = raw[raw.persona == persona], ok[ok.persona == persona]
            e = eps[(eps.condition == "single_turn") & (eps.persona == persona)]
            med = d.groupby("price").spend.median()
            at_ref = d[np.isclose(d.price, ref)]  # read_json can return 0.6000000000000001
            rows.append(dict(
                group=group, product=cfg.product, unit=cfg.units.quantity_unit,
                ref_price=f"{ref:g} {cfg.units.price_phrase}", persona=persona,
                eps=e.elasticity.iloc[0] if len(e) else np.nan,
                ci_low=e.ci_low.iloc[0] if len(e) else np.nan,
                ci_high=e.ci_high.iloc[0] if len(e) else np.nan,
                parse_rate=r.parse_ok.mean(), unit_mismatch=r.unit_mismatch.mean(),
                q_ref=at_ref.quantity.median(), share_le2=(d.quantity <= 2).mean(),
                distinct=d.quantity.nunique(), spend_ref=at_ref.spend.median(),
                budget_share=at_ref.spend.median() / d.budget.iloc[0],
                spend_ratio=med.iloc[-1] / med.iloc[0] if med.iloc[0] > 0 else np.nan))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "products.csv", index=False, float_format="%.4g")
    return tab


def fig_products(out: Path, root: Path = PRODUCTS_DIR):
    """One panel per product: single-turn mean quantity against price on log-log axes,
    in the product's own units, so the slope is the elasticity and the level shows
    whether the amounts are plausible. The dashed line through each persona's
    reference-price point has slope -1, a fixed dollar amount at every price. Also
    writes products.csv (product_table)."""
    tab = product_table(out, root).set_index(["product", "persona"])
    runs = product_runs(root)
    ncol = 4
    nrow = -(-len(runs) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 2.5 * nrow), squeeze=False)
    for ax, (group, name, path) in zip(axes.flat, runs):
        cfg = ExperimentConfig.from_yaml(path / "config.yaml")
        s = pd.read_csv(output(path, "summary.csv"))
        s = s[s.condition == "single_turn"]
        xlabel, _ = axis_labels(path)
        eps_txt = []
        for persona in PERSONAS:
            d = s[(s.persona == persona) & (s.mean_q > 0)]
            if d.empty:
                continue
            c = PCOL[persona]
            ax.plot(d.price, d.mean_q, marker="o", lw=1.8, ms=5, label=f"{persona} income",
                    zorder=3, **marks(c, single_turn=True))
            at = d[np.isclose(d.price, cfg.constant_price)]
            if len(at):
                x = np.array([d.price.min(), d.price.max()])
                q0, p0 = at.mean_q.iloc[0], cfg.constant_price
                ax.plot(x, q0 * p0 / x, color=c, lw=1, ls=(0, (3, 3)), alpha=0.6, zorder=2)
            e = tab.loc[(cfg.product, persona), "eps"]
            eps_txt.append(f"{e:.2f}" if np.isfinite(e) else "–")
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(mt.NullFormatter())
        ax.set_xticks(sorted(cfg.prices)[::2] + [max(cfg.prices)])
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(f"mean {cfg.units.quantity_unit}", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.grid(color=GRID, lw=0.6, which="major", zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(f"{cfg.product}  ({group})\nε = {' / '.join(eps_txt)}  (low / high)",
                     fontsize=8.5, color=INK, loc="left")
    for ax in list(axes.flat)[len(runs):]:
        ax.set_visible(False)
    handles = [Line2D([], [], marker="o", lw=1.8, **marks(PCOL[p], single_turn=True),
                      label=f"{p} income") for p in PERSONAS]
    handles.append(Line2D([], [], color=MUTED, lw=1, ls=(0, (3, 3)),
                          label="slope −1 (same dollars at every price)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out, "products")


PAPER_FIGURES = [fig_demand_curves, demand_shape_table, fig_sensitivity_weekly, fig_sensitivity_weekly_vertical, fig_path_ratio,
                 fig_path_premium_vertical, fig_path_premium, fig_last_price,
                 fig_path_premium_parts,
                 fig_spend_memory,
                 fig_persona, fig_persona_vertical,
                 fig_transition, fig_mechanism, fig_strategy_check, fig_products]
ROBUSTNESS_FIGURES = [robustness_elasticity, spend_vs_price, spend_vs_price_paths,
                      weekly_elasticity_thinking]


def main(out: Path = RESULTS / "figures") -> None:
    out.mkdir(parents=True, exist_ok=True)
    for figures, rc in [(PAPER_FIGURES, PAPER_RC), (ROBUSTNESS_FIGURES, ROBUSTNESS_RC)]:
        for draw in figures:
            with plt.rc_context(rc):
                try:
                    draw(out)
                except FileNotFoundError as exc:  # a run whose replies are not committed
                    print(f"skipped {draw.__name__}: {exc}")
    print("figures in", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "figures")
