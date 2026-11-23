"""Cross-model robustness figure: Poisson price elasticity (95% CI) for every model arm.

Reads each run's `elasticities.csv` (written by `python -m demand_sim.analyze <run>`) and
draws one forest plot per condition x persona, so scale, model family and reasoning mode
can be compared on one shared x-axis.

    python scripts/plot_robustness.py            # -> results/figures/robustness_elasticity.{pdf,png}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"

# (label, run dir, reasoning mode). Top-to-bottom order on the y-axis.
# Qwen sizes are interleaved no-think/think so the reasoning contrast sits on adjacent rows.
ARMS = [
    ("Qwen3-4B, no-think", "results/pilot-qwen3-nothink/Qwen-Qwen3-4B", "none"),
    ("Qwen3-4B, thinking", "results/pilot-qwen3/Qwen-Qwen3-4B", "native"),
    ("Qwen3-8B, no-think", "results/pilot-qwen3-nothink/Qwen-Qwen3-8B", "none"),
    ("Qwen3-8B, thinking", "results/pilot-qwen3/Qwen-Qwen3-8B", "native"),
    ("Qwen3-14B, no-think", "results/pilot-qwen3-nothink/Qwen-Qwen3-14B", "none"),
    ("Qwen3-14B, thinking", "results/pilot-qwen3/Qwen-Qwen3-14B", "native"),
    ("gpt-4o-mini, direct", "results/pilot-huit-paired", "none"),
    ("gpt-4o-mini, CoT", "results/pilot-huit-paired-cot-4omini", "prompted"),
    ("gpt-5-mini, effort low", "results/pilot-huit-paired-gpt5mini-low", "native"),
]

PANELS = [
    ("multi_turn/random", "low", "Multi-turn, random prices\nlow income"),
    ("multi_turn/random", "high", "Multi-turn, random prices\nhigh income"),
    ("single_turn", "low", "Single-turn\nlow income"),
    ("single_turn", "high", "Single-turn\nhigh income"),
]

# Reference palette slots 1-3 (validated all-pairs for CVD); marker shape is the
# secondary encoding so the mode never depends on color alone.
MODE_STYLE = {
    "none": dict(color="#2a78d6", marker="o", label="No reasoning"),
    "prompted": dict(color="#eb6834", marker="s", label="Prompted reasoning (CoT)"),
    "native": dict(color="#1baf7a", marker="D", label="Native reasoning"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
GAP = 0.8  # extra vertical space between the Qwen block and the OpenAI block


def load() -> pd.DataFrame:
    rows = []
    for i, (label, run, mode) in enumerate(ARMS):
        e = pd.read_csv(ROOT / run / "elasticities.csv")
        e["arm"], e["mode"], e["order"] = label, mode, i
        rows.append(e)
    return pd.concat(rows, ignore_index=True)


def y_positions() -> list[float]:
    ys, y = [], 0.0
    for i, (label, _, _) in enumerate(ARMS):
        if i and label.startswith("gpt") and not ARMS[i - 1][0].startswith("gpt"):
            y += GAP
        ys.append(y)
        y += 1
    return ys


def main() -> None:
    df = load()
    ys = y_positions()
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif",
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(11.5, 4.4), sharey=True)

    for ax, (cond, persona, title) in zip(axes, PANELS):
        sub = df[(df.condition == cond) & (df.persona == persona)]
        ax.axvline(-1, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.axvline(0, color=GRID, lw=1, zorder=0)
        for _, r in sub.iterrows():
            st = MODE_STYLE[r["mode"]]
            y = ys[int(r["order"])]
            ax.plot([r.ci_low, r.ci_high], [y, y], color=st["color"], lw=2,
                    solid_capstyle="round", zorder=2)
            ax.plot(r.elasticity, y, marker=st["marker"], color=st["color"], ms=6,
                    mec="white", mew=1.2, ls="none", zorder=3)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlim(-3.6, 1.4)
        ax.set_xticks([-3, -2, -1, 0, 1])
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Price elasticity ε")

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([a[0] for a in ARMS])
    axes[0].set_ylim(max(ys) + 0.7, -0.7)  # first arm on top

    handles = [Line2D([0], [0], color=s["color"], marker=s["marker"], lw=2, ms=6,
                      mec="white", label=s["label"]) for s in MODE_STYLE.values()]
    handles.append(Line2D([0], [0], color=MUTED, lw=1, ls=(0, (4, 3)),
                          label="ε = −1 (constant expenditure)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"robustness_elasticity.{ext}", dpi=200, bbox_inches="tight")

    # Table view of the same numbers, for the text and for readers who can't use the figure.
    tab = df[df.apply(lambda r: (r.condition, r.persona) in {(c, p) for c, p, _ in PANELS}, axis=1)]
    tab = tab.assign(cell=tab.apply(lambda r: f"{r.elasticity:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]", axis=1))
    wide = tab.pivot_table(index=["order", "arm", "mode"], columns=["condition", "persona"],
                           values="cell", aggfunc="first").droplevel("order")
    wide.to_csv(OUT / "robustness_elasticity.csv")
    print(f"wrote {OUT}/robustness_elasticity.{{pdf,png,csv}}")


# ---------------------------------------------------------------------------------------
# Figure 2: weekly spending vs price. A flat line is unit elasticity by construction.
# ---------------------------------------------------------------------------------------
SPEND_GROUPS = [
    ("Qwen3, no thinking", [("4B", "results/pilot-qwen3-nothink/Qwen-Qwen3-4B"),
                            ("8B", "results/pilot-qwen3-nothink/Qwen-Qwen3-8B"),
                            ("14B", "results/pilot-qwen3-nothink/Qwen-Qwen3-14B")]),
    ("Qwen3, thinking", [("4B", "results/pilot-qwen3/Qwen-Qwen3-4B"),
                         ("8B", "results/pilot-qwen3/Qwen-Qwen3-8B"),
                         ("14B", "results/pilot-qwen3/Qwen-Qwen3-14B")]),
    ("OpenAI", [("4o-mini", "results/pilot-huit-paired"),
                ("4o-mini CoT", "results/pilot-huit-paired-cot-4omini"),
                ("5-mini", "results/pilot-huit-paired-gpt5mini-low")]),
]
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a"]
MARKERS = ["o", "s", "D"]
BUDGET = {"low": 69, "high": 462}


def median_spend(run: str) -> pd.DataFrame:
    r = pd.read_json(ROOT / run / "responses.jsonl", lines=True)
    r = r[(r.setup == "multi_turn") & (r.trajectory == "random") & r.quantity.notna()]
    r = r.assign(spend=r.quantity * r.price / 100.0)
    return r.groupby(["persona", "price"]).spend.median().reset_index()


def spend_figure() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
    for col, (gtitle, members) in enumerate(SPEND_GROUPS):
        for i, (label, run) in enumerate(members):
            m = median_spend(run)
            for row, persona in enumerate(("low", "high")):
                ax = axes[row, col]
                d = m[m.persona == persona]
                ax.plot(d.price, d.spend, color=SLOTS[i], marker=MARKERS[i], lw=2, ms=6,
                        mec="white", mew=1.2, label=label, zorder=3)
        for row, persona in enumerate(("low", "high")):
            ax = axes[row, col]
            ax.axhline(BUDGET[persona], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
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
                ax.set_ylabel(f"{persona} income\nmedian weekly spend ($)")
            if row == 1:
                ax.set_xlabel("Price (¢/oz)")
            ax.set_xticks([3, 4, 5, 6, 8, 10])
    for row, persona in enumerate(("low", "high")):
        lo = min(a.get_ylim()[0] for a in axes[row]); hi = max(a.get_ylim()[1] for a in axes[row])
        ticks = [1, 3, 10, 30, 69] if persona == "low" else [3, 10, 30, 100, 462]
        for a in axes[row]:
            a.set_ylim(lo, hi)
            a.set_yticks([t for t in ticks if lo <= t <= hi])
            a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:g}"))
            a.yaxis.set_minor_formatter(plt.NullFormatter())
        axes[row, 2].annotate(f"${BUDGET[persona]} grocery budget", xy=(10, BUDGET[persona]),
                              xytext=(0, 3), textcoords="offset points", ha="right",
                              va="bottom", fontsize=7.5, color=MUTED)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"spend_vs_price.{ext}", dpi=200, bbox_inches="tight")


# ---------------------------------------------------------------------------------------
# Figure 3: week-by-week elasticity, random trajectory, Qwen3 thinking vs no thinking.
# ---------------------------------------------------------------------------------------
def weekly_figure(persona: str = "low") -> None:
    sizes = ["4B", "8B", "14B"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, size in zip(axes, sizes):
        for mode, arm in (("none", "pilot-qwen3-nothink"), ("native", "pilot-qwen3")):
            st = MODE_STYLE[mode]
            w = pd.read_csv(ROOT / "results" / arm / f"Qwen-Qwen3-{size}" / "weekly_elasticity.csv")
            w = w[w.persona == persona]
            off = -0.08 if mode == "none" else 0.08
            ax.fill_between(w.turn + off, w.ci_low, w.ci_high, color=st["color"], alpha=0.15, lw=0)
            ax.plot(w.turn + off, w.elasticity, color=st["color"], marker=st["marker"], lw=2,
                    ms=6, mec="white", mew=1.2,
                    label="No thinking" if mode == "none" else "Thinking")
        ax.axhline(-1, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.axhline(0, color=GRID, lw=1)
        ax.set_title(f"Qwen3-{size}", fontsize=9, color=INK, loc="left")
        ax.set_xticks(range(1, 7))
        ax.set_xlabel("Week")
        ax.grid(axis="y", color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(f"Elasticity ε (week t)\n{persona} income, random prices")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"weekly_elasticity_thinking.{ext}", dpi=200, bbox_inches="tight")


# ---------------------------------------------------------------------------------------
# Figure 4: path dependence. Same fits as analyze.py's H2 test and lagged-price model.
# ---------------------------------------------------------------------------------------
def path_estimates() -> pd.DataFrame:
    """Per arm x persona: the H2 ordering effect and the previous-week-price coefficient.

    H2:   log E[q] = a_P + b * 1[deflationary], monotone paths only (price fixed effects,
          so b compares the two orders at identical prices). exp(b) is a multiplier.
    Lag:  log E[q] = a_t + eps_t log P + g log P_{t-1}, random path, weeks 2+.
    Both cluster SEs by session, via analyze.poisson_fit.
    """
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from demand_sim.analyze import load as load_run, poisson_fit, with_previous_week

    h2_term = "C(trajectory, Treatment('inflationary'))[T.deflationary]"
    rows = []
    for i, (label, run, mode) in enumerate(ARMS):
        ok = load_run(ROOT / run)
        ok = ok[ok.quantity.notna()]
        mt = ok[ok.setup == "multi_turn"]
        mono = mt[mt.trajectory.isin(["inflationary", "deflationary"])]
        rnd = with_previous_week(mt[mt.trajectory == "random"])
        for persona in ("low", "high"):
            row = {"arm": label, "mode": mode, "order": i, "persona": persona}
            res = poisson_fit("quantity ~ C(price) + C(trajectory, Treatment('inflationary'))",
                              mono[mono.persona == persona])
            ci = res.conf_int()
            row.update(beta=res.params[h2_term], beta_se=res.bse[h2_term],
                       beta_lo=ci.loc[h2_term, 0], beta_hi=ci.loc[h2_term, 1],
                       beta_p=res.pvalues[h2_term])
            g = rnd[(rnd.persona == persona) & rnd.prev_price.notna()]
            lag = poisson_fit("quantity ~ C(turn) + np.log(price):C(turn) + np.log(prev_price)", g)
            t = "np.log(prev_price)"
            ci = lag.conf_int()
            row.update(lag=lag.params[t], lag_se=lag.bse[t], lag_lo=ci.loc[t, 0],
                       lag_hi=ci.loc[t, 1], lag_p=lag.pvalues[t])
            rows.append(row)
    return pd.DataFrame(rows)


def path_figure() -> None:
    import numpy as np

    est = path_estimates()
    est.to_csv(OUT / "path_dependence.csv", index=False)
    ys = y_positions()
    panels = [
        ("beta", "low", "Path effect, low income\nfalling vs rising prices"),
        ("beta", "high", "Path effect, high income\nfalling vs rising prices"),
        ("lag", "low", "Last week's price, low income\nrandom prices"),
        ("lag", "high", "Last week's price, high income\nrandom prices"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 4.4), sharey=True,
                             gridspec_kw={"width_ratios": [1.25, 1.25, 1, 1]})
    for ax, (stat, persona, title) in zip(axes, panels):
        sub = est[est.persona == persona]
        multiplier = stat == "beta"
        tf = np.exp if multiplier else (lambda v: v)
        ax.axvline(1 if multiplier else 0, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        for _, r in sub.iterrows():
            st = MODE_STYLE[r["mode"]]
            y = ys[int(r["order"])]
            ax.plot([tf(r[f"{stat}_lo"]), tf(r[f"{stat}_hi"])], [y, y], color=st["color"],
                    lw=2, solid_capstyle="round", zorder=2)
            ax.plot(tf(r[stat]), y, marker=st["marker"], color=st["color"], ms=6,
                    mec="white", mew=1.2, ls="none", zorder=3)
        if multiplier:
            ax.set_xscale("log")
            ax.set_xlim(0.2, 25)
            ax.set_xticks([0.5, 1, 2, 5, 10, 20])
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×"))
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            ax.set_xlabel("Quantity multiplier at same price\n(falling ÷ rising path)")
        else:
            ax.set_xlim(-2.6, 1.0)
            ax.set_xlabel("Coefficient on\nlog(last week's price)")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([a[0] for a in ARMS])
    axes[0].set_ylim(max(ys) + 0.7, -0.7)
    handles = [Line2D([0], [0], color=s["color"], marker=s["marker"], lw=2, ms=6,
                      mec="white", label=s["label"]) for s in MODE_STYLE.values()]
    handles.append(Line2D([0], [0], color=MUTED, lw=1, ls=(0, (4, 3)), label="No effect"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"path_dependence.{ext}", dpi=200, bbox_inches="tight")
    print(est[["arm", "persona", "beta", "beta_lo", "beta_hi", "beta_p", "lag", "lag_lo",
               "lag_hi", "lag_p"]].round(3).to_string(index=False))


# ---------------------------------------------------------------------------------------
# Figure 5: elasticity by price path. Monotone paths tie price to week, so their slopes are
# corrected for the week-to-week drift measured on the constant path of the same arm.
# ---------------------------------------------------------------------------------------
PATH_STYLE = {
    "inflationary": dict(color="#eb6834", marker="^", label="Rising prices (inflationary)", dy=-0.22),
    "deflationary": dict(color="#2a78d6", marker="v", label="Falling prices (deflationary)", dy=0.0),
    "random": dict(color="#8a8984", marker="o", label="Random order", dy=0.22),
}
SLOPE_XMIN = -3.3


def _cluster_poisson(formula: str, data: pd.DataFrame, offset=None):
    """Poisson fit clustered by session; None if the cell is degenerate."""
    import statsmodels.formula.api as smf
    groups = pd.factorize(data.session_id)[0]
    try:
        return smf.poisson(formula, data, offset=offset).fit(
            disp=False, cov_type="cluster", cov_kwds={"groups": groups})
    except Exception:
        return None


def path_slopes() -> pd.DataFrame:
    """Per arm x persona x path: elasticity, raw and drift-adjusted.

    drift d: slope of log E[q] on week under the constant price (pure time effect).
    Adjusted fit: log E[q] = a + eps log P + offset(d * week), so the time trend that the
    monotone paths confound with price is removed before eps is estimated. Random is
    reported raw (its price is uncorrelated with week). asym_*: deflationary minus
    inflationary slope from one joint fit, with its clustered p-value.
    """
    import numpy as np
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from demand_sim.analyze import load as load_run

    rows = []
    for i, (label, run, mode) in enumerate(ARMS):
        ok = load_run(ROOT / run)
        mt = ok[(ok.setup == "multi_turn") & ok.quantity.notna()]
        for persona in ("low", "high"):
            g = mt[mt.persona == persona]
            const = g[g.trajectory == "constant"]
            dr = _cluster_poisson("quantity ~ turn", const)
            d = float(dr.params["turn"]) if dr is not None and np.isfinite(dr.params["turn"]) else 0.0
            d_p = float(dr.pvalues["turn"]) if dr is not None else np.nan
            row = {"arm": label, "mode": mode, "order": i, "persona": persona,
                   "drift": d, "drift_p": d_p}
            for path in ("inflationary", "deflationary", "random"):
                h = g[g.trajectory == path]
                for kind, off in (("raw", None), ("adj", d * h.turn.to_numpy())):
                    if path == "random" and kind == "adj":
                        continue
                    res = _cluster_poisson("quantity ~ np.log(price)", h, off)
                    t = "np.log(price)"
                    eps, se = res.params[t], res.bse[t]
                    row[f"{path}_{kind}"] = eps
                    row[f"{path}_{kind}_lo"] = eps - 1.96 * se if np.isfinite(se) else eps
                    row[f"{path}_{kind}_hi"] = eps + 1.96 * se if np.isfinite(se) else eps
            mono = g[g.trajectory.isin(["inflationary", "deflationary"])]
            for kind, off in (("raw", None), ("adj", d * mono.turn.to_numpy())):
                res = _cluster_poisson(
                    "quantity ~ np.log(price) * C(trajectory, Treatment('inflationary'))", mono, off)
                t = "np.log(price):C(trajectory, Treatment('inflationary'))[T.deflationary]"
                row[f"asym_{kind}"] = res.params[t] if res is not None else np.nan
                row[f"asym_{kind}_p"] = res.pvalues[t] if res is not None else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def slope_figure() -> None:
    import numpy as np

    est = path_slopes()
    est.to_csv(OUT / "elasticity_by_path.csv", index=False)
    ys = y_positions()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8), sharey=True)
    for ax, persona in zip(axes, ("low", "high")):
        sub = est[est.persona == persona]
        ax.axvline(-1, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        for _, r in sub.iterrows():
            y0 = ys[int(r["order"])]
            for path, st in PATH_STYLE.items():
                k = "raw" if path == "random" else "adj"
                y = y0 + st["dy"]
                lo, hi, v = r[f"{path}_{k}_lo"], r[f"{path}_{k}_hi"], r[f"{path}_{k}"]
                clipped = lo < SLOPE_XMIN
                ax.plot([max(lo, SLOPE_XMIN), hi], [y, y], color=st["color"], lw=1.6,
                        solid_capstyle="round", zorder=2)
                if clipped:
                    ax.plot(SLOPE_XMIN, y, marker="<", color=st["color"], ms=4, zorder=2)
                ax.plot(v, y, marker=st["marker"], color=st["color"], ms=6.5, mec="white",
                        mew=1.0, ls="none", zorder=3)
        ax.set_xlim(SLOPE_XMIN, 0.3)
        ax.set_xticks([-3, -2, -1, 0])
        ax.set_title(f"{persona.capitalize()} income", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Price elasticity ε")
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([a[0] for a in ARMS])
    axes[0].set_ylim(max(ys) + 0.7, -0.7)
    handles = [Line2D([0], [0], color=s["color"], marker=s["marker"], lw=1.6, ms=6.5,
                      mec="white", label=s["label"]) for s in PATH_STYLE.values()]
    handles.append(Line2D([0], [0], color=MUTED, lw=1, ls=(0, (4, 3)), label="ε = −1"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"elasticity_by_path.{ext}", dpi=200, bbox_inches="tight")
    cols = ["arm", "persona", "drift", "drift_p", "inflationary_raw", "inflationary_adj",
            "deflationary_raw", "deflationary_adj", "random_raw", "asym_raw", "asym_raw_p",
            "asym_adj", "asym_adj_p"]
    print(est[cols].round(3).to_string(index=False))


# ---------------------------------------------------------------------------------------
# Figure 6: rising vs falling demand curves for four illustrative arms.
# ---------------------------------------------------------------------------------------
OVERLAY = [
    ("Qwen3-4B, thinking — low income", "results/pilot-qwen3/Qwen-Qwen3-4B", "low",
     "Same curve on both paths"),
    ("gpt-4o-mini, direct — low income", "results/pilot-huit-paired", "low",
     "Same slope, falling path ~2× higher"),
    ("gpt-5-mini — high income", "results/pilot-huit-paired-gpt5mini-low", "high",
     "Falling path steeper"),
    ("Qwen3-4B, no-think — high income", "results/pilot-qwen3-nothink/Qwen-Qwen3-4B", "high",
     "Rising path flat: repeats week-1 quantity"),
]


def overlay_figure() -> None:
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.6))
    for ax, (title, run, persona, sub) in zip(axes.flat, OVERLAY):
        r = pd.read_json(ROOT / run / "responses.jsonl", lines=True)
        r = r[(r.setup == "multi_turn") & (r.persona == persona) & r.quantity.notna()]
        for path in ("inflationary", "deflationary"):
            st = PATH_STYLE[path]
            m = r[r.trajectory == path].groupby("price").quantity.mean()
            ax.plot(m.index, m.values, color=st["color"], marker=st["marker"], lw=2, ms=7,
                    mec="white", mew=1.0, label=st["label"], zorder=3)
            first = m.index.min() if path == "inflationary" else m.index.max()
            ax.annotate("week 1", (first, m[first]), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=7.5, color=st["color"])
        # iso-expenditure guide (slope -1) through the geometric centre of the data
        allm = r[r.trajectory.isin(["inflationary", "deflationary"])].groupby("price").quantity.mean()
        c = np.exp(np.log(allm.values).mean()) * np.exp(np.log(allm.index.values).mean())
        xs = np.array([3, 10])
        ax.plot(xs, c / xs, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([3, 4, 5, 6, 8, 10])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}¢"))
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo / 1.15, hi * 1.35)
        ax.set_title(f"{title}\n{sub}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Price (¢/oz)")
        ax.set_ylabel("Mean quantity (oz)")
        ax.grid(color=GRID, lw=0.6, zorder=0, which="major")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles = [Line2D([0], [0], color=PATH_STYLE[p]["color"], marker=PATH_STYLE[p]["marker"],
                      lw=2, ms=7, mec="white", label=PATH_STYLE[p]["label"])
               for p in ("inflationary", "deflationary")]
    handles.append(Line2D([0], [0], color=MUTED, lw=1, ls=(0, (4, 3)),
                          label="Constant spending (ε = −1)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"demand_by_path.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {OUT}/demand_by_path.{{pdf,png}}")


if __name__ == "__main__":
    main()
    spend_figure()
    weekly_figure()
    path_figure()
    slope_figure()
    overlay_figure()
