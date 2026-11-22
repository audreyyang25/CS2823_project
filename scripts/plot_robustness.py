"""Cross-model robustness figure: Poisson price elasticity (95% CI) for every model arm.

Reads each run's `elasticities.csv` (written by `python -m demand_sim.analysis.analyze <run>`) and
draws one forest plot per condition x persona, so scale, model family and reasoning mode
can be compared on one shared x-axis.

    python scripts/plot_robustness.py            # -> results/figures/robustness_elasticity.{png,csv}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from demand_sim.analysis.analyze import drop_unstated, load
from demand_sim.analysis.runs import load_runs
from demand_sim.analysis.style import GRID, INK, MUTED, SERIES_COLORS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"

REASONING_ORDER = {"none": 0, "prompted": 1, "native": 2}


def _row_order(run):
    """Qwen3 by size with no-think above thinking, so each contrast sits on adjacent
    rows; then OpenAI from no reasoning to native reasoning."""
    size = int(run.size[:-1]) if run.is_qwen else 0
    return not run.is_qwen, size, REASONING_ORDER[run.reasoning]


ARMS = sorted(load_runs(ROOT / "results"), key=_row_order)  # top to bottom

PANELS = [
    ("multi_turn/random", "low", "Multi-turn, random prices\nlow income"),
    ("multi_turn/random", "high", "Multi-turn, random prices\nhigh income"),
    ("single_turn", "low", "Single-turn\nlow income"),
    ("single_turn", "high", "Single-turn\nhigh income"),
]

# Reference palette slots 1-3 (validated all-pairs for CVD); marker shape is the
# secondary encoding so the mode never depends on color alone.
MODE_STYLE = {
    "none": dict(color=SERIES_COLORS[0], marker="o", label="No reasoning"),
    "prompted": dict(color=SERIES_COLORS[1], marker="s", label="Prompted reasoning (CoT)"),
    "native": dict(color=SERIES_COLORS[2], marker="D", label="Native reasoning"),
}
GAP = 0.8  # extra vertical space between the Qwen block and the OpenAI block


def load_elasticities() -> pd.DataFrame:
    rows = []
    for i, run in enumerate(ARMS):
        e = pd.read_csv(run.path / "elasticities.csv")
        e["arm"], e["mode"], e["order"] = run.label, run.reasoning, i
        rows.append(e)
    return pd.concat(rows, ignore_index=True)


def y_positions() -> list[float]:
    ys, y = [], 0.0
    for i, run in enumerate(ARMS):
        if i and run.is_qwen != ARMS[i - 1].is_qwen:
            y += GAP
        ys.append(y)
        y += 1
    return ys


def main() -> None:
    df = load_elasticities()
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
    axes[0].set_yticklabels([r.label for r in ARMS])
    axes[0].set_ylim(max(ys) + 0.7, -0.7)  # first arm on top

    handles = [Line2D([0], [0], color=s["color"], marker=s["marker"], lw=2, ms=6,
                      mec="white", label=s["label"]) for s in MODE_STYLE.values()]
    handles.append(Line2D([0], [0], color=MUTED, lw=1, ls=(0, (4, 3)),
                          label="ε = −1 (constant expenditure)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "robustness_elasticity.png", dpi=200, bbox_inches="tight")

    # Table view of the same numbers, for the text and for readers who can't use the figure.
    tab = df[df.apply(lambda r: (r.condition, r.persona) in {(c, p) for c, p, _ in PANELS}, axis=1)]
    tab = tab.assign(cell=tab.apply(lambda r: f"{r.elasticity:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]", axis=1))
    wide = tab.pivot_table(index=["order", "arm", "mode"], columns=["condition", "persona"],
                           values="cell", aggfunc="first").droplevel("order")
    wide.to_csv(OUT / "robustness_elasticity.csv")
    print(f"wrote {OUT}/robustness_elasticity.{{png,csv}}")


# ---------------------------------------------------------------------------------------
# Figure 2: weekly spending vs price. A flat line is unit elasticity by construction.
# ---------------------------------------------------------------------------------------
def _spend_groups():
    """(panel title, [(legend label, run)]) for the three columns of the figure."""
    qwen = [r for r in load_runs(ROOT / "results") if r.is_qwen]
    openai = sorted((r for r in ARMS if not r.is_qwen), key=_row_order)
    return [("Qwen3, no thinking", [(r.size, r) for r in qwen if r.role == "control"]),
            ("Qwen3, thinking", [(r.size, r) for r in qwen if r.role != "control"]),
            ("OpenAI", [(r.label.removeprefix("gpt-"), r) for r in openai])]


MARKERS = ["o", "s", "D"]
BUDGET = {"low": 69, "high": 462}


def median_spend(run) -> pd.DataFrame:
    r, _ = drop_unstated(load(run.path))
    r = r[(r.setup == "multi_turn") & (r.trajectory == "random") & r.quantity.notna()]
    r = r.assign(spend=r.quantity * r.price / 100.0)
    return r.groupby(["persona", "price"]).spend.median().reset_index()


def spend_figure() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
    for col, (gtitle, members) in enumerate(_spend_groups()):
        for i, (label, run) in enumerate(members):
            m = median_spend(run)
            for row, persona in enumerate(("low", "high")):
                ax = axes[row, col]
                d = m[m.persona == persona]
                ax.plot(d.price, d.spend, color=SERIES_COLORS[i], marker=MARKERS[i], lw=2, ms=6,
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
    fig.savefig(OUT / "spend_vs_price.png", dpi=200, bbox_inches="tight")


# ---------------------------------------------------------------------------------------
# Figure 3: week-by-week elasticity, random trajectory, Qwen3 thinking vs no thinking.
# ---------------------------------------------------------------------------------------
def weekly_figure(persona: str = "low") -> None:
    thinking = [r for r in ARMS if r.is_qwen and r.reasoning == "native"]
    controls = {r.model: r for r in ARMS if r.is_qwen and r.role == "control"}
    fig, axes = plt.subplots(1, len(thinking), figsize=(10, 3.2), sharey=True)
    for ax, think in zip(axes, thinking):
        size = think.size
        for mode, run in (("none", controls[think.model]), ("native", think)):
            st = MODE_STYLE[mode]
            w = pd.read_csv(run.path / "weekly_elasticity.csv")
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
    fig.savefig(OUT / "weekly_elasticity_thinking.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
    try:
        spend_figure()
    except FileNotFoundError as exc:  # the no-thinking arms' replies are not committed
        print(f"skipped spend_vs_price.png: {exc}")
    weekly_figure()
