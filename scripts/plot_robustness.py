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


if __name__ == "__main__":
    main()
    spend_figure()
    weekly_figure()
