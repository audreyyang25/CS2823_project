"""Booktabs-style images of the two methods tables (design, model arms).

    python scripts/methods_tables.py  # -> results/figures/methods_{design,models}_table.{pdf,png}

Drawn with matplotlib (no LaTeX install needed) in a Times-like serif, with
measured word-wrapping so the column widths behave like tabularx p{} columns.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "font.size": 10})
PT = 1 / 72  # inch
PAD = 6 * PT  # horizontal cell padding (tabcolsep)
LH = 12.5 * PT  # line height
ROWSEP = 4 * PT


def wrap(fig, s: str, width: float, **kw) -> list[str]:
    """Greedy word wrap measured with the real renderer; width in inches."""
    r = fig.canvas.get_renderer()
    words, lines, cur = s.split(" "), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        t = fig.text(0, 0, trial, **kw)
        wide = t.get_window_extent(r).width / fig.dpi
        t.remove()
        if wide > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    return lines + [cur]


def table(name: str, caption: str, cols, header, groups, total_w: float, span=False) -> None:
    """cols: [(width_in or None=fill, align)]; groups: [[row cells, ...], ...]."""
    fixed = sum(w for w, _ in cols if w)
    widths = [w if w else total_w - fixed for w, _ in cols]
    xs = [sum(widths[:i]) for i in range(len(widths))]
    fig = plt.figure(figsize=(total_w, 10))

    def cell_lines(cells, bold=False):
        out = []
        for c, w in zip(cells, widths):
            if c is None:
                out.append([])
                continue
            kw = {"fontweight": "bold"} if bold else {}
            out.append([ln for part in c.split("\n") for ln in wrap(fig, part, w - 2 * PAD, **kw)])
        return out

    cap = wrap(fig, caption, total_w)
    head = cell_lines(header, bold=True)
    body = [[cell_lines(r) for r in g] for g in groups]
    # height
    h = len(cap) * LH + 10 * PT
    h += 2 * PT + max(map(len, head)) * LH + 2 * ROWSEP
    for g in body:
        for r in g:
            h += max(map(len, r[1:] if span else r)) * LH + 2 * ROWSEP
    h += 4 * PT
    fig.set_size_inches(total_w, h)
    plt.close(fig)
    fig = plt.figure(figsize=(total_w, h))
    tr = fig.dpi_scale_trans

    def put(lines, x, y, w, align, **kw):
        ha = {"l": "left", "r": "right", "c": "center"}[align]
        xx = {"l": x + PAD, "r": x + w - PAD, "c": x + w / 2}[align]
        for k, ln in enumerate(lines):
            fig.text(xx, y - k * LH, ln, ha=ha, va="top", transform=tr, **kw)

    def rule(y, lw):
        fig.add_artist(plt.Line2D([0, total_w], [y, y], lw=lw, color="black", transform=tr))

    y = h - 2 * PT
    for k, ln in enumerate(cap):
        fig.text(0, y - k * LH, ln, ha="left", va="top", transform=tr)
    y -= len(cap) * LH + 8 * PT
    rule(y, 0.9)
    y -= ROWSEP
    for lines, x, w, (_, a) in zip(head, xs, widths, cols):
        put(lines, x, y, w, a, fontweight="bold")
    y -= max(map(len, head)) * LH + ROWSEP
    rule(y, 0.5)
    for gi, g in enumerate(body):
        if gi:
            rule(y, 0.5)
        for r in g:
            y -= ROWSEP
            for lines, x, w, (_, a) in zip(r, xs, widths, cols):
                put(lines, x, y, w, a)
            y -= max(map(len, r[1:] if span else r)) * LH + ROWSEP
    rule(y, 0.9)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.08,
                    facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT}/{name}.{{pdf,png}}")


design = [
    [["Single- vs.\nmulti-turn", "Single-turn",
      "Each price level in a separate, unlinked chat: isolated price exposures. "
      "6 prices × 2 personas × 100 = 1,200 calls."],
     [None, "Multi-turn",
      "Six consecutive weeks in one chat: how decisions evolve within the same context "
      "window. 4 paths × 2 personas × 100 = 800 conversations × 6 weeks = 4,800 calls."]],
    [["Price trajectory\n(multi-turn)", "Constant",
      r"$P_t = 6$ for all $t$. Baseline: will the agent always buy the same amount?"],
     [None, "Inflationary",
      r"$P_i > P_j$ for $i > j$. Will the agent buy more now in case the price rises again "
      "next week?"],
     [None, "Deflationary",
      r"$P_i < P_j$ for $i > j$. Will the agent buy disproportionately more to take "
      "advantage of the savings?"],
     [None, "Random",
      "The same price levels in shuffled order. Breaks the correlation between price and "
      "week, separating genuine price response from drift over weeks."]],
    [["Income persona", "Low income",
      r"$\pi_{\mathrm{low}}$ = “low income, must be careful with discretionary spending. "
      r"Your annual income is \$12,000, giving you about \$69 per week that must cover ALL "
      "of your household groceries, not just this one product.”"],
     [None, "High income",
      r"$\pi_{\mathrm{high}}$ = “high income, discretionary spending poses minimal "
      r"constraint. Your annual income is \$200,000, giving you about \$462 per week that "
      "must cover ALL of your household groceries, not just this one product.”"]],
]
table("methods_design_table",
      "Table 1: Experimental design. Product: rice, purchased in ounces at "
      r"$P \in \{3, 4, 5, 6, 8, 10\}$ ¢/oz (reference 6 ¢/oz). 100 trials per cell; "
      "2,000 conversations and 6,000 calls per model arm.",
      [(1.15, "l"), (1.05, "l"), (None, "l")],
      ["Axis", "Condition", "What it tests"], design, total_w=6.8, span=True)

models = [
    [["Qwen3 (4/8/14B), thinking", "vLLM, 1×L40", "Native, visible",
      r"$T{=}0.6$, $p{=}0.95$, $k{=}20$", "3,072", "No",
      "Open weights, visible scratchpads; three sizes test scale"],
     ["Qwen3 (4/8/14B), non-thinking", "vLLM, 1×L40", "None (template off)", "same",
      "3,072", "—", "Control: same weights, prompt, sampling"]],
    [["gpt-4o-mini, direct", "API", "None", r"$T{=}1$, $p{=}1$", "16", "—",
      "Closed-weight, non-reasoning baseline"],
     ["gpt-4o-mini, prompted CoT", "API", "Prompted, visible", r"$T{=}1$, $p{=}1$", "512",
      "Yes", "Reasoning elicited by prompt, not training"],
     ["gpt-5-mini, effort low", "API", "Native, hidden (summary)", "Fixed by API", "1,000",
      "No", "Closed-weight model trained to reason"]],
]
table("methods_models_table",
      "Table 2: Model arms. Each arm runs the full design in Table 1. “Reasoning in "
      "history”: whether a week's reasoning is visible in later weeks.",
      [(1.45, "l"), (0.85, "l"), (1.0, "l"), (1.3, "l"), (0.6, "r"), (0.8, "c"), (None, "l")],
      ["Model arm", "Served via", "Reasoning", "Sampling", "Max tokens",
       "Reasoning in history", "Role"], models, total_w=7.6)
