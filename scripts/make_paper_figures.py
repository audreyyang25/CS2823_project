"""Paper figures for the Results section: fig_{sensitivity_weekly, path_ratio,
path_premium, persona, transition, mechanism}.png and mechanism_points.csv.

    python scripts/make_paper_figures.py            # -> results/figures/

Reads each run's analyze.py and judge outputs, plus row-level replies (responses.jsonl,
or reasoning.csv where the raw file is not committed) so that rows read directly get
the same exclusions as the fits.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
import pandas as pd

from demand_sim.analyze import drop_unstated, load, poisson_fit
from demand_sim.runs import compared_runs
from demand_sim.style import GRID, INK, MUTED, PERSONA_COLORS, SERIES_COLORS, clean_axes

R = Path(__file__).resolve().parents[1] / "results"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "figures"
OUT.mkdir(parents=True, exist_ok=True)

PCOL = PERSONA_COLORS
TCOL = {"inflationary": "#2a78d6", "deflationary": "#eb6834", "random": "#1baf7a",
        "constant": "#8a8984"}
TMARK = {"inflationary": "o", "deflationary": "s", "random": "D", "constant": "^"}
TRAJ = ["inflationary", "deflationary", "random", "constant"]

# Every arm the paper compares, in results/runs.yaml order. Rows are divided between
# the OpenAI models, the Qwen3 thinking arms and their no-thinking controls.
ARMS = compared_runs(R)
LABELS = [f"{r.label} (lead)" if r.role == "lead" else r.label for r in ARMS]
LEAD_RUN = next(r for r in ARMS if r.role == "lead")
LEAD = LEAD_RUN.path


def _group(run):
    return run.is_qwen, run.role == "control"


DIVIDERS = [k for k in range(1, len(ARMS)) if _group(ARMS[k]) != _group(ARMS[k - 1])]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9.5})


def style(ax, xlabel="", ylabel="", grid="y"):
    clean_axes(ax, grid)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)


def ptitle(ax, text):
    ax.set_title(text, loc="left", color=INK, fontsize=10)


def mean_ci(v):
    v = np.asarray(v, float)
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    return m, m - 1.96 * se, m + 1.96 * se


def logy(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mt.NullFormatter())


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def excluded_keys(run):
    """(session_id, turn) pairs that analyze.drop_unstated removes from this run."""
    d = load(run.path)
    kept, _ = drop_unstated(d)
    k = set(zip(kept.session_id, kept.turn))
    return {x for x in zip(d.session_id, d.turn) if x not in k}


def judged(run):
    out = pd.read_csv(run.path / "judgements.csv")
    bad = excluded_keys(run)
    return out[[x not in bad for x in zip(out.session_id, out.turn)]]


lead, _ = drop_unstated(load(LEAD))
ok = lead[lead.parse_ok & lead.quantity.notna()].copy()
mtd = ok[ok.setup == "multi_turn"].copy()
el_lead = pd.read_csv(LEAD / "elasticities.csv")
weekly = pd.read_csv(LEAD / "weekly_elasticity.csv")

# ---------- Fig 1: single-turn vs week-by-week elasticity (lead model) ----------
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
for ax, persona in zip(axes, ["low", "high"]):
    st = el_lead[(el_lead.condition == "single_turn") & (el_lead.persona == persona)].iloc[0]
    ax.errorbar([0], [st.elasticity], yerr=[[st.elasticity - st.ci_low], [st.ci_high - st.elasticity]],
                fmt="s", color=MUTED, markersize=6, capsize=3, zorder=3)
    ax.axvspan(-0.45, 0.45, color=GRID, alpha=0.5, zorder=0, linewidth=0)
    w = weekly[weekly.persona == persona].sort_values("turn")
    c = PCOL[persona]
    ax.fill_between(w.turn, w.ci_low, w.ci_high, color=c, alpha=0.15, linewidth=0, zorder=2)
    ax.plot(w.turn, w.elasticity, color=c, marker="o", linewidth=2, markersize=6,
            markeredgecolor="white", markeredgewidth=1.2, zorder=3)
    ax.axhline(0, color=MUTED, linewidth=0.9)
    ax.axhline(-1, color=MUTED, linewidth=0.9, linestyle="--")
    ax.set_xticks(range(0, 7), ["single\nturn"] + [f"wk {t}" for t in range(1, 7)])
    ax.set_xlim(-0.6, 6.4)
    style(ax, "", "price elasticity ε" if persona == "low" else "")
    ptitle(ax, f"{persona} income")
save(fig, "fig_sensitivity_weekly")

# ---------- Fig 2: quantity relative to the fitted curve, by week (lead model) ----------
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
        ls = "--" if traj == "constant" else "-"
        if traj != "random":
            p = h.groupby("turn").price.first()
            top.plot(p.index, p.values, color=TCOL[traj], marker=TMARK[traj], markersize=3.5,
                     linewidth=1.4, linestyle=ls)
        rows = [(t, *mean_ci(s.ratio)) for t, s in h.groupby("turn")]
        t, m, lo, hi = map(np.array, zip(*rows))
        bot.fill_between(t, lo, hi, color=TCOL[traj], alpha=0.13, linewidth=0, zorder=2)
        bot.plot(t, m, color=TCOL[traj], marker=TMARK[traj], linestyle=ls, markersize=5.5,
                 linewidth=1.9, markeredgecolor="white", markeredgewidth=1.1, label=traj, zorder=3)
    bot.axhline(1, color=MUTED, linewidth=0.9)
    style(top, ylabel="price (¢/oz)")
    top.set_yticks([3, 6, 10])
    ptitle(top, f"{persona} income")
    style(bot, "week", r"$q \,/\, \hat q(P)$  (log)" if persona == "low" else "")
    logy(bot)
    bot.set_xticks(range(1, 7), [f"wk {t}" for t in range(1, 7)])
    bot.set_xlim(0.7, 6.3)
    bot.set_yticks([0.25, 0.5, 1, 2, 4])
    bot.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}×"))
axes[1, 1].legend(frameon=False, fontsize=8, loc="lower right")
fig.align_ylabels(axes[:, 0])
save(fig, "fig_path_ratio")


# ---------- parse tests.txt for H2 (deflationary premium) ----------
def h2(run):
    txt = (run.path / "tests.txt").read_text(encoding="utf8")
    out = {}
    for sec in re.split(r"\n(?===)", txt):
        if sec.strip().startswith("== H2"):
            who = re.search(r"\[(\w+)\]", sec).group(1)
            m = re.search(r"deflationary\]\s+(\S+)\s+(\S+)\s+(\S+)", sec)
            out[who] = tuple(float(x) for x in m.groups())
    return out


# ---------- Fig 3: deflationary premium at identical prices, every arm ----------
fig, ax = plt.subplots(figsize=(6.2, 3.9))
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
style(ax, "deflationary ÷ inflationary quantity at the same price (log)", "", grid="x")
ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.93))
save(fig, "fig_path_premium")

# ---------- Fig 4: persona fidelity ----------
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), sharey=True,
                         gridspec_kw={"width_ratios": [1, 1, 1.05]})
y = np.arange(len(ARMS))[::-1].astype(float)
h = 0.36
for ax, cond, ttl in [(axes[0], "single_turn", "(a) elasticity, single-turn"),
                      (axes[1], "multi_turn/random", "(b) elasticity, multi-turn random")]:
    for k, run in enumerate(ARMS):
        e = pd.read_csv(run.path / "elasticities.csv")
        for persona, off in [("low", h / 2), ("high", -h / 2)]:
            r = e[(e.condition == cond) & (e.persona == persona)].iloc[0]
            ax.barh(y[k] + off, r.elasticity, height=h, color=PCOL[persona], alpha=0.85,
                    zorder=2, label=f"{persona} income" if k == 0 else None)
            ax.plot([r.ci_low, r.ci_high], [y[k] + off] * 2, color=INK, linewidth=0.9, zorder=3)
    ax.axvline(0, color=MUTED, linewidth=0.9)
    ax.axvline(-1, color=MUTED, linewidth=0.9, linestyle="--")
    ax.set_xlim(-2.6, 0.9)
    style(ax, "price elasticity ε", "", grid="x")
    ptitle(ax, ttl)
axes[0].set_yticks(y, LABELS)
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
ax = axes[2]
for k, run in enumerate(ARMS):
    s = pd.read_csv(run.path / "summary.csv")
    c = s[s.condition == "multi_turn/constant"]
    q = {p: c[c.persona == p].mean_q.mean() for p in ("low", "high")}
    for persona, off in [("low", h / 2), ("high", -h / 2)]:
        ax.barh(y[k] + off, q[persona], height=h, color=PCOL[persona], alpha=0.85, zorder=2)
    ax.text(max(q.values()) * 1.15, y[k], f"{q['high'] / q['low']:.1f}×", va="center",
            fontsize=7.5, color=INK)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_xlim(10, 3e5)
ax.axvline(16 * 6.67, color="none")
style(ax, "mean quantity at 6¢/oz, constant path (oz, log)", "", grid="x")
ptitle(ax, "(c) quantity level; label = high ÷ low")
for a_ in axes:
    for yb in [y[k - 1] - 0.5 for k in DIVIDERS]:
        a_.axhline(yb, color=GRID, linewidth=0.8)
    a_.axhspan(y[0] - 0.5, y[0] + 0.5, color=GRID, alpha=0.45, zorder=0, linewidth=0)
fig.tight_layout(w_pad=1.2)
save(fig, "fig_persona")
print("wrote", sorted(p.name for p in OUT.iterdir()))


# ---------- Fig 5: week-to-week (transition) elasticity, lead model ----------
trans = pd.read_csv(LEAD / "transition_elasticity.csv")
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
for ax, persona in zip(axes, ["low", "high"]):
    for k, traj in enumerate(["inflationary", "deflationary", "random"]):
        g = trans[(trans.persona == persona) & (trans.trajectory == traj)].sort_values("turn")
        x = g.turn + (k - 1) * 0.08
        ax.errorbar(x, g.elasticity, yerr=[g.elasticity - g.ci_low, g.ci_high - g.elasticity],
                    color=TCOL[traj], marker=TMARK[traj], markersize=5.5, linewidth=1.8,
                    capsize=0, elinewidth=1, markeredgecolor="white", markeredgewidth=1,
                    label=traj, zorder=3)
    ax.axhline(0, color=MUTED, linewidth=0.9)
    ax.axhline(-1, color=MUTED, linewidth=0.9, linestyle="--")
    steps = sorted(trans.turn.unique())
    ax.set_xticks(steps, [f"{s - 1}→{s}" for s in steps])
    style(ax, "week-to-week step", "transition elasticity" if persona == "low" else "")
    ptitle(ax, f"{persona} income")
axes[1].legend(frameon=False, fontsize=8, loc="lower right")
save(fig, "fig_transition")

# ---------- Fig 6: mechanism ----------
JUDGED = [r for r in ARMS if (r.path / "judgements.csv").exists()]
MARKERS = ["o", "s", "D", "^", "v"]
COND = {"single": "single_turn", "random": "multi_turn/random",
        "inflationary": "multi_turn/inflationary", "deflationary": "multi_turn/deflationary"}


def target_slope(d):
    x, y = np.log(d.price.to_numpy(float)), np.log(d.spend_target_usd.to_numpy(float))
    return np.polyfit(x, y, 1)[0]


fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
j = judged(LEAD_RUN)
j = j[j.judge_parse_ok == True]
j["cond"] = np.where(j.setup == "single_turn", "single-turn", j.trajectory)
order = ["single-turn", "random", "inflationary", "deflationary", "constant"]
strat = [("budget_division", "budget division", "#2a78d6"),
         ("round_number_direct", "round number", "#eb6834"),
         ("round_number_converted", "round number, other unit", "#f3b08f"),
         ("anchor_prior_quantity", "repeat prior quantity", "#1baf7a")]
share = pd.crosstab(j.cond, j.primary_strategy, normalize="index").reindex(order)
left = np.zeros(len(order))
yy = np.arange(len(order))[::-1]
for key, lab, col in strat:
    v = share.get(key, pd.Series(0, index=order)).to_numpy() * 100
    ax.barh(yy, v, left=left, color=col, height=0.62, label=lab, zorder=2)
    for yi, (l, w) in enumerate(zip(left, v)):
        if w >= 9:
            ax.text(l + w / 2, yy[yi], f"{w:.0f}", ha="center", va="center", fontsize=7.5,
                    color="white" if col != "#f3b08f" else INK)
    left += v
ax.barh(yy, 100 - left, left=left, color=GRID, height=0.62, label="other", zorder=2)
ax.set_yticks(yy, order)
ax.set_xlim(0, 100)
style(ax, "share of gpt-5-mini replies (%)", "", grid=None)
ptitle(ax, "(a) primary strategy, by condition")
ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))

ax = axes[1]
pts = []
for run, col, mk in zip(JUDGED, SERIES_COLORS, MARKERS):
    name = run.label
    jj = judged(run)
    jj = jj[(jj.judge_parse_ok == True) & (jj.spend_target_usd > 0)]
    el = pd.read_csv(run.path / "elasticities.csv")
    for cname, cond in COND.items():
        for persona in ("low", "high"):
            sub = jj[(jj.persona == persona) & ((jj.setup == "single_turn") if cname == "single"
                                                else (jj.trajectory == cname))]
            r = el[(el.condition == cond) & (el.persona == persona)].iloc[0]
            pts.append((name, cname, persona, r.elasticity, target_slope(sub) - 1))
    p = pd.DataFrame([q for q in pts if q[0] == name], columns=["arm", "c", "p", "eps", "pred"])
    ax.scatter(p.eps, p.pred, color=col, marker=mk, s=30, edgecolor="white", linewidth=0.7,
               label=name, zorder=3)
P = pd.DataFrame(pts, columns=["arm", "c", "p", "eps", "pred"])
P.to_csv(OUT / "mechanism_points.csv", index=False)
lim = (-2.4, -0.2)
ax.plot(lim, lim, color=MUTED, linewidth=0.9, linestyle="--", zorder=1)
ax.set_xlim(*lim)
ax.set_ylim(*lim)
ax.set_aspect("equal")
style(ax, "measured elasticity ε (Poisson GLM)", "stated-target slope − 1", grid="both")
ptitle(ax, "(b) elasticity implied by the stated budget")
ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
fig.tight_layout(w_pad=2)
save(fig, "fig_mechanism")
inr = P[(P.eps > lim[0]) & (P.eps < lim[1])]
print("mechanism r =", np.corrcoef(P.eps, P.pred)[0, 1].round(3),
      "| in range r =", np.corrcoef(inr.eps, inr.pred)[0, 1].round(3), "n=", len(P), len(inr),
      "| median |diff| =", (P.eps - P.pred).abs().median().round(3))
print(P[(P.eps <= lim[0]) | (P.eps >= lim[1])].round(2).to_string())
