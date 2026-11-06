"""Fit demand curves and price elasticities from a run's responses.jsonl.

Usage:
    python -m demand_sim.analyze results/pilot

Writes summary.csv, elasticities.csv, arc_elasticities.csv, tests.txt and
demand_curves.png into the run directory.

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
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats


def load(run_dir: Path) -> pd.DataFrame:
    df = pd.read_json(run_dir / "responses.jsonl", lines=True)
    df["condition"] = np.where(df.setup == "single_turn", "single_turn",
                               "multi_turn/" + df.trajectory)
    return df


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
    # Price variation is required only when the formula conditions on price. The
    # constant-trajectory drift fit (quantity ~ turn) has exactly one price level by
    # construction, so a blanket price guard made that test unrunnable at any sample
    # size -- it reported "insufficient data" even with 100 trials and 600 clusters.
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


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    aggs = dict(mean_q=("quantity", "mean"), sd_q=("quantity", "std"),
                n=("quantity", "size"), parse_rate=("parse_ok", "mean"))
    if "reasoning_chars" in df:
        aggs["mean_reasoning_chars"] = ("reasoning_chars", "mean")
    return df.groupby(["condition", "persona", "price"]).agg(**aggs).reset_index()


def elasticities(ok: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cond, persona), g in ok.groupby(["condition", "persona"]):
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
    for persona, g in varying.groupby("persona"):
        if g.setup.nunique() == 2 and g.price.nunique() >= 2:
            res = poisson_fit("quantity ~ np.log(price) * C(setup, Treatment('single_turn'))", g)
            section(f"H1 single vs multi-turn elasticity [{persona}] "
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
                    p = stats.mannwhitneyu(inf, dfl).pvalue if inf.nunique() + dfl.nunique() > 2 else np.nan
                    lines.append(f"  P={price:>7.2f}  infl={inf.mean():6.2f}  defl={dfl.mean():6.2f}  "
                                 f"MWU p={p:.3g}")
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


def plot(summary: pd.DataFrame, path: Path, labels: tuple[str, str] = ("price", "mean quantity"),
         sharey: bool = True) -> None:
    """One panel per persona. sharey=True puts personas on one y scale, so levels compare
    directly; sharey=False fits each panel's y-axis to its own data, so the shape of a
    persona whose quantities are much smaller is not flattened against the other's."""
    personas = sorted(summary.persona.unique())
    fig, axes = plt.subplots(1, len(personas), figsize=(6 * len(personas), 4.5),
                             sharey=sharey, squeeze=False)
    for ax, persona in zip(axes[0], personas):
        for cond, g in summary[summary.persona == persona].groupby("condition"):
            g = g.sort_values("price")
            se = g.sd_q / np.sqrt(g.n)
            ax.errorbar(g.price, g.mean_q, yerr=se, marker="o", capsize=3, label=cond,
                        linestyle="none" if g.price.nunique() == 1 else "-")
        ax.set(title=f"persona: {persona}", xlabel=labels[0], ylabel=labels[1])
        ax.grid(alpha=0.3)
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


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

    df = load(run_dir)
    ok = df[df.parse_ok].copy()
    ok["quantity"] = ok.quantity.astype(int)
    print(f"{len(df)} responses, parse rate {df.parse_ok.mean():.1%}")
    if "reasoning_chars" in df and (with_cot := df.reasoning_chars > 0).any():
        print(f"reasoning text on {with_cot.mean():.1%} of replies "
              f"(mean {df.loc[with_cot, 'reasoning_chars'].mean():.0f} chars); "
              f"{df.truncated.sum()} truncated, "
              f"{df.quantity_from_reasoning.sum()} quantities read out of the scratchpad")
    if "unit_mismatch" in df and df.unit_mismatch.any():
        print(f"WARNING: {df.unit_mismatch.sum()} replies were converted from another "
              f"unit (flagged unit_mismatch); inspect them before trusting levels")

    summary = summarize(df)
    summary.to_csv(run_dir / "summary.csv", index=False)
    el = elasticities(ok)
    el.to_csv(run_dir / "elasticities.csv", index=False)
    arc_elasticities(summary).to_csv(run_dir / "arc_elasticities.csv", index=False)
    # Written only when a scratchpad was actually captured, so a non-reasoning run
    # does not gain two empty files.
    if "reasoning_chars" in df and (df.reasoning_chars > 0).any():
        sheet = reasoning_sheet(df)
        sheet.to_csv(run_dir / "reasoning.csv", index=False)
        quality = reasoning_quality(df)
        quality.to_csv(run_dir / "reasoning_quality.csv", index=False)
        print(f"\nwrote reasoning.csv ({len(sheet)} scratchpads, "
              f"{sheet.reasoning_chars.sum() / 1e6:.1f}M chars)")
        print(quality.to_string(index=False, float_format="%.3f"))
        if quality.truncated.max() > 0.02:
            print("WARNING: scratchpads are hitting model.max_tokens; raise it and "
                  "rerun before reading any elasticity from this run")
    tests = hypothesis_tests(ok)
    (run_dir / "tests.txt").write_text(tests)
    labels = axis_labels(run_dir)
    plot(summary, run_dir / "demand_curves.png", labels, sharey=True)
    plot(summary, run_dir / "demand_curves_own_y.png", labels, sharey=False)

    print("\nConstant-elasticity fits (Poisson GLM):")
    print(el.to_string(index=False, float_format="%.3f"))
    print("\n" + tests)


if __name__ == "__main__":
    main()
