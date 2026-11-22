# Figures

Generated, not hand-edited. Rerun the script to update a figure; per-run plots
(`demand_curves*.png`, `weekly_elasticity.png`, ...) live in each run's own folder and
come from `python -m demand_sim.analysis.analyze <run>`.

| Figure | Script | Reads |
|---|---|---|
| `fig_sensitivity_weekly.png` | `scripts/make_paper_figures.py` | lead run: elasticities, weekly elasticity |
| `fig_path_ratio.png` | `scripts/make_paper_figures.py` | lead run: replies |
| `fig_path_premium.png` | `scripts/make_paper_figures.py` | every arm: `tests.txt` |
| `fig_persona.png` | `scripts/make_paper_figures.py` | every arm: elasticities, summary |
| `fig_transition.png` | `scripts/make_paper_figures.py` | lead run: transition elasticity |
| `fig_mechanism.png`, `mechanism_points.csv` | `scripts/make_paper_figures.py` | judged arms: judge labels, elasticities |
| `robustness_elasticity.png`, `.csv` | `scripts/plot_robustness.py` | every arm: elasticities |
| `spend_vs_price.png` | `scripts/plot_robustness.py` | every arm: replies |
| `weekly_elasticity_thinking.png` | `scripts/plot_robustness.py` | Qwen3 arms: weekly elasticity |

`spend_vs_price.png` predates the exclusion of unstated quantities (`analyze.drop_unstated`).
The script now applies it, but rerunning needs the Qwen3 no-thinking raw replies, which are
not in the repo.
