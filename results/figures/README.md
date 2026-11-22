# Figures

Generated, not hand-edited. Rerun the script to update a figure; per-run plots
(`demand_curves*.png`, `weekly_elasticity.png`, ...) live in each run's own folder and
come from `python -m demand_sim.analyze <run>`.

| Figure | Script | Reads |
|---|---|---|
| `paper/fig_sensitivity_weekly.png` | `scripts/make_paper_figures.py` | lead run: elasticities, weekly elasticity |
| `paper/fig_path_ratio.png` | `scripts/make_paper_figures.py` | lead run: replies |
| `paper/fig_path_premium.png` | `scripts/make_paper_figures.py` | every arm: `tests.txt` |
| `paper/fig_persona.png` | `scripts/make_paper_figures.py` | every arm: elasticities, summary |
| `paper/fig_transition.png` | `scripts/make_paper_figures.py` | lead run: transition elasticity |
| `paper/fig_mechanism.png`, `paper/mechanism_points.csv` | `scripts/make_paper_figures.py` | judged arms: judge labels, elasticities |
| `robustness_elasticity.png`, `.csv` | `scripts/plot_robustness.py` | every arm: elasticities |
| `spend_vs_price.png` | `scripts/plot_robustness.py` | every arm: raw replies (Qwen3 raw files are not in the repo) |
| `weekly_elasticity_thinking.png` | `scripts/plot_robustness.py` | Qwen3 arms: weekly elasticity |

`spend_vs_price.png` predates the exclusion of unstated quantities (`analyze.drop_unstated`)
and cannot be regenerated until the Qwen3 raw replies are available.
