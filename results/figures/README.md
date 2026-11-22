# Figures

Generated, not hand-edited: `python -m demand_sim.analysis.figures` rebuilds every file
here, one function per figure in `src/demand_sim/analysis/figures.py`. Per-run plots
(`demand_curves*.png`, `weekly_elasticity.png`, ...) live in each run's own folder and
come from `python -m demand_sim.analysis.analyze <run>`.

| Figure | Function | Reads |
|---|---|---|
| `fig_sensitivity_weekly.png` | `fig_sensitivity_weekly` | lead run: elasticities, weekly elasticity |
| `fig_path_ratio.png` | `fig_path_ratio` | lead run: replies |
| `fig_path_premium.png` | `fig_path_premium` | every arm: `tests.txt` |
| `fig_persona.png` | `fig_persona` | every arm: elasticities, summary |
| `fig_transition.png` | `fig_transition` | lead run: transition elasticity |
| `fig_mechanism.png`, `mechanism_points.csv` | `fig_mechanism` | judged arms: judge labels, elasticities |
| `robustness_elasticity.png`, `.csv` | `robustness_elasticity` | every arm: elasticities |
| `spend_vs_price.png` | `spend_vs_price` | every arm: replies |
| `weekly_elasticity_thinking.png` | `weekly_elasticity_thinking` | Qwen3 arms: weekly elasticity |

`spend_vs_price.png` predates the exclusion of unstated quantities (`analyze.drop_unstated`).
The function applies it, but rerunning needs the Qwen3 no-thinking raw replies, which are
not in the repo, so it is skipped until they are.
