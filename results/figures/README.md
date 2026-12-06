# Figures

Generated, not hand-edited: `python -m demand_sim.analysis.figures` rebuilds every file
here, one function per figure in `src/demand_sim/analysis/figures.py`. Per-run plots
(`demand_curves*.png`, `weekly_elasticity.png`, ...) live in each run's own folder and
come from `python -m demand_sim.analysis.analyze <run>`.

| Figure | Function | Reads |
|---|---|---|
| `demand_curves.png` | `fig_demand_curves` | gpt-4o-mini (no reasoning): `summary.csv`, at 400 dpi |
| `demand_shape.csv`, `.txt` | `demand_shape_table` | every arm: `summary.csv`; counts of rising single-turn curves (and significant rises) and downward multi-turn curves |
| `sensitivity_weekly.png` | `fig_sensitivity_weekly` | lead run: elasticities, weekly elasticity |
| `sensitivity_weekly_vertical.png` | `fig_sensitivity_weekly_vertical` | same, personas stacked |
| `path_ratio.png` | `fig_path_ratio` | lead run: replies |
| `path_premium.png` | `fig_path_premium` | every arm: `tests.txt` |
| `path_premium_vertical.png` | `fig_path_premium_vertical` | same, portrait (poster) |
| `path_premium_parts.png`, `.csv`, `path_spend.csv` | `fig_path_premium_parts` | every arm with replies: week-1 spend gap and later drift, summing to the path premium, with 95% bootstrap CIs (chats resampled) and the median-spend premium; `path_spend.csv` is the mean and median spend per path and week behind them |
| `last_price.png` | `fig_last_price` | every arm: `elasticity_dynamics.txt` |
| `spend_memory.png` | `fig_spend_memory` | every arm with replies: `analyze.anchor_panel` |
| `persona.png` | `fig_persona` | every arm: elasticities, summary |
| `persona_vertical.png` | `fig_persona_vertical` | same without single-turn, stacked (poster) |
| `transition.png` | `fig_transition` | lead run: transition elasticity |
| `mechanism.png`, `mechanism_points.csv` | `fig_mechanism` | judged arms: judge labels, elasticities |
| `strategy_check.png`, `.csv`, `.txt` | `fig_strategy_check` | lead run: judge labels vs `analyze.behavior_strategy` (rules from quantity and price only), with agreement by condition |
| `robustness_elasticity.png`, `.csv` | `robustness_elasticity` | every arm: elasticities |
| `spend_vs_price.png` | `spend_vs_price` | every arm: replies |
| `spend_vs_price_paths.png` | `spend_vs_price_paths` | every arm: replies, inflationary (top) and deflationary (bottom) paths |
| `weekly_elasticity_thinking.png` | `weekly_elasticity_thinking` | Qwen3 arms: weekly elasticity |
| `products.png`, `products.csv` | `fig_products` | product sweep (`results/products/`, appendix): single-turn demand curve per product, and the selection metrics per product × persona |
