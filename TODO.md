# To do

## Audrey

1. **Run the product sweep on C3** (paper appendix: why rice). This is Qwen3-8B with
   thinking off, asked about 12 products single-turn, 600 calls each. Only the product
   changes; the prompt is otherwise the main runs' word for word. Design and product
   list: `configs/README.md`, "The product sweep". It's one job, well under the 8 h
   limit. Read `.claude/skills/c3/SKILL.md` first.
   1. **Smoke job (36 calls x 3 products).** `run.sh` already has the three smoke
      configs active (Labubu, gasoline, eggs), and `.c3` has `script: run.sh`. Run
      `c3 deploy -f --storage=legacy`, then `c3 pull <job-id>`. This is also the first
      C3 run of `run.sh` since the Docker image change, so check that it installed
      `c3env` and finished.
   2. **Check the smoke output** in `<job-id>/artifacts/smoke/products/*/responses.jsonl`:
      `parse_ok` should be true on nearly every row, and the `raw_response`s should be
      numbers in the right unit (boxes, gallons, dozen). If the parse rate is low,
      stop and report back. A new unit alias in the product's config is the usual fix.
   3. **Full sweep.** In `run.sh`, switch `ACTIVE_CONFIGS` to the
      `$(ls configs/products/*.yaml)` line, then deploy and pull again. The weights
      download once for all 12, because the next config uses the same model.
   4. **Bring it back.** Copy each `<job-id>/artifacts/products/<product>/` to
      `results/products/<product>/`. Then run
      `for d in results/products/*/; do python -m demand_sim.analysis.analyze "$d"; done`
      and `python -m demand_sim.analysis.figures`. That writes
      `results/figures/products.png` and `products.csv`. Run `pytest` (it checks each
      product run against its config) and commit `results/products/`; its replies are
      small and are not gitignored.
   5. **Write the appendix** from `products.csv`. Judge products by parse rate, the share
      of answers of 0-2, the number of distinct answers, and whether the amount and spend
      at the reference price are plausible. Don't judge them by elasticity, since that's
      the result. Describe the original choice honestly: informal tests in chat
      interfaces that weren't saved, re-run here systematically.

## Done 2026-11-27

- **Qwen3 raw replies published on Zenodo**, record 24597711
  (doi:10.5281/zenodo.24597711): `ZENODO_RECORD` is set, the README cites the DOI, and
  `raw_replies.py fetch` restores all 12 files with matching checksums on a clean clone.
- **Qwen3 no-thinking arms in `fig_spend_memory`.** Reanalysed `qwen3-{4b,8b,14b}-direct`
  from the local `responses.jsonl`: their `spend_anchor.*` files exist, `spend_memory.png`
  shows all nine arms, and the four demeaned/ratio demand plots per arm now say "¢/oz".
  Other figures changed only by bounding-box pixels (matplotlib 3.9.2 here vs 3.11.2) and
  were left as committed. `mechanism_points.csv` is unchanged (r = 0.499; the 0.70 below
  was from an older computation).
- **Judge `repeat_prior_spend` merged with `budget_division`** in `fig_mechanism` panel (a)
  ("dollar amount ÷ price"), and the three `JUDGE_FINDINGS_*.md` docs give the exact count
  from `spend_anchor` (moving paths, weeks 2-6, within 2% of last week): gpt-5-mini 84.9% low
  / 50.8% high; 4o-mini CoT 47.8 / 21.7%; Qwen3 thinking 4B/8B/14B 99.8/94.4/94.5% low,
  95.8/84.2/90.8% high. In Qwen3 this undoes §3's "spend repeats grow with scale": every
  size holds the spend; only the wording (re-derived vs copied) changes with scale.

## Done 2026-11-24

- **Judge re-run with the revised strategy list** (`job_1795560377378_cyfje7`, nextgen L40,
  1 h 38 m for all five arms). C3 now refuses `python:` jobs (409 PYTHON_DISABLED), so `.c3`
  uses the PyTorch devel image and `judge.sh` / `run.sh` install the locked `c3env` in-job
  (`.claude/skills/c3/SKILL.md`; `run.sh`'s copy is untested on C3, so run a smoke config
  first). Verification (target x 100 / price within 5%): gpt-5-mini 83.9%, 4o-mini CoT
  76.2%, Qwen3 4B/8B/14B 99.2/93.4/95.5% (was 85.5, 78.4, 99.6/97.9/97.4). At the 900-token
  cap, 136 of 8B's judgements were cut off (7 for 4B, 28 for 14B). `fig_mechanism` panel (a)
  and `STRATEGY_COLORS` use the new labels; panel (b) agreement within range is unchanged
  (r = 0.70). The `JUDGE_FINDINGS_*.md` docs were redone from the new labels.
- **Qwen3 raw replies added** (from the old `results/pilot-qwen3*/` folders; the thinking
  arms' replies match `reasoning.csv` row for row, the `-direct` arms have
  `reasoning_chars` 0 everywhere). `reproduce.py analysis` reanalysed the three `-direct`
  arms and regenerated their plots, the cross-run figures and `spend_vs_price.png`. The
  other arms' outputs changed only by floating-point noise and were left as committed.
- **Re-parse check:** 35,990 of 36,000 Qwen3 replies re-parse to the saved quantity. The
  10 that differ (4B 2, 8B 7, 14B 1) are all `x.5` answers that the 2026-11-22 half-up
  rounding (`e4285a0`) now rounds up (862.5 -> 863), and all 10 were salvaged from the
  scratchpad (`quantity_from_reasoning`), so `drop_unstated` already excludes them: no fit
  or figure uses them.
- **Figures:** `results/figures/` holds only the paper's figures, every one made by
  `src/demand_sim/analysis/figures.py` (`python -m demand_sim.analysis.figures`). The
  last-week-price panels of the old `path_dependence.png` are now `fig_last_price`; its
  path-effect panels duplicated `fig_path_premium`. `scripts/plot_robustness.py` and the
  PDF copies are gone.
