# To do

## Audrey

The repo was reorganised on 2026-11-22 (configs, results and the package were renamed; see
`git log`). Pull before working on anything below.

1. **Publish the Qwen3 raw replies on Zenodo** (decided 2026-11-24). `python
   scripts/raw_replies.py pack` has written `zenodo_upload/` (12 gzipped files, ~30 MB, plus
   `SHA256SUMS.txt`). Upload them as one new Zenodo record, publish it, then set
   `ZENODO_RECORD` in `scripts/raw_replies.py` to the record number, put the DOI in the
   README, and check that `python scripts/raw_replies.py fetch` works on a clean clone.
2. **Paper: stop citing the judge's `repeat_prior_spend` share** (the rest of the old item 3
   is done, see below). The paper is not in this repo: wherever it reports that share or
   splits it from `budget_division`, merge them as "divide a dollar amount by the price" or
   use the exact count from `elasticity/spend_anchor.txt`. Also check that count matches what
   you had in mind. Note the Qwen3 §3 change below before quoting its scale trend.

## Done 2026-11-27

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
