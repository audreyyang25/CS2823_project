# To do

## Audrey

The repo was reorganised on 2026-11-22 (configs, results and the package were renamed; see
`git log`). Pull before working on anything below.

1. **Publish the Qwen3 raw replies on Zenodo** (decided 2026-11-24). `python
   scripts/raw_replies.py pack` has written `zenodo_upload/` (12 gzipped files, ~30 MB, plus
   `SHA256SUMS.txt`). Upload them as one new Zenodo record, publish it, then set
   `ZENODO_RECORD` in `scripts/raw_replies.py` to the record number, put the DOI in the
   README, and check that `python scripts/raw_replies.py fetch` works on a clean clone.
2. **Fill in the Qwen3 no-thinking arms in `fig_spend_memory`** (added 2026-11-26). The
   figure reads every arm's replies, and the three `qwen3-*-direct` arms' `responses.jsonl`
   exist only on your machine (`analyze.load` can rebuild only the thinking arms from
   `reasoning.csv`), so it currently leaves those arms out and names them in a footnote;
   their `elasticity/spend_anchor.*` files are missing too. The same run also relabels
   their four `demand/demand_curves*_demeaned.png` / `*_ratio.png` plots, which still say
   "cents per ounce" instead of "¢/oz": they are drawn against the constant path's
   per-session mean (`analyze.baselines`), which `summary.csv` cannot supply. After pulling, run
   `python -m demand_sim.analysis.analyze results/qwen3-{4b,8b,14b}-direct` and
   `python -m demand_sim.analysis.figures`, check `spend_memory.png` shows all nine arms,
   and commit the new `spend_anchor.*` files with the figure. Once item 1 is done, anyone
   can do this after `raw_replies.py fetch`.
3. **Stop citing the judge's `repeat_prior_spend` share; use the exact count** (raised by
   Audrey, 2026-11-26). The judge files almost any divide-by-price reasoning under
   `budget_division`, even when the dollars are last week's, so `repeat_prior_spend` is
   badly undercounted: for gpt-5-mini on the moving paths the judge gives it 5-11% of
   replies, while the exact count finds the spend within 2% of last week's in 85% (low
   income) and 51% (high) of weeks. Either way ε ≈ −1, so the arithmetic finding stands.
   The exact, judge-free count already exists: `analyze.spend_anchor` writes it to each
   run's `elasticity/spend_anchor.txt` ("same spend as last week") and `fig_spend_memory`
   plots it, so no new counting code is needed. To do: check that count matches what you
   had in mind, then wherever the two judge labels are reported separately (the
   `JUDGE_FINDINGS_*.md` docs, `fig_mechanism` panel (a) and its caption, the paper) either
   merge them as "divide a dollar amount by the price" or replace the repeat share with
   the exact count. `JUDGE_FINDINGS_gpt5mini.md` already notes the undercount; the 4o-mini
   and Qwen3 docs do not. In the Qwen3 thinking arms the repeated amount is mostly the
   persona's whole weekly budget ($69 / $462), so there `budget_division` is the right
   label: the confound matters for the GPT arms.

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
