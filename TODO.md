# To do

## Audrey

The repo was reorganised on 2026-11-22 (configs, results and the package were renamed; see
`git log`). Pull before working on anything below.

1. **Re-run the judge on C3 with the revised strategy list.** The list in
   `src/demand_sim/judging/judge.py` now has `round_number`, `repeat_prior_quantity`,
   `repeat_prior_spend`, and a sharper `budget_division`; the committed judgements still
   use the old labels. One job judges all five arms (~2 h on an L40, ~£2):
   ```bash
   python scripts/stage_judge.py gpt-5-mini-think-low gpt-4o-mini-cot \
       qwen3-4b-think qwen3-8b-think qwen3-14b-think
   # in .c3: script: judge.sh     (judge.sh already lists all five runs)
   c3 deploy -f --storage=legacy
   c3 pull <job-id>
   ```
   Then copy each pulled `judgements.jsonl` into `results/<run>/judge/`, set `.c3` back to
   `script: run.sh`, delete `c3_judge/`, and run `python scripts/reproduce.py analysis`.
   After that: switch panel (a) of `fig_mechanism` and `STRATEGY_COLORS` in
   `analysis/style.py` to the new labels, and update `docs/findings/JUDGE_FINDINGS_*.md`.
2. **Add the Qwen3 raw replies.** Copy each run's `responses.jsonl` (not committed: too
   large) into `results/qwen3-*-{think,direct}/` and run `python scripts/reproduce.py
   analysis`. That reanalyses the three `-direct` arms, which still predate two
   changes: conversations with an unusable reply are now dropped (`qwen3-4b-direct` has 4
   such replies) and multi-turn estimates are also reported for weeks 2-6. It also
   regenerates `results/figures/spend_vs_price.png`.
3. **Re-parse check for Qwen3.** With the raw replies in place, confirm that
   `demand_sim.experiment.prompts.parse_response` on each `raw_response` gives the saved
   `quantity` (the OpenAI arms all match; Qwen3's answers after `</think>` are not in the
   repo, so they could not be checked).
4. **Decide where the raw replies are archived** (e.g. a GitHub release asset or Zenodo),
   so the results can be rebuilt without asking for them.
5. **Check that every figure you made is in the repo.** Your `plot_robustness.py` figures
   (`robustness_elasticity`, `spend_vs_price`, `weekly_elasticity_thinking`) now live in
   `src/demand_sim/analysis/figures.py`, but `spend_vs_price.png` can only be rerun once
   item 2 is done. If the paper's Robustness section uses any figure that is not in
   `results/figures/`, add the code that makes it to `figures.py` (one function per
   figure, colors from `analysis/style.py`) and rerun `python -m demand_sim.analysis.figures`.
