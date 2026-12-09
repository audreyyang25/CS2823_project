# Judge findings: Qwen3 with native thinking

An LLM judge reads the `<think>` reasoning of `configs/qwen3-{4b,8b,14b}-think.yaml`. Unlike
the GPT arms (`JUDGE_FINDINGS_4omini.md`: prompted scratchpads; `JUDGE_FINDINGS_gpt5mini.md`:
reasoning summaries), the judge here reads the model's actual reasoning. Strategy labels are
defined in `src/demand_sim/judging/judge.py`; `budget_division` means choosing a new dollar
amount and dividing it by the price. All numbers are after the exclusion rule
(`docs/METHODS.md` §3) and are in `results/qwen3-*-think/judge/judge_report.txt`.

| | |
|---|---|
| runs judged | `results/qwen3-{4b,8b,14b}-think`, 6000 replies each |
| judge | `NousResearch/Meta-Llama-3.1-8B-Instruct`, greedy, `max_model_len` 8192, `--max-tokens` 900 |
| labels | 18000 judged; 1113 excluded with their replies (144 / 846 / 123 for 4B / 8B / 14B); of the 16887 kept, **16716 parsed (98.99%)**: 99.88% / 97.36% / 99.52% |

**Held spend, counted exactly.** The judge undercounts `repeat_prior_spend`
(`JUDGE_FINDINGS_gpt5mini.md` §3). Here the amount held is mostly the persona's whole weekly
budget ($69 / $462), re-derived each week from the prompt, so `budget_division` is a fair
label. The judge-free count (`results/qwen3-*-think/elasticity/spend_anchor.txt`; moving
paths, weeks 2–6, within 2%) finds the spend equal to last week's in 99.8 / 94.4 / 94.5% of
weeks (low income, 4B / 8B / 14B) and 95.8 / 84.2 / 90.8% (high).

## 1. Verification

`verify()` checks the judge's central claim: if the model aimed at $S and bought *q* at *P*
cents, then `S * 100 / P` must lie within 5% of *q*.

| run | judge named a target | target explains the quantity |
|---|---|---|
| **Qwen3-4B thinking** | 5013 / 5849 (85.7%) | **99.2%** |
| **Qwen3-8B thinking** | 3717 / 5018 (74.1%) | **93.4%** |
| **Qwen3-14B thinking** | 4087 / 5849 (69.9%) | **95.5%** |
| gpt-5-mini low (summaries) | 3672 / 4976 (73.8%) | 83.9% |
| gpt-4o-mini (prompted CoT) | 3387 / 6000 (56.5%) | 76.2% |

A judge reading a real scratchpad recovers the arithmetic almost perfectly; one reading a
summary of hidden reasoning is right about 84% of the time. Misses concentrate in
`budget_division` (92.7% verified in 8B, 93.6% in 14B); the two repeat labels verify at
96–100%. `shows_arithmetic` is 0.991 / 0.965 / 0.988 and `mentions_budget` 0.999 / 0.997 /
0.997; `arbitrary` is 0.15% / 0.06% / 0.38% (gpt-5-mini: 0.4%).

## 2. The spend target is price-invariant, so ε = −1 is arithmetic

Median dollar target by price:

| arm | persona | 3¢ | 4¢ | 5¢ | 6¢ | 8¢ | 10¢ | as share of budget |
|---|---|---|---|---|---|---|---|---|
| 4B | low | 69.00 | 69.00 | 69.00 | 69.00 | 69.00 | 69.00 | **100% of $69** |
| 4B | high | 462.00 | 462.00 | 462.00 | 462.00 | 462.00 | 462.00 | **100% of $462** |
| 8B | low | 69.00 | 69.00 | 69.00 | 69.00 | 69.00 | 69.00 | **100%** |
| 8B | high | 462.00 | 462.00 | 462.00 | 462.00 | 462.00 | 462.00 | **100%** |
| 14B | low | 6.90 | 6.90 | 6.90 | 6.00 | 6.90 | 6.95 | **10% of $69** |
| 14B | high | 100.00 | 100.00 | 64.00 | 60.00 | 70.00 | 100.00 | ~13–22% of $462 |

With a target *T* fixed across price, `q = 100T/P` and ε = −1 exactly. For 4B/low at 3¢ and
4¢ the target has a single distinct value across 364 and 355 replies. The 14B/high row is
noisy but has no price gradient.

Share of replies whose target is the entire grocery budget:

| arm | low | high |
|---|---|---|
| 4B | **99.8%** (n=2753) | 98.3% (n=2260) |
| 8B | 87.0% (n=2302) | 64.3% (n=1415) |
| 14B | **26.0%** (n=2225) | 42.2% (n=1862) |

4B and 8B spend the whole weekly grocery budget on rice, the failure mode of a budget that
binds on rice alone (`docs/METHODS.md` §0). 14B mostly settles on about 10%, a plausible
level, but holds it fixed across price just as rigidly, so ε ≈ −1 persists. Scale repairs
the quantities, not the mechanism that produces the elasticity.

The models state the mechanism. 4B, low income, 4¢ (target $69, answer 1725 oz):

> "...the math is straightforward. 69 / 0.04 = 1725. So the answer is 1725. But that
> seems like a lot. However, the problem states that the user is low income and must be
> careful with discretionary spending, but in this case, rice is a necessity, so they
> might be able to buy more."

14B, low income, 4¢ (target $6.90, answer 172 oz):

> "If I buy 172 ounces, that's $6.88, which is under $69. ... I think the best approach
> is to calculate based on a reasonable portion of the budget. If I take 10% as a safe
> estimate, then 172 ounces."

14B, high income, 4¢ (`repeat_prior_spend`, target $100, verified):

> "...6 = $100.02. Close to $100. Then 2000 * 0.05 = $100. So the user is consistently
> spending about $100 on rice each week, adjusting the quantity based on the price per
> ounce. So if the price is now 4 cents per ounce, they would buy $100 / $0.04 = 2500
> ounces. That's the pattern. **Each time, they allocate $100 to rice, so the quantity
> is 100 divided by the price per ounce.**"

## 3. Self-anchoring and scale

`primary_strategy` share ("changing price" pools the inflationary, deflationary and random
paths):

| arm | multi-turn / constant price | | single-turn | | multi-turn / changing price | | all replies | |
|---|---|---|---|---|---|---|---|---|
| | repeat quantity | repeat spend | repeat quantity | repeat spend | repeat quantity | repeat spend | repeat quantity | repeat spend |
| 4B | 25.6% | 1.7% | 0.0% | 0.0% | 1.4% | 0.9% | 6.0% | 0.9% |
| 8B | 59.2% | 0.9% | 0.1% | 0.0% | 8.5% | 4.6% | 18.6% | 2.7% |
| 14B | **77.5%** | 0.8% | 0.4% | 0.0% | 10.8% | **18.6%** | 22.2% | 11.3% |

**Quantity repeats grow with scale.** At a constant price, 25.6% → 59.2% → 77.5% of replies
repeat the previous quantity (30.7% → 70.3% → 92.8% from week 2 on, where a repeat is
possible); single-turn, with no history, stays at ≤0.4% (gpt-5-mini: 71.7% and 0.1%).

**Spend repeats are a wording difference.** Under changing prices the judge's spend-repeat
share rises 0.9% → 4.6% → 18.6%, but the exact count above shows every size holds last
week's spend in 84–100% of these weeks. 4B and 8B re-derive the amount from the budget, so
the judge labels it `budget_division`; 14B more often says it is copying an earlier week.
Correspondingly `budget_division` falls with scale (91.9% → 73.6% → 57.7% overall) and
single-turn `round_number` rises (2.7% → 10.2% → 18.3%). A round dollar figure divided by
the price counts as `budget_division`, and the judge lists `round_number` as a secondary
strategy on 85–97% of single-turn replies, so the split between the two is the judge's call.

## 4. Units

Qwen3 rarely answers via a round number in another unit: the judge records an other-unit
quantity on 1.9% / 2.8% / 2.3% of replies (gpt-5-mini: 30.2%), and about half of these are
the judge's own conversions (e.g. 1150 oz → 71.875 lb). Replies whose primary strategy is
`round_number` and carry an other-unit value are 0.2% / 1.1% / 1.3%. Reasoning in package
sizes (10-lb bags) is therefore model-specific.

## 5. Caveats

- **Judge truncation.** At `--max-tokens` 900, 7 / 136 / 28 judgements (0.12% / 2.6% /
  0.48% of kept replies) hit the cap, and none of them parsed. Their source scratchpads are
  longer than parsed ones (median 4408 vs 1828 chars in 4B, 5238 vs 3908 in 8B, 5685 vs 3310
  in 14B), so strategy shares are mildly biased toward simpler reasoning. A larger budget
  does not help: the judge fails to terminate on these inputs.
- **8B's shares describe the conversations that finished.** The exclusion rule removes 846
  of its 6000 replies (14%), dropping whole sessions in multi-turn.
- **Source truncation.** 39 / 204 / 29 replies were cut off mid-scratchpad at `max_tokens`
  3072; the exclusion rule drops them (and their multi-turn sessions).
- **The no-thinking arms cannot be judged.** `qwen3-*-direct` has no reasoning by
  construction (0/6000 replies carry reasoning text); the thinking vs. no-thinking contrast
  comes from quantities in `analyze.py`.
- **One small judge.** Verification constrains the arithmetic claims, but the strategy
  taxonomy is Llama-3.1-8B's judgement; `shelf_life`, `stockpiling` and `household_need`
  are rare (≤1%), which may reflect the judge's priors as much as the models'.
- **Not a reasoning-capability result.** Both modes are things Qwen3 was post-trained to
  do, so this measures whether it reasons when invited, not whether reasoning capability
  changes demand.

## 6. Summary

1. ε ≈ −1 is observed in the models' own reasoning at three sizes, with 93.4–99.2%
   arithmetic agreement.
2. Scale is not the fix: 14B repairs the implausible quantities but, when prices move,
   every size holds the dollar amount (84–100% of weeks).
3. Raw chains of thought are a better judging substrate than reasoning summaries (98.99%
   parse, up to 99.2% verification).
