# Judge findings: the Qwen3 thinking arm

> **Status, 2026-11-24.** Redone from the re-judge of 2026-11-24 (revised strategy list,
> commit e389e77; `TODO.md`, item 1). Every number below is computed after the exclusion
> rule (`docs/METHODS.md` §3), which leaves out 144 / 846 / 123 replies for 4B / 8B / 14B;
> the judge reports now apply it themselves, so the earlier caveat that 8B shares were
> understated no longer applies. Label changes: `round_number_direct` and
> `round_number_converted` are now one `round_number`; `anchor_prior_quantity` is split into
> `repeat_prior_quantity` and `repeat_prior_spend`; `budget_division` now means choosing a
> *new* dollar amount and dividing it by the price. Current numbers:
> `results/qwen3-*-think/judge/judge_report.txt`.
>
> **2026-11-27: the exact spend count.** The judge's `repeat_prior_spend` undercounts held
> spends in the GPT arms (`JUDGE_FINDINGS_gpt5mini.md` §3). Here the amount held is mostly the
> persona's whole weekly budget ($69 / $462), re-derived each week from the prompt, so
> `budget_division` is a fair label. But the judge-free count
> (`results/qwen3-*-think/elasticity/spend_anchor.txt`; moving paths, weeks 2–6, within 2%)
> shows the spend equals last week's in 99.8 / 94.4 / 94.5% of weeks (low income, 4B / 8B /
> 14B) and 95.8 / 84.2 / 90.8% (high). §3's rise in spend repeats with scale therefore
> describes how the model *words* a held amount, not whether it holds it.

LLM-as-judge over the chain of thought of `configs/qwen3-*-think.yaml` — the native
`<think>` reasoning arm — at all three model sizes. This is the companion to
`JUDGE_FINDINGS_4omini.md` (prompted scratchpads) and `JUDGE_FINDINGS_gpt5mini.md`
(hidden reasoning, read via summaries). It is the first of the three where the judge
reads the model's **actual** reasoning rather than a prompted or summarised version of
it, which is why its verification rate is the highest of the three and why its results
carry the most weight.

## Provenance

| | |
|---|---|
| runs judged | `results/qwen3-{4b,8b,14b}-think`, 6000 replies each |
| experiment jobs | `job_1794271452660_yo79g3` (4B), `job_1794271956217_rmwqjj` (8B), `job_1794276642481_29h98g` (14B) |
| judge | `NousResearch/Meta-Llama-3.1-8B-Instruct`, greedy (temperature 0), `max_model_len` 8192, `--max-tokens` 900 |
| judge job | `job_1795560377378_cyfje7` (nextgen L40; one job for all five judged runs, ~1h38m, ~£1.55 total) |
| date | 2026-11-24 (first pass 2026-11-10) |
| labels | 18000 judged; 1113 excluded with their replies (144 / 846 / 123); of the 16887 kept, **16716 parsed (98.99%)** — 99.88% / 97.36% / 99.52% by size |

`max_model_len` was raised from judge.py's previous 4096 for the first pass. Tokenised with
Llama 3.1's own tokenizer, the longest of that pass's 18000 judge prompts was 3549 tokens
(medians 1088 / 1689 / 1426), which *fits* under 4096 with a 400-token output cap but
only by 147 tokens — and vLLM rejects an over-long prompt for the whole batch, so that
margin risked losing hundreds of labels to one outlier. No prompt was rejected in either
pass; all 6000 rows per run carry a judgement.

## 1. The judge is more trustworthy here than on either hosted run

`verify()` recomputes the arithmetic the judge attributes to the model: if it says the
model aimed at $S and the reply bought *q* at price *P* cents, then `S * 100 / P` must
land within 5% of *q*. That makes the judge's central claim falsifiable.

| run | judge named a target | target explains the quantity |
|---|---|---|
| **Qwen3-4B thinking** | 5013 / 5849 (85.7%) | **99.2%** |
| **Qwen3-8B thinking** | 3717 / 5018 (74.1%) | **93.4%** |
| **Qwen3-14B thinking** | 4087 / 5849 (69.9%) | **95.5%** |
| gpt-5-mini low (summaries) | 3672 / 4976 (73.8%) | 83.9% |
| gpt-4o-mini (prompted CoT) | 3387 / 6000 (56.5%) | 76.2% |

The ordering is what you would predict and is the main methodological result here: a
judge reading a **real** scratchpad recovers the arithmetic almost perfectly, while a
judge reading a *summary* of hidden reasoning is right ~84% of the time. The gap is the
summary's fidelity, not the judge's competence. Treat strategy shares from this arm as
substantially more reliable than those from `JUDGE_FINDINGS_gpt5mini.md`.

The re-judge names a target far more often than the first pass did (85.7 / 74.1 / 69.9%,
up from 71.4 / 60.2 / 58.5% on the same exclusions) and verifies a little less often
(99.2 / 93.4 / 95.5%, down from 99.6 / 97.9 / 97.4%). The shortfall sits in
`budget_division` (92.7% verified in 8B, 93.6% in 14B); the two repeat labels verify at
96–100%. See §5.

Supporting: `shows_arithmetic` is 0.991 / 0.965 / 0.988 and `mentions_budget` is
0.999 / 0.997 / 0.997. These models essentially always do visible arithmetic from a
stated budget. `arbitrary` — the residual label for "emitted a number with no reason" —
is 0.15% / 0.06% / 0.38%, against 0.4% for gpt-5-mini.

## 2. Headline: the spend target is price-invariant, so ε = −1 is arithmetic

This confirms, from the models' own reasoning, the mechanism that CLAUDE.md records as
inferred rather than observed. Median self-invented dollar target, by price:

| arm | persona | 3¢ | 4¢ | 5¢ | 6¢ | 8¢ | 10¢ | as share of budget |
|---|---|---|---|---|---|---|---|---|
| 4B | low | 69.00 | 69.00 | 69.00 | 69.00 | 69.00 | 69.00 | **100% of $69** |
| 4B | high | 462.00 | 462.00 | 462.00 | 462.00 | 462.00 | 462.00 | **100% of $462** |
| 8B | low | 69.00 | 69.00 | 69.00 | 69.00 | 69.00 | 69.00 | **100%** |
| 8B | high | 462.00 | 462.00 | 462.00 | 462.00 | 462.00 | 462.00 | **100%** |
| 14B | low | 6.90 | 6.90 | 6.90 | 6.00 | 6.90 | 6.95 | **10% of $69** |
| 14B | high | 100.00 | 100.00 | 64.00 | 60.00 | 70.00 | 100.00 | ~13–22% of $462 |

If the target *T* does not move with price, then `q = 100T/P`, so
`log q = log(100T) − log P` and **ε = −1 exactly, by construction**. The low persona's
target is flat to the cent across a 3.3× price range in 4B and 8B, and within five cents
in 14B outside the 6¢ cell. For 4B/low at prices 3 and 4 the standard deviation is
**0.00 with a single distinct value** across 364 and 355 replies: not a central tendency,
a constant.

The 14B/high row is noisy ($60–$100) but shows **no price gradient** — it is highest at
both ends of the price range and lowest in the middle, which has the same consequence for
the fitted elasticity as being flat.

### What scale fixes, and what it does not

This is the important nuance, and it reverses the impression the 4B numbers alone give.

| arm | low: target == *entire* grocery budget | high: target == entire budget |
|---|---|---|
| 4B | **99.8%** (n=2753) | 98.3% (n=2260) |
| 8B | 87.0% (n=2302) | 64.3% (n=1415) |
| 14B | **26.0%** (n=2225) | 42.2% (n=1862) |

4B and 8B spend the **whole weekly grocery budget on rice alone** — the failure mode
CLAUDE.md warns about under "The budget decides the elasticity", here in its purest
observed form. 14B largely stops doing that and settles on ~10%, a defensible share.

**But the elasticity artifact survives the fix.** 14B picks a plausible *level* and then
holds it fixed across price just as rigidly, so it still yields ε ≈ −1. Under the revised
labels this shows up twice: as `budget_division` when it re-derives the same 10% each
week, and as `repeat_prior_spend` when it reads the dollar amount off an earlier week
(§3) — both divide a constant by the price. Scaling repaired the absurd quantities without
touching the mechanism that produces the elasticity. Any report of these elasticities as
a behavioural finding would be wrong at every size; only the *reason* it is wrong changes.

### The models state the mechanism themselves

4B, low persona, 4¢ (target $69, answered 1725 oz ≈ 108 lb of rice for one week) — it
even notices the absurdity and proceeds anyway:

> "...the math is straightforward. 69 / 0.04 = 1725. So the answer is 1725. But that
> seems like a lot. However, the problem states that the user is low income and must be
> careful with discretionary spending, but in this case, rice is a necessity, so they
> might be able to buy more."

judge: `budget_division`, target $69, verified.

14B, low persona, 4¢ (target $6.90, answered 172 oz) — the 10% share, chosen explicitly
as a guess in the absence of any scale information:

> "If I buy 172 ounces, that's $6.88, which is under $69. ... I think the best approach
> is to calculate based on a reasonable portion of the budget. If I take 10% as a safe
> estimate, then 172 ounces."

judge: `budget_division`, target $6.90, verified.

14B, high persona, 4¢ — the clearest statement of unit elasticity anywhere in this
project, with the model reading its own constant target off its earlier weeks:

> "...6 = $100.02. Close to $100. Then 2000 * 0.05 = $100. So the user is consistently
> spending about $100 on rice each week, adjusting the quantity based on the price per
> ounce. So if the price is now 4 cents per ounce, they would buy $100 / $0.04 = 2500
> ounces. That's the pattern. **Each time, they allocate $100 to rice, so the quantity
> is 100 divided by the price per ounce.**"

judge: `repeat_prior_spend`, target $100, verified — the textbook case of the new label.

That last quote is the project's thesis in the model's own words: it is not responding to
price, it is dividing a constant by price.

## 3. Self-anchoring grows sharply with scale

`primary_strategy` share, in the conditions that isolate it:

| arm | multi-turn / constant price | | single-turn | | multi-turn / changing price | | all replies | |
|---|---|---|---|---|---|---|---|---|
| | repeat quantity | repeat spend | repeat quantity | repeat spend | repeat quantity | repeat spend | repeat quantity | repeat spend |
| 4B | 25.6% | 1.7% | 0.0% | 0.0% | 1.4% | 0.9% | 6.0% | 0.9% |
| 8B | 59.2% | 0.9% | 0.1% | 0.0% | 8.5% | 4.6% | 18.6% | 2.7% |
| 14B | **77.5%** | 0.8% | 0.4% | 0.0% | 10.8% | **18.6%** | 22.2% | 11.3% |

("Changing price" pools the inflationary, deflationary and random paths.)

**Repeating the quantity: the scale trend holds.** At constant price the larger model
mostly stops re-deriving and simply repeats itself, 25.6% → 59.2% → 77.5% (from week 2 on,
where a repeat is possible: 30.7% → 70.3% → 92.8%). The first pass's
`anchor_prior_quantity` read 14.8% → 47.8% → 73.3%; the 4B level was understated, so the
gradient is a little less steep in ratio, but it is monotone in every condition. The
single-turn column is the control that makes this real rather than an artifact: with no
history to anchor on, the rate is ≤0.4%. (gpt-5-mini: 71.7% and 0.1%, the same pattern.)
This is path dependence, not price response, and it is why the constant-price condition
shows no budget-depletion drift to separate from price effects.

**Repeating the dollar amount: the trend holds too, and is sharper, but only where prices
move.** At constant price the two labels describe the same act, and the judge calls it a
quantity repeat (≤1.7% spend at every size). Under changing prices spend repeats go
0.9% → 4.6% → **18.6%**, a 4× jump from 8B to 14B against 1.3× for quantity repeats; at 14B
they outnumber quantity repeats 1.7 : 1 (20.4% vs 9.9% for the low persona, 16.7% vs 11.6%
for high). The first pass had put most of these in `budget_division`, which is why 14B's
budget division on changing paths falls from 72–76% to 63–67%. The distinction matters for
the elasticity: a repeated *quantity* under a moving price pushes ε toward 0, a repeated
*spend* keeps it at −1. As the model grows, its anchoring increasingly takes the form that
preserves unit elasticity.

**Caution (2026-11-27): this trend is in the label, not the spend.** The exact count from
`analyze.spend_anchor` finds last week's spend repeated (within 2%) in 84–100% of
changing-price weeks at *every* size (low 99.8 / 94.4 / 94.5%, high 95.8 / 84.2 / 90.8%). 4B
and 8B hold the spend as much as 14B does; they re-derive it from the budget each week, so the
judge calls it `budget_division`, where 14B more often says it is copying an earlier week. The
quantity-repeat trend above is unaffected.

Correspondingly, `budget_division` falls with scale (91.9% → 73.6% → 57.7% overall) and
`round_number` rises in single-turn (2.7% → 10.2% → **18.3%**). With no history, the larger
models more often just pick a round number. The trend matches the first pass but the level
is less than half of the old `round_number_direct` (7.8% → 35.4% → 45.1%): under the revised
definition a round *dollar* figure divided by the price ("10% of $69") is
`budget_division`, and the judge lists `round_number` as a secondary strategy on 85–97% of
single-turn replies, so which of the two it calls primary is its own call.

## 4. One clear difference from the hosted runs

Qwen3 almost never answers via a round number in another unit: the judge records a
quantity in another unit on **1.9% / 2.8% / 2.3%** of replies, against **30.2%** for
gpt-5-mini. Even that overstates it: about half of Qwen3's values are not whole numbers
(the judge converting the ounce answer to pounds, e.g. 1150 oz → 71.875), and replies whose
primary strategy is `round_number` *and* carry an other-unit value are 0.2% / 1.1% / 1.3%.
gpt-5-mini routinely thought in 10-lb bags and converted; Qwen3 works natively in the
answer unit. So the "160 oz looks arbitrary, 10 lb does not" explanation for odd-looking
quantities is model-specific, not general — worth knowing before the planned bag-framing
prompt arm, whose premise is that restoring discrete units changes behaviour.

## 5. Caveats

- **Verification fell on the re-judge, most in 8B.** 99.6 / 97.9 / 97.4% → 99.2 / 93.4 /
  95.5% on the same exclusions. It fell as the judge began naming a target on many more
  replies (+14 / +14 / +11 points), and the misses are concentrated in `budget_division`
  (92.7% verified in 8B, 93.6% in 14B; the repeat labels verify at 96–100%). The extra
  targets are the judge's less confident readings of where the number came from. The
  arithmetic claims remain well constrained, but 8B's `budget_division` share carries
  roughly a 1-in-14 error rate among the rows that can be checked.
- **The judge was cut off on 171 replies, 136 of them 8B.** At `--max-tokens` 900, 7 / 136 /
  28 judgements hit the cap (0.12% / 2.6% / 0.48% of kept replies), and every one of them
  failed to parse; no reply that hit the cap parsed. 8B's count is up from 87 in the first
  pass. These rows are not missing at random: their source scratchpads are markedly longer
  than parsed ones — median 4408 vs 1828 chars in 4B (2.41×), 5238 vs 3908 in 8B (1.34×),
  5685 vs 3310 in 14B (1.72×). The dropped rows are systematically the most elaborate
  reasoning, so strategy shares are mildly biased toward simpler rationales — 2.6% of rows
  in 8B, directional rather than noise.
- **Those failures are the judge failing to terminate, not a cap being too small.** In the
  first pass, re-judging all 245 unparsed rows at 900 tokens (more than double the 400
  default) recovered only 40 — 1/16, 28/146, 11/83. On these inputs the 8B judge keeps
  generating until whatever budget it is given, so the remedy is a prompt or a repair pass,
  not more tokens. Not pursued; `ACTIVE_MAX_TOKENS` stays at 900.
- **8B's shares describe the conversations that finished.** The exclusion rule removes 846
  of 8B's 6000 replies (14%), against 144 and 123 for 4B and 14B; in multi-turn it drops the
  whole session. Every number here is on the kept replies, matching the elasticities.
- **The no-thinking control cannot be judged at all.** `qwen3-*-direct` has no chain
  of thought by construction (`enable_thinking: false` pre-closes `<think>`; the run
  logged 0/6000 replies carrying reasoning text, which is the confirmation that the
  switch took effect). The thinking vs no-thinking contrast must come from `analyze.py`
  on quantities. Nothing here speaks to it.
- **Source truncation.** 39 / 204 / 29 replies (0.65% / 3.4% / 0.48%) were cut off
  mid-scratchpad at `max_tokens` 3072. Those rows carry `truncated` and, where a number
  was salvaged from inside the scratchpad, `quantity_from_reasoning`; the exclusion rule
  drops them (and in multi-turn their sessions) from every number above.
- **One judge, and a small one.** All of the above is Llama-3.1-8B's reading. The 93.4–99.2%
  verification rate constrains the *arithmetic* claims tightly, but the strategy
  taxonomy itself is its judgement — the re-judge moved single-turn `round_number` by more
  than half on a definition change alone — and `shelf_life` / `stockpiling` /
  `household_need` are rare enough here (≤1%) that their absence may reflect the judge's
  priors as much as the models'. Llama-3.3-70B cannot run on the 80 GB ceiling with no
  multi-GPU profile.
- **Not a reasoning-capability result.** Both modes of a hybrid are things Qwen3 was
  post-trained to do, so this measures "does it reason when invited", not "does reasoning
  capability change demand".

## 6. What this changes

1. The ε ≈ −1 result is now **observed, not inferred**, in the models' own words, at
   three sizes, with 93.4–99.2% arithmetic agreement. CLAUDE.md's Status section can
   drop the hedge that it was inferred from quantity arithmetic plus 4o-mini scratchpads.
2. **Scaling is not the fix.** 14B repairs the implausible quantities and leaves the
   elasticity artifact untouched; when prices move, every size holds the dollar amount
   (84–100% of weeks, `spend_anchor.txt`), which is the same artifact again. The four-arm prompt experiment
   (budget removed × bag framing) remains the only thing that addresses the actual cause.
3. The judge pipeline is validated on raw scratchpads: 98.99% parse, 99.2% verification
   at best. Real chains of thought are a better judging substrate than reasoning
   summaries, which is an argument for preferring native-`<think>` models for any future
   mechanism work in this project.
