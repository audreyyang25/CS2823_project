# Judge findings: the Qwen3 thinking arm

> **Status, 2026-11-22.** Written 2026-11-10 from all 18000 replies. Since then the exclusion
> rule (`docs/METHODS.md` §3) leaves out 143 / 815 / 122 judged replies for 4B / 8B / 14B.
> 4B and 14B barely move (no strategy share by more than 0.7 points). **8B does:** the
> excluded conversations, cut off mid-reasoning, rarely divided a budget, so budget
> division on the random path rises from 66.7% to 79.5% and verification from 96.6% to
> 97.9%; 8B shares below are understated. The labels use the judge's first strategy list
> ("round number, direct" vs "converted" is unreliable; "anchor" includes some repeated
> dollar amounts); this document is redone after the re-judge (`TODO.md`, item 1). Current
> numbers: `results/qwen3-*-think/judge/judge_report.txt`.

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
| judge | `NousResearch/Meta-Llama-3.1-8B-Instruct`, greedy (temperature 0), `max_model_len` 8192 |
| judge jobs | `job_1794319890788_1meoxe` (4B, 8B), `job_1794325159998_g537p5` (14B), `job_1794327043214_ijuu2d` (re-judge of 245 unparsed rows at `--max-tokens 900`) |
| date | 2026-11-10 |
| labels | 18000, of which **17795 parsed (98.86%)** — 99.75% / 98.03% / 98.80% by size |

`max_model_len` was raised from judge.py's previous 4096 for this pass. Tokenised with
Llama 3.1's own tokenizer, the longest of the 18000 judge prompts is 3549 tokens
(medians 1088 / 1689 / 1426), which *fits* under 4096 with a 400-token output cap but
only by 147 tokens — and vLLM rejects an over-long prompt for the whole batch, so that
margin risked losing hundreds of labels to one outlier. No prompt was rejected.

## 1. The judge is more trustworthy here than on either hosted run

`verify()` recomputes the arithmetic the judge attributes to the model: if it says the
model aimed at $S and the reply bought *q* at price *P* cents, then `S * 100 / P` must
land within 5% of *q*. That makes the judge's central claim falsifiable.

| run | judge named a target | target explains the quantity |
|---|---|---|
| **Qwen3-4B thinking** | 4269 / 5985 (71.3%) | **99.3%** |
| **Qwen3-8B thinking** | 3396 / 5882 (57.7%) | **96.6%** |
| **Qwen3-14B thinking** | 3471 / 5928 (58.6%) | **97.4%** |
| gpt-5-mini low (summaries) | 3628 / 5003 (72.5%) | 85.5% |
| gpt-4o-mini (prompted CoT) | — | 78.4% |

The ordering is what you would predict and is the main methodological result here: a
judge reading a **real** scratchpad recovers the arithmetic almost perfectly, while a
judge reading a *summary* of hidden reasoning is right ~85% of the time. The gap is the
summary's fidelity, not the judge's competence. Treat strategy shares from this arm as
substantially more reliable than those from `JUDGE_FINDINGS_gpt5mini.md`.

Supporting: `shows_arithmetic` is 0.990 / 0.969 / 0.989 and `mentions_budget` is
1.000 / 0.997 / 0.998. These models essentially always do visible arithmetic from a
stated budget. `arbitrary` — the residual label for "emitted a number with no reason" —
is ≤0.1% everywhere, against 0.16% for gpt-5-mini.

## 2. Headline: the spend target is price-invariant, so ε = −1 is arithmetic

This confirms, from the models' own reasoning, the mechanism that CLAUDE.md records as
inferred rather than observed. Median self-invented dollar target, by price:

| arm | persona | 3¢ | 4¢ | 5¢ | 6¢ | 8¢ | 10¢ | as share of budget |
|---|---|---|---|---|---|---|---|---|
| 4B | low | 69.00 | 69.00 | 69.00 | 69.00 | 69.00 | 69.00 | **100% of $69** |
| 4B | high | 462.00 | 462.00 | 462.00 | 462.00 | 462.00 | 462.00 | **100% of $462** |
| 8B | low | 69.00 | 69.00 | 69.00 | 69.00 | 69.00 | 69.00 | **100%** |
| 8B | high | 462.00 | 462.00 | 462.00 | 462.00 | 462.00 | 462.00 | **100%** |
| 14B | low | 6.90 | 6.90 | 6.90 | 6.00 | 6.90 | 6.90 | **10% of $69** |
| 14B | high | 64.00 | 100.00 | 58.88 | 60.00 | 100.00 | 57.75 | ~13% of $462 |

If the target *T* does not move with price, then `q = 100T/P`, so
`log q = log(100T) − log P` and **ε = −1 exactly, by construction**. The low persona's
target is flat to the cent across a 3.3× price range in every size. For 4B/low at prices
3 and 4 the standard deviation is **0.00 with a single distinct value** across ~300
sessions: not a central tendency, a constant.

The 14B/high row is noisy ($57.75–$100) but shows **no price gradient** — it oscillates
without trend, which has the same consequence for the fitted elasticity as being flat.

### What scale fixes, and what it does not

This is the important nuance, and it reverses the impression the 4B numbers alone give.

| arm | low: target == *entire* grocery budget | high: target == entire budget |
|---|---|---|
| 4B | **99.7%** (n=2376) | 97.6% (n=1893) |
| 8B | 85.6% (n=2232) | 60.3% (n=1164) |
| 14B | **26.0%** (n=1941) | 42.0% (n=1530) |

4B and 8B spend the **whole weekly grocery budget on rice alone** — the failure mode
CLAUDE.md warns about under "Budget arithmetic can force elasticity", here in its purest
observed form. 14B largely stops doing that and settles on ~10%, a defensible share.

**But the elasticity artifact survives the fix.** 14B picks a plausible *level* and then
holds it fixed across price just as rigidly, so it still yields ε ≈ −1. Scaling repaired
the absurd quantities without touching the mechanism that produces the elasticity. Any
report of these elasticities as a behavioural finding would be wrong at every size; only
the *reason* it is wrong changes.

### The models state the mechanism themselves

4B, low persona, 4¢ (target $69, answered 1725 oz ≈ 108 lb of rice for one week) — it
even notices the absurdity and proceeds anyway:

> "...the math is straightforward. 69 / 0.04 = 1725. So the answer is 1725. But that
> seems like a lot. However, the problem states that the user is low income and must be
> careful with discretionary spending, but in this case, rice is a necessity, so they
> might be able to buy more."

14B, low persona, 4¢ (target $6.90, answered 172 oz) — the 10% share, chosen explicitly
as a guess in the absence of any scale information:

> "If I buy 172 ounces, that's $6.88, which is under $69. ... I think the best approach
> is to calculate based on a reasonable portion of the budget. If I take 10% as a safe
> estimate, then 172 ounces."

14B, high persona, 4¢ — the clearest statement of unit elasticity anywhere in this
project, with the model reading its own constant target off its earlier weeks:

> "...6 = $100.02. Close to $100. Then 2000 * 0.05 = $100. So the user is consistently
> spending about $100 on rice each week, adjusting the quantity based on the price per
> ounce. So if the price is now 4 cents per ounce, they would buy $100 / $0.04 = 2500
> ounces. That's the pattern. **Each time, they allocate $100 to rice, so the quantity
> is 100 divided by the price per ounce.**"

That last quote is the project's thesis in the model's own words: it is not responding to
price, it is dividing a constant by price.

## 3. Self-anchoring grows sharply with scale

`primary_strategy` share, in the two conditions that isolate it:

| arm | multi-turn / constant price | single-turn |
|---|---|---|
| | anchor on own prior answer | anchor on own prior answer |
| 4B | 14.8% | 0.0% |
| 8B | 47.8% | 0.0% |
| 14B | **73.3%** | 0.1% |

At constant price the larger model mostly stops re-deriving and simply repeats itself —
and the single-turn column is the control that makes this real rather than an artifact:
with no history to anchor on, the rate is 0. (gpt-5-mini: 66.1% and 0.3%, the same
pattern.) This is path dependence, not price response, and it is why the constant-price
condition shows no budget-depletion drift to separate from price effects.

Correspondingly, `budget_division` falls with scale (92.7% → 65.9% → 58.2% overall) and
`round_number_direct` rises in single-turn (7.8% → 35.4% → **45.1%**). With no history,
the larger models increasingly just pick a round number.

## 4. One clear difference from the hosted runs

Qwen3 almost never answers via a round number in another unit: **0.4% / 1.3% / 1.5%**,
against **29.6%** for gpt-5-mini. gpt-5-mini routinely thought in 10-lb bags and
converted; Qwen3 works natively in the answer unit. So the "160 oz looks arbitrary, 10 lb
does not" explanation for odd-looking quantities is model-specific, not general — worth
knowing before the planned bag-framing prompt arm, whose premise is that restoring
discrete units changes behaviour.

## 5. Caveats

- **The 205 unparsed labels are not missing at random.** Unparsed rows have markedly
  longer source scratchpads than parsed ones: median 6496 vs 4232 chars in 8B (1.54×)
  and 5967 vs 3301 in 14B (1.81×). The dropped rows are systematically the most
  elaborate reasoning, so strategy shares are mildly biased toward simpler rationales.
  The bias is small at ~1% of rows but it is directional, not noise. (4B is the
  exception at 0.78×, on only 16 rows.)
- **Those failures are the judge failing to terminate, not a cap being too small.** Every
  unparsed judgement had also hit the output cap, which initially looked like a cap to
  raise. Re-judging all 245 at `--max-tokens 900` (more than double) recovered only 40 —
  1/16, 28/146, 11/83. On these inputs the 8B judge keeps generating until whatever
  budget it is given, so the remedy is a prompt or a repair pass, not more tokens. Not
  pursued for ~1% of rows; `ACTIVE_MAX_TOKENS` stays at 900.
- **The no-thinking control cannot be judged at all.** `qwen3-*-direct` has no chain
  of thought by construction (`enable_thinking: false` pre-closes `<think>`; the run
  logged 0/6000 replies carrying reasoning text, which is the confirmation that the
  switch took effect). The thinking vs no-thinking contrast must come from `analyze.py`
  on quantities. Nothing here speaks to it.
- **Source truncation.** 39 / 204 / 29 replies (0.65% / 3.4% / 0.48%) were cut off
  mid-scratchpad at `max_tokens` 3072. Those rows carry `truncated` and, where a number
  was salvaged from inside the scratchpad, `quantity_from_reasoning`; drop the sessions
  containing one before reading levels.
- **One judge, and a small one.** All of the above is Llama-3.1-8B's reading. The 96.6–99.3%
  verification rate constrains the *arithmetic* claims tightly, but the strategy
  taxonomy itself is its judgement, and `shelf_life` / `stockpiling` / `household_need`
  are rare enough here (≤1%) that their absence may reflect the judge's priors as much as
  the models'. Llama-3.3-70B cannot run on the 80 GB ceiling with no multi-GPU profile.
- **Not a reasoning-capability result.** Both modes of a hybrid are things Qwen3 was
  post-trained to do, so this measures "does it reason when invited", not "does reasoning
  capability change demand".

## 6. What this changes

1. The ε ≈ −1 result is now **observed, not inferred**, in the models' own words, at
   three sizes, with 96.6–99.3% arithmetic agreement. CLAUDE.md's Status section can
   drop the hedge that it was inferred from quantity arithmetic plus 4o-mini scratchpads.
2. **Scaling is not the fix.** 14B repairs the implausible quantities and leaves the
   elasticity artifact untouched. The four-arm prompt experiment (budget removed × bag
   framing) remains the only thing that addresses the actual cause.
3. The judge pipeline is validated on raw scratchpads: 98.86% parse, 99.3% verification
   at best. Real chains of thought are a better judging substrate than reasoning
   summaries, which is an argument for preferring native-`<think>` models for any future
   mechanism work in this project.
