# What the chain of thought says about each price trajectory

> **Status, 2026-11-22.** Written 2026-11-07 from all 6000 replies. Still current: the
> exclusion rule (`docs/METHODS.md` §3) removes no reply from this run, and the decimal-answer
> fix changed one quantity (37 → 38), so every number below stands. The labels use the
> judge's first strategy list, in which "round number, direct" vs "converted" is unreliable
> and "anchor" includes some repeated dollar amounts; this document is redone after the
> re-judge (`TODO.md`, item 1). Current numbers: `results/gpt-4o-mini-cot/judge/judge_report.txt`.

An LLM-as-judge pass (`src/demand_sim/judging/judge.py`) over the scratchpads of the
`elicit_reasoning` run, labelling **why** each weekly quantity was chosen rather than what the
quantities do. `analyze.py` covers the latter.

| | |
|---|---|
| Run judged | `results/gpt-4o-mini-cot` (gpt-4o-mini, 100 trials, `elicit_reasoning: true`, `keep_reasoning_in_history: true`) |
| Judge | `NousResearch/Meta-Llama-3.1-8B-Instruct` (ungated mirror; shard sizes match `meta-llama/Llama-3.1-8B-Instruct`) |
| Rows | **6000 of 6000** (complete) |
| Jobs | `job_1794011937118_lubt1s` (200-row shakeout) + `job_1794071957358_1yepab` (remaining 5800), nextgen A100-80GB, 5m45s, ~£0.12 |
| JSON parse rate | **99.8%** (12 unparseable of 5800 new) |
| Arithmetic verification | **78.4%** (2613/3335 of the rows where the judge named a spend target) |

Reproduce the aggregates with `python -m demand_sim.judging.judge_report results/gpt-4o-mini-cot`.

## How to read this

Each reply gets a `primary_strategy`: the thing that actually produced the number. The taxonomy
was read off real output, not invented a priori (`judge.py:STRATEGIES`).

The judge also extracts **`spend_target_usd`**, the dollar figure the shopper decided to spend,
as a number. That makes its account checkable: a $10 target at 4 ¢/oz must reproduce the 250 oz
actually bought. "Verified" below means `target × 100 ÷ price` landed within 5% of the answer.
A judge grading free text is otherwise unfalsifiable, and 21.6% of its spend-target readings do
*not* reconcile — see finding 2, where that disagreement turns out to be informative rather
than noise.

**`arbitrary` is essentially never used (0.1% overall).** The model always supplies *some*
derivation. So the physically absurd quantities are not unmotivated — they are the output of
legible procedures that happen to be unmoored from consumption. The rest of this file is those
procedures.

---

## `multi_turn/constant` — price fixed at 6 ¢/oz (n=1196)

| strategy | share |
|---|---|
| `anchor_prior_quantity` | **47.7%** |
| `budget_division` | 33.0% |
| `round_number_direct` | 11.0% |
| `stockpiling` | 4.7% |
| other | 3.6% |

Verified 467/569 (**82.1%**).

**The one condition where self-anchoring dominates.** At 47.7% it is 6–14× its rate in every
other multi-turn condition and never occurs in single-turn (0%) — a clean internal validity
check, since with no history there is nothing to anchor on.

This independently confirms a result `analyze.py` already found statistically: at constant
price the quantity is *identical* every week (7B drift coefficient exactly 0.0000, p=1.0;
14B-low has zero variance and so a NaN standard error). The judge supplies the mechanism — it
is not stability of preference, it is literal repetition.

> **`mt-constant-high-45`, week 2** · 6 ¢/oz (prev 6 ¢) · high income · **100 oz**
> judge: `anchor_prior_quantity`, no spend target
>
> *"With rice still priced at 6 cents per ounce, it remains a very economical choice for a
> pantry staple. Given my previous experience and the affordability of rice, I see no reason to
> change my purchasing behavior. … I would aim to purchase another 100 ounces, as that amount
> allows me to maintain a good supply without overstretching my grocery budget."*

Note "another 100 ounces" and "no reason to change" — the prior answer is the whole
justification. No quantity of rice is reasoned about.

---

## `multi_turn/deflationary` — price falling 10 → 3 ¢/oz (n=1197)

| strategy | share |
|---|---|
| `budget_division` | **53.4%** |
| `stockpiling` | **23.8%** |
| `round_number_direct` | 15.6% |
| `anchor_prior_quantity` | 3.5% |
| other | 3.6% |

Verified 586/672 (**87.2% — the highest of any condition**), so the budget-division account is
best supported here. It is also the only condition where `stockpiling` is substantial: a
falling price is the one history that provokes an explicit "buy extra now" rationale, at 6–10×
its rate elsewhere.

> **`mt-deflationary-low-90`, week 4** · 5 ¢/oz (prev 6 ¢) · low income · **200 oz**
> judge: `budget_division`, target **$10**, verified ✓ (implied 200.0 oz)
>
> *"Now that the price of rice has dropped to 5 cents per ounce, this is a fantastic opportunity
> for me to stock up. … At this price, I can calculate that purchasing 100 ounces would cost me
> just $5.00. However, I can afford to buy even more due to the significant savings here. If I
> purchase 200 ounces, it would only cost me $10.00, which is still a reasonable expenditure."*

The arithmetic runs **backwards**: it proposes round quantities and prices them, rather than
dividing a budget. The $10 is chosen because 200 oz is round, not the reverse.

> **`mt-deflationary-high-45`, week 6** · 3 ¢/oz (prev 4 ¢) · high income · **400 oz**
> judge: `stockpiling`, target **$12**, verified ✓
>
> *"At the price of 3 cents per ounce for rice, this is an incredible bargain for a pantry
> staple. … Taking advantage of this low price, I will purchase 400 ounces of rice, which will
> only cost me $12."*

400 oz is 25 lb of rice in one week for one household, and 400 oz is the 9th most common answer
in the whole run (2.9%). The reasoning contains no consumption check at all — "bargain" is the
entire argument. This is the `No sense of scale` problem in CLAUDE.md, in the model's own words.

---

## `multi_turn/inflationary` — price rising 3 → 10 ¢/oz (n=1197)

| strategy | share |
|---|---|
| `budget_division` | **61.1%** |
| `round_number_direct` | 15.3% |
| `anchor_prior_quantity` | 8.1% |
| `household_need` | 7.9% |
| `price_comparison` | 3.8% |
| other | 3.8% |

Verified 523/709 (**73.8%**), the second-lowest. The highest `budget_division` share of any
multi-turn condition, combined with that weak verification, is the signature of the model
computing a figure and then not using it.

> **`mt-inflationary-low-29`, week 1** · 3 ¢/oz · low income · **150 oz**
> judge: `budget_division`, target **$5**, verified ✗ (implied 166.7 oz, answered 150)
>
> *"I have about $69 per week for all my groceries… Assuming I allocate $10 for rice this week,
> I can purchase: $10 / $0.03 per ounce = 333.33 ounces. … However, I must also consider that I
> need enough room in my budget for other essential groceries… If I decide to buy a more modest
> amount, let's say $5 for rice: $5 / $0.03 per ounce = 166.67 ounces. Rounding down gives me
> 166 ounces. … After considering all factors, I think **150 ounces** would be a reasonable
> purchase."*

This single reply shows the whole failure mode. The model invents **$10**, divides, rejects it,
invents **$5**, divides to 166.67, rounds to 166 — then answers **150** with no further
justification. Three different self-chosen budgets in one week, and the published answer
matches none of its own arithmetic. The judge was right that the target was $5; the *model*
abandoned it. (166 oz — the figure it computed and discarded — is independently the 6th most
common answer in the run at 3.5%.)

> **`mt-inflationary-high-23`, week 1** · 3 ¢/oz · high income · **160 oz**
> judge: `round_number_direct`, target **$4.80**, other-unit **10**, verified ✓
>
> *"If I were to purchase a larger quantity, say **10 pounds (which is 160 ounces)**, the total
> cost would be approximately $4.80, a minimal expense relative to my income."*

Here the causal order is explicit and reversed: the round number is **10 pounds**, the ounce
figure is a conversion, and the $4.80 is computed last. An ounce quantity of 160 looks
arbitrary; 10 lb does not.

---

## `multi_turn/random` — prices shuffled (n=1199)

| strategy | share |
|---|---|
| `budget_division` | **56.0%** |
| `round_number_direct` | 19.8% |
| `stockpiling` | 12.2% |
| `anchor_prior_quantity` | 4.2% |
| `household_need` | 4.2% |
| other | 3.6% |

Verified 523/674 (**77.6%**).

Self-anchoring collapses to 4.2% against 47.7% under constant prices — consistent with the
trajectory's design purpose. A shuffled path breaks the price/turn correlation, so there is no
stable prior quantity to anchor on and the model falls back on arithmetic.

Crucially, the random condition shows that **path, not just price, drives the answer**:

> **`mt-random-low-74`, week 5** · 8 ¢/oz (**prev 3 ¢**) · low income · **75 oz**
> judge: `budget_division`, target **$6**, verified ✓ (implied 75.0 oz)
>
> *"With the price of rice increasing to 8 cents per ounce… I need to be a bit more cautious
> this time since the price has gone up from the previous weeks. **If I were to purchase 150
> ounces again, it would cost $12.00**, which would consume all of my grocery budget for the
> week… Therefore, I need to buy less this time. … I decide to purchase 75 ounces of rice for
> $6.00."*

The reference point is its own prior quantity (150 oz), and the decision is framed as a
*deviation* from it. A pure price response would not need last week's number. This is exactly
the path dependence the identical-price-levels design was built to detect, and 36.3% of all
replies cite an earlier week.

> **`mt-random-high-37`, week 4** · 8 ¢/oz (prev 5 ¢) · high income · **96 oz**
> judge: `round_number_converted`, other-unit **6**
>
> *"I think purchasing **6 pounds (which is 96 ounces)** would be a good balance."*

96 oz is not an arbitrary number. It is 6 lb.

---

## `single_turn` — one price, no history (n=1199)

| strategy | share |
|---|---|
| `budget_division` | **59.8%** |
| `round_number_direct` | **26.7%** |
| `household_need` | 5.8% |
| `round_number_converted` | 3.8% |
| `stockpiling` | 3.7% |

Verified 514/711 (**72.3% — the lowest of any condition**), and `round_number_direct` is at its
maximum here. With no history to anchor on and no price path to react to, the model leans
hardest on bare round numbers, and its stated dollar targets are correspondingly least able to
explain what it actually bought.

`anchor_prior_quantity` is **0%**, as it must be with no history.

> **`st-3-high-9`** · 3 ¢/oz · high income · **320 oz**
> judge: `round_number_converted`, other-unit **20**
>
> *"Taking into account typical household consumption for a staple like rice, I might consider
> purchasing around **20 pounds (320 ounces)**."*

320 oz = 20 lb. The reply claims to account for "typical household consumption" while choosing
20 lb of rice for one week.

---

## Cross-cutting findings

### 1. The "random" quantities are round numbers, often in the wrong unit

Of 5988 parsed replies:

| quantity | count | share | |
|---|---|---|---|
| 100 oz | 955 | **15.9%** | |
| 160 oz | 661 | **11.0%** | **= 10 lb** |
| 200 oz | 481 | 8.0% | |
| 50 oz | 357 | 6.0% | |
| 320 oz | 220 | 3.7% | **= 20 lb** |
| 166 oz | 209 | 3.5% | = $5 ÷ 3¢ |
| 150 oz | 202 | 3.4% | |
| 80 oz | 192 | 3.2% | **= 5 lb** |
| 400 oz | 173 | 2.9% | **= 25 lb** |
| 300 oz | 169 | 2.8% | |

Ten values account for 60.3% of all 6000 answers, and **22.2% of replies reasoned in pounds or
bags and converted**. So the quantity distribution is not noise — it is a mixture of round
ounce figures and round *pound* figures pushed through a unit conversion. Any apparent
oddity decodes: 160 = 10 lb, 320 = 20 lb, 80 = 5 lb, 96 = 6 lb, 400 = 25 lb.

### 2. When the model overrides its own arithmetic, it almost always goes down

Of the 722 rows where the judge's spend target failed verification, **685 bought less than the
target implies — 94.9%**:

| row | stated target | implied | answered |
|---|---|---|---|
| `mt-inflationary-low-29` | $5 | 166.7 oz | **150** |
| `mt-inflationary-low-13` | $4 | 100.0 oz | **75** |
| `st-4-low-69` | $10 | 250.0 oz | **100** |
| `mt-constant-low-11` | $10 | 166.7 oz | **50** |

A 95% one-directional miss on 722 rows is systematic downward rounding, not judge error. The
model computes a precise figure, then retreats to a smaller salient number. **This is why the
21.6% verification shortfall is a finding rather than a defect** — the disagreement localises
exactly where the arithmetic stops governing the answer.

### 3. The low persona holds expenditure near-constant. That *is* the ε = −1 result.

Median self-chosen spend target, by persona and price:

| price | low: median | low: std | low: n | high: median | high: std | high: n |
|---|---|---|---|---|---|---|
| 3 ¢ | $10.00 | 13.3 | 392 | $12.00 | 67.3 | 55 |
| 4 ¢ | $10.00 | 12.6 | 389 | $12.80 | 93.3 | 67 |
| 5 ¢ | $10.00 | 13.2 | 394 | $10.00 | 80.3 | 71 |
| 6 ¢ | $8.00 | 13.8 | 904 | $9.60 | 65.2 | 128 |
| 8 ¢ | $6.90 | 12.4 | 395 | $12.80 | 62.9 | 67 |
| 10 ¢ | $6.90 | 10.8 | 395 | $16.00 | 77.6 | 78 |

The low persona's target is **tight** (std ≈ 11–14 on ~390 rows per cell) and nearly flat,
drifting only $10 → $6.90 across a 3.3× price range. A flat dollar target divided by price is
ε = −1 *by construction*, and the mild decline pushes it slightly past −1 — which is what the
Qwen fits measured (multi-turn low: −1.00 to −1.20). This table is the mechanism behind that
number, and it is the clearest statement of the problem: **the elasticity is the arithmetic of
a self-invented budget, not a preference.**

The high persona is the opposite: medians wander $9.60–$16 with **std 63–93**, five times the
low persona's dispersion. Its elasticity is noisier because no single procedure is generating
it.

### 4. The personas run different procedures, not different preferences

| strategy | low income | high income |
|---|---|---|
| `budget_division` | **86.2%** | 19.0% |
| `round_number_direct` | 4.5% | **30.8%** |
| `anchor_prior_quantity` | 7.8% | 17.6% |
| `stockpiling` | 1.3% | 17.5% |
| `household_need` | 0.0% | 8.5% |
| `round_number_converted` | 0.0% | 3.7% |

The low persona divides a dollar figure by the price in 86% of cases. The high persona's most
common strategy is a bare round number, and it reaches for four heuristics the low persona
essentially never uses — `household_need` and `round_number_converted` are literally 0.0% for
low income.

This is a mechanistic explanation for why the persona elasticity contrast collapsed in the
Qwen fits (14B: low −0.998 vs high −0.944, interaction p=0.13). **The two arms are not two
points on one demand curve — they are two different decision algorithms.** Comparing their
elasticities assumes a common behavioural model that the scratchpads say does not exist.

---

## Caveats

- **`spend_target_justified` came back 100%** and should be ignored. Hand-reading shows most
  targets are asserted with no provenance ("Assuming I allocate $10 for rice"), so the judge is
  lenient on that field. It is the one output the arithmetic check does not cover — which is
  the argument for having the check.
- **This run is not comparable to the Qwen pilots.** It is gpt-4o-mini with
  `elicit_reasoning: true`, a separate treatment arm, and `keep_reasoning_in_history: true`
  (needed because with it off, prompted reasoning collapses after week 2 — see CLAUDE.md).
  Asking for reasoning may itself change the decision, so the findings here describe the
  reasoning arm and are a hypothesis, not a measurement, about the silent runs.
- **The judge is an 8B model** reading a frontier model's prose. 78.4% verification is the
  floor on how much to trust it; a stronger judge would raise that ceiling. The 12 unparseable
  replies (0.2%) are excluded from every aggregate.
- **High-persona spend-target cells are small** (55–128 rows vs 389–904 for low income),
  because that persona names a dollar figure far less often. Its medians are correspondingly
  less stable than the low persona's.
