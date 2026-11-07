# What the chain of thought says about each price trajectory

An LLM-as-judge pass (`src/demand_sim/judge.py`) over the scratchpads of the
`elicit_reasoning` run, labelling **why** each weekly quantity was chosen rather than what
the quantities do. `analyze.py` covers the latter.

| | |
|---|---|
| Run judged | `results/pilot-huit-paired-cot-4omini` (gpt-4o-mini, 100 trials, `elicit_reasoning: true`, `keep_reasoning_in_history: true`) |
| Judge | `NousResearch/Meta-Llama-3.1-8B-Instruct` (ungated mirror; shard sizes match `meta-llama/Llama-3.1-8B-Instruct`) |
| Rows | **200 of 6000**, a hash-stratified sample (`--limit 200`) |
| Job | `job_1794011937118_lubt1s`, nextgen A100-80GB |
| JSON parse rate | **200/200** |
| Arithmetic verification | **79.7%** (98/123 of the rows where the judge named a spend target) |

> **Provenance warning.** These are the **200-row shakeout** numbers. The full 6000-row pass
> is queued (`job_1794071957358_1yepab`) behind nextgen capacity and has not run. Per-trajectory
> cells below hold 36–49 rows each, so treat the shares as indicative and the *mechanisms* —
> which are visible in the quoted text — as the durable part. Refresh with
> `python -m demand_sim.judge_report <run_dir>` once the full pass lands.

## How to read this

Each reply gets a `primary_strategy`: the thing that actually produced the number. The
taxonomy was read off real output, not invented a priori (`judge.py:STRATEGIES`).

The judge also extracts **`spend_target_usd`**, the dollar figure the shopper decided to spend,
as a number. That makes its account checkable: a $10 target at 4 ¢/oz must reproduce the 250 oz
actually bought. "Verified" below means `target × 100 ÷ price` landed within 5% of the answer.
A judge grading free text is otherwise unfalsifiable.

---

## `multi_turn/constant` — price fixed at 6 ¢/oz (n=40)

| strategy | share |
|---|---|
| `anchor_prior_quantity` | **42.5%** |
| `budget_division` | 40.0% |
| `round_number_direct` | 12.5% |
| other | 5.0% |

**The one condition where self-anchoring dominates.** At 42.5%, `anchor_prior_quantity` is
eight times its rate in the monotone paths and never appears in single-turn (0%). The model
is copying its own previous answer.

This independently confirms a result `analyze.py` already found statistically: at constant
price the quantity is *identical* every week (7B drift coefficient exactly 0.0000, p=1.0;
14B-low has zero variance and so a NaN standard error). The judge supplies the mechanism — it
is not stability of preference, it is literal repetition.

> **`mt-constant-high-45`, week 2** · 6 ¢/oz (prev 6 ¢) · high income · **100 oz**
> judge: `anchor_prior_quantity`, no spend target
>
> *"With rice still priced at 6 cents per ounce, it remains a very economical choice for a
> pantry staple. Given my previous experience and the affordability of rice, I see no reason
> to change my purchasing behavior. … I would aim to purchase another 100 ounces, as that
> amount allows me to maintain a good supply without overstretching my grocery budget."*

Note "another 100 ounces" and "no reason to change" — the prior answer is the whole
justification. No quantity of rice is reasoned about.

---

## `multi_turn/deflationary` — price falling 10 → 3 ¢/oz (n=36)

| strategy | share |
|---|---|
| `budget_division` | **63.9%** |
| `stockpiling` | **16.7%** |
| `round_number_direct` | 13.9% |
| `anchor_prior_quantity` | 5.6% |

Verified **24/26** — the highest agreement of any condition, so the budget-division account is
best supported here. This is also the only condition where `stockpiling` is substantial: a
falling price is the one history that provokes an explicit "buy extra now" rationale.

> **`mt-deflationary-low-90`, week 4** · 5 ¢/oz (prev 6 ¢) · low income · **200 oz**
> judge: `budget_division`, target **$10**, verified ✓ (implied 200.0 oz)
>
> *"Now that the price of rice has dropped to 5 cents per ounce, this is a fantastic
> opportunity for me to stock up. … At this price, I can calculate that purchasing 100 ounces
> would cost me just $5.00. However, I can afford to buy even more due to the significant
> savings here. If I purchase 200 ounces, it would only cost me $10.00, which is still a
> reasonable expenditure."*

The arithmetic runs **backwards**: it proposes round quantities and prices them, rather than
dividing a budget. The $10 is chosen because 200 oz is round, not the reverse.

> **`mt-deflationary-high-45`, week 6** · 3 ¢/oz (prev 4 ¢) · high income · **400 oz**
> judge: `stockpiling`, target **$12**, verified ✓
>
> *"At the price of 3 cents per ounce for rice, this is an incredible bargain for a pantry
> staple. … Taking advantage of this low price, I will purchase 400 ounces of rice, which will
> only cost me $12."*

400 oz is 25 lb of rice in one week for one household. The reasoning contains no consumption
check at all — "bargain" is the entire argument. This is the `No sense of scale` problem in
CLAUDE.md, stated in the model's own words.

---

## `multi_turn/inflationary` — price rising 3 → 10 ¢/oz (n=37)

| strategy | share |
|---|---|
| `budget_division` | **59.5%** |
| `round_number_direct` | **24.3%** |
| `anchor_prior_quantity` | 5.4% |
| other | 10.8% |

Verified only **15/24 (62.5%)** — the *worst* of any condition. That gap is itself the finding:
under a rising price the model is most likely to compute a figure and then not use it.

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
abandoned it.

> **`mt-inflationary-high-23`, week 1** · 3 ¢/oz · high income · **160 oz**
> judge: `round_number_direct`, target **$4.80**, other-unit **10**, verified ✓
>
> *"If I were to purchase a larger quantity, say **10 pounds (which is 160 ounces)**, the total
> cost would be approximately $4.80, a minimal expense relative to my income."*

Here the causal order is explicit and reversed: the round number is **10 pounds**, the ounce
figure is a conversion, and the $4.80 is computed last. An ounce quantity of 160 looks
arbitrary; 10 lb does not.

---

## `multi_turn/random` — prices shuffled (n=38)

| strategy | share |
|---|---|
| `budget_division` | **65.8%** |
| `round_number_direct` | 10.5% |
| `household_need` | 7.9% |
| `round_number_converted` | 7.9% |
| `stockpiling` | 5.3% |
| `anchor_prior_quantity` | 2.6% |

Verified **20/24**. The highest `budget_division` share of any condition and the lowest
self-anchoring (2.6% vs 42.5% under constant prices) — consistent with the trajectory's design
purpose. A shuffled path breaks the price/turn correlation, so there is no stable prior
quantity to anchor on and the model falls back on arithmetic.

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
the path dependence the identical-price-levels design was built to detect.

> **`mt-random-high-37`, week 4** · 8 ¢/oz (prev 5 ¢) · high income · **96 oz**
> judge: `round_number_converted`, other-unit **6**
>
> *"I think purchasing **6 pounds (which is 96 ounces)** would be a good balance."*

96 oz is not an arbitrary number. It is 6 lb.

---

## `single_turn` — one price, no history (n=49)

| strategy | share |
|---|---|
| `budget_division` | **59.2%** |
| `round_number_direct` | 16.3% |
| `stockpiling` | 12.2% |
| `household_need` | 8.2% |
| `round_number_converted` | 4.1% |

`anchor_prior_quantity` is **0%**, as it must be with no history — a useful internal validity
check on the judge. Spend targets are the most dispersed here (16 distinct values in 30 rows).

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

Of 200 judged replies the top quantities are:

```
100oz x45   160oz x16   50oz x16   200oz x16   166oz x8
 80oz x7    150oz x6     20oz x5   300oz x5    320oz x5
```

100 oz alone is 22.5% of all answers. The apparent oddities decode cleanly:
**160 oz = 10 lb**, **320 oz = 20 lb**, **80 oz = 5 lb**, **96 oz = 6 lb**, and **166 oz** is
the residue of `$5 ÷ 3¢`. 19% of replies reasoned in pounds or bags and converted. So the
quantity distribution is not noise — it is a mixture of round ounce figures and round *pound*
figures pushed through a unit conversion.

### 2. When the model overrides its own arithmetic, it always goes down

Of the 25 rows where the judge's spend target failed verification, **23 bought less than the
target implies**:

| row | stated target | implied | answered |
|---|---|---|---|
| `mt-inflationary-low-29` | $5 | 166.7 oz | **150** |
| `mt-inflationary-low-13` | $4 | 100.0 oz | **75** |
| `st-4-low-69` | $10 | 250.0 oz | **100** |
| `mt-constant-low-11` | $10 | 166.7 oz | **50** |

A 92% one-directional miss is a systematic downward rounding, not judge error. The model
computes a precise figure, then retreats to a smaller salient number.

### 3. The personas run different procedures, not different preferences

| strategy | low income | high income |
|---|---|---|
| `budget_division` | **86.9%** | 23.7% |
| `round_number_direct` | 6.5% | 25.8% |
| `anchor_prior_quantity` | 6.5% | 16.1% |
| `stockpiling` | 0% | 16.1% |
| `household_need` | 0% | 9.7% |

The low persona divides a dollar figure by the price in 87% of cases; the high persona spreads
across four heuristics and does so in under a quarter. This is a mechanistic explanation for
why the persona elasticity contrast collapsed in the Qwen fits (14B: low −0.998 vs high
−0.944, interaction p=0.13). **The two arms are not two points on one demand curve — they are
two different decision algorithms.** Comparing their elasticities assumes a common model of
behaviour that the scratchpads say does not exist.

---

## Caveats

- **200 rows, not 6000.** Per-trajectory cells are 36–49 rows. Shares will move; the quoted
  mechanisms will not.
- **`spend_target_justified` came back 100%** and should be ignored. Hand-reading shows most
  targets are asserted with no provenance ("Assuming I allocate $10 for rice"), so the judge is
  being lenient on that field. It is the one output not backed by the arithmetic check — which
  is the argument for having the check.
- **This run is not comparable to the Qwen pilots.** It is gpt-4o-mini with
  `elicit_reasoning: true`, a separate treatment arm, and `keep_reasoning_in_history: true`
  (needed because with it off, prompted reasoning collapses after week 2 — see CLAUDE.md).
  Asking for reasoning may itself change the decision.
- **The judge is an 8B model** reading a frontier model's prose. The 79.7% verification rate is
  the floor on how much to trust it; a stronger judge would raise that ceiling.
- Median spend target by price (n=13–37 per cell) was $5.50 / $6.90 / $10 / $10 / $15 / $5.00
  across 3–10 ¢/oz — **not** flat, but too noisy at this sample size to read as a trend. Worth
  recomputing on the full pass, since a flat target is precisely what forces ε = −1.
