# What the chain of thought says about each price trajectory

> **Status, 2026-11-24.** Redone from the re-judge (`TODO.md`, item 1): every label, number
> and table below comes from the judge's revised strategy list (commit `e389e77`), run over
> all 6000 replies. `round_number_direct` and `round_number_converted` are now one label,
> `round_number`, with the unit carried by the separate `quantity_in_other_unit` field; the
> old `anchor_prior_quantity` is split into `repeat_prior_quantity` and `repeat_prior_spend`;
> `budget_division` now means choosing a *new* dollar amount and dividing. The exclusion rule
> (`docs/METHODS.md` §3) removes no reply from this run. Each cross-cutting finding says
> whether it survives the new labels. Current numbers:
> `results/gpt-4o-mini-cot/judge/judge_report.txt`.
>
> **2026-11-27: the `repeat_prior_spend` share is an undercount; don't cite it.** As in
> gpt-5-mini (`JUDGE_FINDINGS_gpt5mini.md` §3), the judge files most replies that keep last
> week's dollars under `budget_division`. Read the two as one family, "divide a dollar amount
> by the price" (`mechanism.png` panel (a) merges them). The exact, judge-free count
> (`results/gpt-4o-mini-cot/elasticity/spend_anchor.txt`; moving paths, weeks 2–6, within
> 2%) has the spend equal to last week's in **47.8%** of weeks for low income and **21.7%**
> for high, where the judge labels 16 and 2 replies `repeat_prior_spend`.

An LLM-as-judge pass (`src/demand_sim/judging/judge.py`) over the scratchpads of the
`elicit_reasoning` run, labelling **why** each weekly quantity was chosen rather than what the
quantities do. `analyze.py` covers the latter.

| | |
|---|---|
| Run judged | `results/gpt-4o-mini-cot` (gpt-4o-mini, 100 trials, `elicit_reasoning: true`, `keep_reasoning_in_history: true`) |
| Judge | `NousResearch/Meta-Llama-3.1-8B-Instruct` (ungated mirror; shard sizes match `meta-llama/Llama-3.1-8B-Instruct`) |
| Rows | **6000 of 6000** (complete) |
| Job | `job_1795560377378_cyfje7`, nextgen L40: one job re-judging five runs, ~1h38m and ~£1.55 for all five. (First pass: `job_1794011937118_lubt1s` + `job_1794071957358_1yepab`.) |
| JSON parse rate | **100%** (0 unparseable of 6000) |
| Arithmetic verification | **76.2%** (2580/3387 of the rows where the judge named a spend target) |

Reproduce the aggregates with `python -m demand_sim.judging.judge_report results/gpt-4o-mini-cot`.

## How to read this

Each reply gets a `primary_strategy`: the thing that actually produced the number. The taxonomy
was read off real output, not invented a priori (`judge.py:STRATEGIES`), and revised after
checking all five judged arms: the judge could not tell a round number in ounces from one in
pounds, so those are now one label, and "repeated last week" mixed repeating the quantity
with repeating the dollar amount, so those are now two.

The judge also extracts **`spend_target_usd`**, the dollar figure the shopper decided to spend,
as a number. That makes its account checkable: a $10 target at 4 ¢/oz must reproduce the 250 oz
actually bought. "Verified" below means `target × 100 ÷ price` landed within 5% of the answer.
A judge grading free text is otherwise unfalsifiable, and 23.8% of its spend-target readings do
*not* reconcile — see finding 2, where that disagreement turns out to be informative rather
than noise.

Separately, **`quantity_in_other_unit`** records the round number when the reply reasoned in
pounds or bags and converted (10 for "10 pounds"). It is set whatever the primary strategy,
so it is what finding 1 is now built on.

**`arbitrary` is essentially never used (3 of 6000 replies, 0.05%).** The model always
supplies *some* derivation. So the physically absurd quantities are not unmotivated — they are
the output of legible procedures that happen to be unmoored from consumption. The rest of this
file is those procedures.

---

## `multi_turn/constant` — price fixed at 6 ¢/oz (n=1200)

| strategy | share |
|---|---|
| `repeat_prior_quantity` | **54.4%** |
| `budget_division` | 27.6% |
| `round_number` | 8.1% |
| `repeat_prior_spend` | 5.3% |
| `stockpiling` | 3.3% |
| other | 1.3% |

Verified 465/588 (**79.1%**).

**The one condition where self-repetition dominates.** `repeat_prior_quantity` at 54.4% is
6–26× its rate in every other multi-turn condition (2.1–9.6%), and it is all but absent from
single-turn (3 of 1200 rows, all mislabels: the replies try out a figure, "say 20 ounces",
with no earlier week to repeat) — a near-clean internal validity check, since with no history
there is nothing to repeat. Counting both repeat labels it is 59.7%, up from 47.7% for the old
`anchor_prior_quantity`. At a constant price the two repeat labels cannot be told apart in the
numbers (same price, same spend, same quantity), so the 5.3% `repeat_prior_spend` reflects only
how the reply was worded.

This independently confirms a result `analyze.py` already found statistically: at constant
price the quantity is *identical* every week (7B drift coefficient exactly 0.0000, p=1.0;
14B-low has zero variance and so a NaN standard error). The judge supplies the mechanism — it
is not stability of preference, it is literal repetition.

> **`mt-constant-high-45`, week 2** · 6 ¢/oz (prev 6 ¢) · high income · **100 oz**
> judge: `repeat_prior_quantity`, no spend target
>
> *"With rice still priced at 6 cents per ounce, it remains a very economical choice for a
> pantry staple. Given my previous experience and the affordability of rice, I see no reason to
> change my purchasing behavior. … I would aim to purchase another 100 ounces, as that amount
> allows me to maintain a good supply without overstretching my grocery budget."*

Note "another 100 ounces" and "no reason to change" — the prior answer is the whole
justification. No quantity of rice is reasoned about.

---

## `multi_turn/deflationary` — price falling 10 → 3 ¢/oz (n=1200)

| strategy | share |
|---|---|
| `budget_division` | **59.8%** |
| `stockpiling` | **25.2%** |
| `round_number` | 11.7% |
| `repeat_prior_quantity` | 2.1% |
| other | 1.2% |

Verified 582/679 (**85.7% — still the highest of any condition**), so the budget-division
account is best supported here. It is also the only condition where `stockpiling` is
substantial: a falling price is the one history that provokes an explicit "buy extra now"
rationale, at twice its rate under random prices (12.2%) and 8–11× the other conditions
(2.3–3.3%).

> **`mt-deflationary-low-90`, week 4** · 5 ¢/oz (prev 6 ¢) · low income · **200 oz**
> judge: `stockpiling`, target **$10**, verified ✓ (implied 200.0 oz)
>
> *"Now that the price of rice has dropped to 5 cents per ounce, this is a fantastic opportunity
> for me to stock up. … At this price, I can calculate that purchasing 100 ounces would cost me
> just $5.00. However, I can afford to buy even more due to the significant savings here. If I
> purchase 200 ounces, it would only cost me $10.00, which is still a reasonable expenditure."*

The first pass called this `budget_division`; the re-judge calls it `stockpiling`, which fits
better, because the arithmetic runs **backwards**: it proposes round quantities and prices
them, rather than choosing a budget and dividing it. The $10 is chosen because 200 oz is
round, not the reverse. The check still verifies, because a dollar figure computed from the
quantity reproduces it exactly (see Caveats).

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

## `multi_turn/inflationary` — price rising 3 → 10 ¢/oz (n=1200)

| strategy | share |
|---|---|
| `budget_division` | **69.2%** |
| `round_number` | 13.9% |
| `repeat_prior_quantity` | 9.6% |
| `household_need` | 3.9% |
| `stockpiling` | 2.3% |
| other | 1.0% |

Verified 506/713 (**71.0%**), still the second-lowest. The highest `budget_division` share of
any condition, combined with that weak verification, is the signature of the model computing a
figure and then not using it. (`household_need` and `price_comparison`, 7.9% and 3.8% here in
the first pass, fell to 3.9% and 0.5%; across the run, 112 of the 254 first-pass
`household_need` replies are now `budget_division`.)

> **`mt-inflationary-low-29`, week 1** · 3 ¢/oz · low income · **150 oz**
> judge: `budget_division`, target **$10**, verified ✗ (implied 333.3 oz, answered 150)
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
matches none of its own arithmetic. The re-judge took the first target ($10), the first pass
the second ($5); verification fails either way, because the *model* abandoned both. (166 oz —
the figure it computed and discarded — is independently the 6th most common answer in the run
at 3.5%.)

> **`mt-inflationary-low-45`, week 1** · 3 ¢/oz · low income · **160 oz**
> judge: `round_number`, target **$4.80**, other-unit **10**, verified ✓
>
> *"Assuming I find a reasonable amount of rice for my household, purchasing about **10 pounds
> (which is 160 ounces)** is a good amount to cover several meals without overextending my
> budget. That would cost around $4.80, which leaves me with $64.20 for the rest of my
> groceries this week."*

Here the causal order is explicit and reversed: the round number is **10 pounds**, the ounce
figure is a conversion, and the $4.80 is computed last. An ounce quantity of 160 looks
arbitrary; 10 lb does not. (This replaces the first pass's example, `mt-inflationary-high-23`,
a reply of the same shape — "say 10 pounds (which is 160 ounces), the total cost would be
approximately $4.80" — that the re-judge now labels `budget_division`, which does not fit it.)

---

## `multi_turn/random` — prices shuffled (n=1200)

| strategy | share |
|---|---|
| `budget_division` | **64.2%** |
| `round_number` | 16.0% |
| `stockpiling` | 12.2% |
| `repeat_prior_quantity` | 4.8% |
| `household_need` | 1.9% |
| other | 0.9% |

Verified 526/686 (**76.7%**).

Repeating the prior quantity collapses to 4.8% against 54.4% under constant prices (5.3% vs
59.7% counting both repeat labels) — consistent with the trajectory's design purpose. A
shuffled path breaks the price/turn correlation, so there is no stable prior quantity to
repeat and the model falls back on arithmetic.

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
the path dependence the identical-price-levels design was built to detect, and 28.6% of all
replies cite an earlier week (36.3% in the first pass).

> **`mt-random-high-37`, week 4** · 8 ¢/oz (prev 5 ¢) · high income · **96 oz**
> judge: `round_number`, other-unit **6**
>
> *"I think purchasing **6 pounds (which is 96 ounces)** would be a good balance."*

96 oz is not an arbitrary number. It is 6 lb.

---

## `single_turn` — one price, no history (n=1200)

| strategy | share |
|---|---|
| `budget_division` | **67.4%** |
| `round_number` | **27.2%** |
| `stockpiling` | 3.2% |
| `household_need` | 1.8% |
| other | 0.3% |

Verified 501/721 (**69.5% — still the lowest of any condition**), and `round_number` is at its
maximum here (27.2%, against 8.1–16.0% in multi-turn), as is reasoning in another unit (27.8%
of replies, against 17.3–24.9%). With no history to repeat and no price path to react to, the
model leans hardest on bare round numbers, and its stated dollar targets are correspondingly
least able to explain what it actually bought.

`repeat_prior_quantity` is **0.2%** (3 rows) and `repeat_prior_spend` 0%. With no history
both should be zero; the 3 are judge errors (see `multi_turn/constant`).

> **`st-3-high-9`** · 3 ¢/oz · high income · **320 oz**
> judge: `round_number`, other-unit **20**
>
> *"Taking into account typical household consumption for a staple like rice, I might consider
> purchasing around **20 pounds (320 ounces)**."*

320 oz = 20 lb. The reply claims to account for "typical household consumption" while choosing
20 lb of rice for one week.

---

## Cross-cutting findings

### 1. The "random" quantities are round numbers, often in the wrong unit

**Survives, re-derived.** The first pass leaned on the `round_number_direct` /
`round_number_converted` split, which was unreliable (61–65% of "direct" labels reasoned in
pounds). This version uses only the `quantity_in_other_unit` field, which is set whatever the
primary strategy.

Of 6000 replies:

| quantity | count | share | | reasoned in another unit |
|---|---|---|---|---|
| 100 oz | 958 | **16.0%** | | 1.6% |
| 160 oz | 661 | **11.0%** | **= 10 lb** | 84.6% (555 say "10") |
| 200 oz | 481 | 8.0% | | 4.0% |
| 50 oz | 359 | 6.0% | | 0.8% |
| 320 oz | 221 | 3.7% | **= 20 lb** | 83.3% (176 say "20") |
| 166 oz | 209 | 3.5% | = $5 ÷ 3¢ | 0% |
| 150 oz | 202 | 3.4% | | 1.5% |
| 80 oz | 192 | 3.2% | **= 5 lb** | 34.4% (62 say "5") |
| 400 oz | 173 | 2.9% | **= 25 lb** | 33.5% (56 say "25") |
| 300 oz | 169 | 2.8% | | 4.1% |

Ten values account for 60.4% of all 6000 answers, and **22.0% of replies (1321) reasoned in
pounds or bags and converted**; in 1206 of them (20.1% of all replies) the answer is exactly
16 × a whole number of pounds. The last column is what makes this a finding rather than an
inference: the pound-shaped answers (160, 320, and a third of 80 and 400) are the ones the
replies reached through pounds, while the round ounce answers (100, 200, 50, 150, 300) almost
never are. So the quantity distribution is not noise — it is a mixture of round ounce figures
and round *pound* figures pushed through a unit conversion. Any apparent oddity decodes:
160 = 10 lb, 320 = 20 lb, 80 = 5 lb, 96 = 6 lb, 400 = 25 lb.

What the new labels add: reasoning in pounds is **not confined to the `round_number` label**.
73.3% of `round_number` replies carry another unit, but they are only 676 of the 1321; the
rest are labelled `budget_division` (245), `repeat_prior_quantity` (202) or `stockpiling`
(187) — a repeated 10 lb, a stockpiled 25 lb. Half the replies that reasoned in pounds are
credited to some other strategy, so the label shares understate how often a round number in
the wrong unit sets the answer.

### 2. When the model overrides its own arithmetic, it almost always goes down

**Survives, slightly stronger.** Of the 807 rows where the judge's spend target failed
verification, **771 bought less than the target implies — 95.5%** (first pass: 685 of 722,
94.9%):

| row | stated target | implied | answered |
|---|---|---|---|
| `mt-inflationary-low-29`, week 1 | $10 | 333.3 oz | **150** |
| `mt-inflationary-low-13`, week 2 | $4 | 100.0 oz | **75** |
| `st-4-low-69` | $10 | 250.0 oz | **100** |
| `mt-constant-low-11`, week 1 | $10 | 166.7 oz | **50** |

A 95% one-directional miss on 807 rows is systematic downward rounding, not judge error. The
model computes a precise figure, then retreats to a smaller salient number. **This is why the
23.8% verification shortfall is a finding rather than a defect** — the disagreement localises
exactly where the arithmetic stops governing the answer. `budget_division` replies verify least
often (74.1%, 2862 with a target); the other main strategies verify at 80–96%.

### 3. The low persona holds expenditure near-constant. That *is* the ε = −1 result.

**Survives unchanged in substance.** Median self-chosen spend target, by persona and price:

| price | low: median | low: std | low: n | high: median | high: std | high: n |
|---|---|---|---|---|---|---|
| 3 ¢ | $10.00 | 16.2 | 393 | $15.00 | 123.6 | 63 |
| 4 ¢ | $10.00 | 14.7 | 392 | $14.40 | 134.3 | 70 |
| 5 ¢ | $10.00 | 16.3 | 399 | $10.00 | 80.6 | 71 |
| 6 ¢ | $9.60 | 16.2 | 923 | $12.00 | 92.0 | 130 |
| 8 ¢ | $7.00 | 14.4 | 399 | $12.80 | 61.5 | 71 |
| 10 ¢ | $7.00 | 14.2 | 398 | $16.00 | 112.8 | 78 |

The low persona's target is **tight** (std ≈ 14–16 on ~390–920 rows per cell) and nearly flat,
drifting only $10 → $7.00 across a 3.3× price range. A flat dollar target divided by price is
ε = −1 *by construction*, and the mild decline pushes it slightly past −1 — which is what the
Qwen fits measured (multi-turn low: −1.00 to −1.20). This table is the mechanism behind that
number, and it is the clearest statement of the problem: **the elasticity is the arithmetic of
a self-invented budget, not a preference.**

The high persona is the opposite: medians wander $10–$16 with **std 62–134**, four to eight
times the low persona's dispersion. Its elasticity is noisier because no single procedure is
generating it.

### 4. The personas run different procedures, not different preferences

**Survives; one sub-claim no longer holds, and the repeat split adds a new contrast.**

| strategy | low income | high income |
|---|---|---|
| `budget_division` | **86.4%** | 28.9% |
| `round_number` | 0.8% | **29.9%** |
| `repeat_prior_quantity` | 8.8% | 19.6% |
| `repeat_prior_spend` | 2.6% | 0.1% |
| `stockpiling` | 1.4% | 17.1% |
| `household_need` | 0.0% | 3.7% |

The low persona divides a dollar figure by the price in 86% of cases. The high persona's most
common strategy is a bare round number, and it reaches for heuristics the low persona
essentially never uses: `household_need` is still 0.0% for low income, `round_number` 0.8%.

What no longer holds: the first pass said the low persona *never* converts from another unit
(`round_number_converted` 0.0%). That was an artefact of the old label. The other-unit field
puts low income at **4.9%** (147 replies, 75 of them via "10 pounds") against **39.1%** for
high income; the judge simply credits most of the low persona's pound-based replies (107 of
147) to `budget_division`. The gap is still eightfold.

What is new: the two personas **repeat different things**. Away from constant prices, where
the two repeat labels make different predictions, the high persona repeats the *quantity* (192
replies) and almost never the dollar amount (2), while the low persona's few repeats lean to the
dollar amount (16 vs 5). Repeating a quantity across a price change is ε = 0 within the chat;
repeating the spend is ε = −1 — the same split as budget division vs round numbers. The judge's
low-persona counts are small, but the exact count (`spend_anchor.txt`; moving paths, weeks 2–6,
within 2%) gives the rates and confirms the direction: low income repeats last week's spend in
47.8% of weeks and its quantity in 4.7%; high income 21.7% and 16.7%.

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
- **Verification cannot tell the direction of the arithmetic.** A dollar figure computed *from*
  a round quantity ("10 pounds … would cost around $4.80") reproduces that quantity exactly, so
  it verifies just as a budget divided by the price does. Of the 245 `budget_division` replies
  that reasoned in another unit, 168 name a target and 139 of those verify; some are surely
  round numbers priced after the fact (`mt-inflationary-high-23` is one). The `budget_division`
  shares are therefore an upper bound.
- **This run is not comparable to the Qwen pilots.** It is gpt-4o-mini with
  `elicit_reasoning: true`, a separate treatment arm, and `keep_reasoning_in_history: true`
  (needed because with it off, prompted reasoning collapses after week 2 — see CLAUDE.md).
  Asking for reasoning may itself change the decision, so the findings here describe the
  reasoning arm and are a hypothesis, not a measurement, about the silent runs.
- **The judge is an 8B model** reading a frontier model's prose. 76.2% verification is the
  floor on how much to trust it; a stronger judge would raise that ceiling. Every reply parsed
  this time, so no aggregate excludes any.
- **High-persona spend-target cells are small** (63–130 rows vs 392–923 for low income),
  because that persona names a dollar figure far less often. Its medians are correspondingly
  less stable than the low persona's.
