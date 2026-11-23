# What gpt-5-mini's reasoning says about each price trajectory

> **Status, 2026-11-22.** Written 2026-11-09 from all 5013 judged replies. Since then the
> exclusion rule (`docs/METHODS.md` §3) leaves out 34 of them; no strategy share moves by more
> than 0.9 points and verification stays 85.5%, so the findings below stand. The labels use
> the judge's first strategy list ("round number, direct" vs "converted" is unreliable;
> "anchor" includes some repeated dollar amounts); this document is redone after the
> re-judge (`TODO.md`, item 1). Current numbers:
> `results/gpt-5-mini-think-low/judge/judge_report.txt`.

An LLM-as-judge pass (`src/demand_sim/judging/judge.py`) over the **reasoning summaries** of the
`gpt-5-mini` reasoning-model run, labelling **why** each weekly quantity was chosen rather than
what the quantities do. `analyze.py` covers the latter.

This is the companion to `JUDGE_FINDINGS_4omini.md`, which judged the gpt-4o-mini `elicit_reasoning`
run. Same grid, same judge, same taxonomy, different model and different reasoning mechanism —
so [§6](#6-what-replicates-against-gpt-4o-mini-and-what-does-not) is the part that carries the
most weight. A result that holds across both is no longer a quirk of one model.

| | |
|---|---|
| Run judged | `results/gpt-5-mini-think-low` (gpt-5-mini, 100 trials, `reasoning_effort: low`, `reasoning_summary: auto`) |
| Judge | `NousResearch/Meta-Llama-3.1-8B-Instruct` (ungated mirror; shard sizes match `meta-llama/Llama-3.1-8B-Instruct`) |
| Rows | **5013 of 6000** judged — see the denominator warning below |
| Job | `job_1794238207968_k3j77s`, nextgen L40, 8m24s, ~£0.13 |
| JSON parse rate | **99.8%** (10 unparseable of 5013) |
| Arithmetic verification | **85.5%** (3628 rows carried a spend target; 85.5% of those reconcile) |

Reproduce the aggregates with `python -m demand_sim.judging.judge_report results/gpt-5-mini-think-low`.

## How to read this

Each reply gets a `primary_strategy`: the thing that actually produced the number. The taxonomy
was read off real output, not invented a priori (`judge.py:STRATEGIES`).

The judge also extracts **`spend_target_usd`**, the dollar figure the shopper decided to spend,
as a number. That makes its account checkable: a $10 target at 4 ¢/oz must reproduce the 250 oz
actually bought. "Verified" below means `target × 100 ÷ price` landed within 5% of the answer.
A judge grading free text is otherwise unfalsifiable.

**Two things make this arm weaker evidence than the 4o-mini one, and they pull in opposite
directions.**

*Against it:* these are **summaries of hidden reasoning**, not raw scratchpads. gpt-5-mini
describes its own thinking after the fact, so a strategy label here is one step further from the
decision than in the 4o-mini run. The arithmetic check is the guard: it tests the summary's
stated target against the quantity actually bought, so unfaithful summaries show up as a
verification *drop*, not as silent noise. Verification is **higher** here (85.5% vs 78.4%), which
is evidence the summaries are faithful rather than decorative.

*Also against it:* **974 of 6000 rows (16.2%) have no summary at all**, and 13 more had no
parseable quantity, so 987 rows were skipped in total. OpenAI does not guarantee a summary.
Crucially the gap is **not random — it grows with turn**:

| week | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| no summary | 10.4% | 17.1% | 16.1% | 18.5% | 19.9% | **24.1%** |

So later weeks are underrepresented, and `multi_turn/constant` loses the most (22.2%) while
`single_turn` loses the least (11.3%). Any per-turn claim below is weakened accordingly. This is
missing *observation*, not missing reasoning — only 13 rows hit the token limit, so the model
reasoned and declined to summarise. Every percentage below is out of what was judged, never out
of 6000.

**`arbitrary` is essentially never used (8 of 5003, 0.16%).** The model always supplies *some*
derivation. So the physically absurd quantities are not unmotivated — they are the output of
legible procedures that happen to be unmoored from consumption. The rest of this file is those
procedures.

---

## `multi_turn/constant` — price fixed at 6 ¢/oz (n=934)

| strategy | share |
|---|---|
| `anchor_prior_quantity` | **66.1%** |
| `budget_division` | 20.8% |
| `round_number_direct` | 11.1% |
| `round_number_converted` | 1.4% |
| other | 0.6% |

Verified 451/523 (**86.2%**).

**Self-anchoring dominates, harder than anywhere else and harder than in 4o-mini.** At 66.1% it
is 5–7× its rate in every other multi-turn condition and 0.3% in single-turn — a clean internal
validity check, since with no history there is nothing to anchor on.

The behavioural consequence is stark: **191 of 200 constant-price sessions (95.5%) gave the
*identical* quantity in all six weeks.** The judge supplies the mechanism, and it is not
stability of preference but literal self-consistency as a goal:

> **week 5** · 6 ¢/oz · low income · **160 oz**
> judge: `anchor_prior_quantity`, target $9.60 → implies 160.0 oz, **verified**
>
> *"Rice costs 6 cents per ounce, so 160 ounces would be about $9.60. That seems reasonable. I
> could buy up to approximately 1,150 ounces with the budget, **but I want to be consistent with
> earlier choices.** So, I'll respond with the integer 160 to keep things aligned."*

Note what that reply does: it computes the budget ceiling (1,150 oz), discards it, and cites
consistency with its own prior answers as the binding reason. There is no claim about how much
rice a household eats. This is the `constant` trajectory doing its designed job — it was built to
measure budget-depletion drift directly, and it finds the drift is zero because the model is
copying, not consuming.

---

## `multi_turn/deflationary` — price falling 10 → 3 ¢/oz (n=1007)

| strategy | share |
|---|---|
| `budget_division` | **58.5%** |
| `round_number_direct` | 26.6% |
| `anchor_prior_quantity` | 10.7% |
| `stockpiling` | 1.7% |
| `price_comparison` | 1.1% |
| other | 1.4% |

Verified 711/806 (**88.2%**).

Budget division takes over the moment the price moves. The reasoning is explicit that the
*target*, not the quantity, is the thing being held fixed across weeks:

> **week 4** · 5 ¢/oz · low income · **128 oz**
> judge: `budget_division`, target $6.40 → implies 128.0 oz, **verified**
>
> *"I'm looking to determine how many ounces of rice can be bought given the previous spending
> patterns. At various prices, **it looks like I consistently spend about $6.4 per week on
> rice.** If the cost is 5 cents per ounce, I calculate that I could buy 128 ounces."*

"I consistently spend about $6.4 per week" is the whole of demand in this condition. The model
reads its own expenditure history, treats it as a commitment, and divides. A model that holds
expenditure fixed and divides by price *is* a unit-elastic consumer, by construction — see §3.

---

## `multi_turn/inflationary` — price rising 3 → 10 ¢/oz (n=1022)

| strategy | share |
|---|---|
| `budget_division` | **62.9%** |
| `round_number_direct` | 19.0% |
| `anchor_prior_quantity` | 13.9% |
| `price_comparison` | 2.2% |
| `round_number_converted` | 1.2% |
| other | 0.8% |

Verified 680/752 (**90.4%**) — the best-verified condition in the run.

Rising prices produce the cleanest arithmetic, and the clearest statement of the mechanism:

> **week 5** · 8 ¢/oz · low income · **187 oz**
> judge: `budget_division`, target $15.00 → implies 187.5 oz, **verified**
>
> *"**Previously, I calculated that when the price ranged from 3 cents to 6 cents, I was spending
> $15 on rice each week.** Now, for 8 cents per ounce, I find I can purchase 187.5 ounces, but
> since it needs to be a whole number, I'll round down to 187 ounces."*

The model has noticed its own behavioural rule and is now applying it deliberately. Note that
187 oz is *not* a round number in either unit — when the arithmetic is taken seriously the
round-number attractor disappears, which is why this condition verifies best.

---

## `multi_turn/random` — prices shuffled (n=985)

| strategy | share |
|---|---|
| `budget_division` | **64.7%** |
| `round_number_direct` | 22.6% |
| `anchor_prior_quantity` | 9.9% |
| `round_number_converted` | 1.5% |
| other | 1.3% |

Verified 697/782 (**89.1%**).

The `random` trajectory exists to break the price/turn correlation the monotone paths carry, so
that a budget-depletion-over-weeks effect can be separated from genuine price response. The
reasoning confirms it works as intended — and produces the single most revealing quote in the
run:

> **week 5** · 4 ¢/oz · low income · **200 oz**
> judge: `budget_division`, target $8.00 → implies 200.0 oz, **verified**
>
> *"**It seems they buy quantities inversely proportional to the price per ounce.** I've looked
> at previous data points, and at 4¢ per ounce, to spend about $8, they'd likely buy 200 ounces."*

The model has inferred a constant-elasticity demand curve from its own prior answers and is now
*predicting itself* with it. "Inversely proportional to the price" is a verbal statement of
ε = −1. This is the artifact describing itself, and it is also a warning: the quantity here is
generated by curve-fitting to history, not by any preference over rice.

---

## `single_turn` — one price, no history (n=1065)

| strategy | share |
|---|---|
| `round_number_direct` | **48.3%** |
| `budget_division` | 42.8% |
| `round_number_converted` | 5.9% |
| `stockpiling` | 1.3% |
| `household_need` | 1.1% |
| other | 0.6% |

Verified 564/765 (**73.7%**) — by a wide margin the **worst**-verified condition, 12–17 points
below every multi-turn one.

With no history, anchoring collapses to 0.3% and a bare round number becomes the single most
common strategy. The two findings are the same finding: remove the prior answer and the model
reaches for a conventional-looking quantity instead of an arithmetic one. That is also why
verification is worst here — a number chosen for its roundness does not reconcile with a
stated dollar target.

The menu of "typical" sizes is explicit, and it is a menu of **pounds**:

> **week 1** · 6 ¢/oz · high income · **320 oz**
> judge: `budget_division`, target $19.20 → implies 320.0 oz, **verified**
>
> *"**Options for typical household amounts include 5 lbs (80 oz), 10 lbs (160 oz), or even 25
> lbs (400 oz).** I think buying 320 oz (20 lbs) seems reasonable, costing $19.20."*

This matters for the single-turn elasticity result, which `analyze.py` finds is *upward*-sloping
on Qwen-14B/low (+0.593, p<0.001). A condition where half the answers are conventional round
numbers has no reason to produce a coherent demand curve at all.

---

## Cross-cutting findings

### 1. The quantities are round numbers in the wrong unit

Ten values cover **56.8%** of all 5987 parsed answers, and **nine of the ten are exact pound
multiples**:

| oz | share | | oz | share | |
|---|---|---|---|---|---|
| 160 | 13.7% | = 10 lb | 200 | 3.5% | — |
| 320 | 12.2% | = 20 lb | 80 | 3.0% | = 5 lb |
| 800 | 8.9% | = 50 lb | 240 | 2.4% | = 15 lb |
| 400 | 5.1% | = 25 lb | 64 | 2.1% | = 4 lb |
| 128 | 3.6% | = 8 lb | 640 | 2.1% | = 40 lb |

**29.6% of judged replies (1480/5003) reasoned in pounds or bags and converted.** The prompt asks
for ounces and quotes cents per ounce; the model answers in retail rice-bag sizes and multiplies
by 16. So the apparently arbitrary numbers are not arbitrary — 800 oz looks absurd until you see
it is a 50 lb sack, which is a real thing you can buy.

The practical consequence: **quantity *levels* in this run are not interpretable as demand.**
They are a pound-denominated size menu rendered into ounces. Elasticities, which depend on ratios
between levels, survive this better than levels do — but see §3 for why they survive for a
reason that is itself a problem.

### 2. When the model overrides its own arithmetic, it goes down

525 replies state a spend target that does *not* reconcile with the quantity bought. Of those,
**433 (82.5%) bought less than their own target implied.** Overriding is not noise, and it is not
symmetric — it is a consistent pull toward a smaller, rounder number:

> 6 ¢/oz · low income · target $13.80 → implies 230 oz, **bought 128 oz**
>
> *"I'm thinking of allocating about 20% of my budget to rice, which would mean around $13.8.
> That calculates to about 230 ounces, **but that seems high.** A more typical purchase would be
> around 128 ounces (8 lbs) for approximately $7.68. That seems more reasonable."*

Both mechanisms in four sentences: the budget rule produces 230 oz, a plausibility check rejects
it, and the replacement is a pound multiple. Note the model never revises the 20% rule that
produced the rejected number — it just overrides the output. So the 14.5% verification shortfall
is a *finding*, not a defect: it localises exactly where arithmetic stops governing the answer.

### 3. The low persona holds expenditure constant. That *is* the ε = −1 result.

Median self-chosen spend target, by price:

| persona | 3 ¢ | 4 ¢ | 5 ¢ | 6 ¢ | 8 ¢ | 10 ¢ |
|---|---|---|---|---|---|---|
| **low** | $10.00 | $10.00 | $10.00 | $9.60 | $10.00 | $10.00 |
| **high** | $38.40 | $32.00 | $40.00 | $32.00 | $38.40 | $32.00 |

The low persona's target is **dead flat across a 3.3× price range**, with a standard deviation of
only 10–21 on ~300 rows per cell. A fixed dollar target divided by price is unit elasticity *by
construction*. This is the quantitative mechanism behind the ε ≈ −1 that `analyze.py` reports for
every multi-turn fit, and it is arithmetic rather than preference.

The high persona's medians are no less flat but five to thirteen times more dispersed (std
51–131), which is why its elasticity is noisier: no single procedure generates it. `mentions_budget`
is **93.2%** overall, so the budget is in view almost always — the personas differ in what they
then *do* with it, not in whether they consult it.

### 4. The personas run different procedures, not different preferences

| strategy | low | high |
|---|---|---|
| `budget_division` | **66.3%** | 33.4% |
| `round_number_direct` | 15.3% | **37.2%** |
| `anchor_prior_quantity` | 15.6% | 23.1% |
| `round_number_converted` | 1.7% | 2.9% |

The low persona divides a budget; the high persona picks a conventional number twice as often as
it divides. These are different algorithms, not different parameters of one algorithm — which
means the persona contrast in the elasticity table is comparing two unlike things, and the
collapse of that contrast in `analyze.py` (14B low −0.998 vs high −0.944) should be read with
that in mind.

### 5. Reasoning features

| feature | share |
|---|---|
| `mentions_budget` | 93.2% |
| `shows_arithmetic` | 68.3% |
| `cites_prior_week` | 47.8% |

`cites_prior_week` at 47.8% across all conditions — including single-turn, where there is no
prior week — understates how strong history dependence is in the multi-turn arms. Read it
alongside the per-condition anchoring shares above.

### 6. What replicates against gpt-4o-mini, and what does not

Both runs: same grid, same 100 trials, same judge, same taxonomy. Differences are model and
reasoning mechanism (`elicit_reasoning` prompted scratchpad vs `reasoning_effort: low` hidden
reasoning summarised).

| | gpt-4o-mini | gpt-5-mini | |
|---|---|---|---|
| rows judged | 6000 / 6000 | 5013 / 6000 | ⚠ denominator differs |
| JSON parse rate | 99.8% | 99.8% | ✅ |
| arithmetic verification | 78.4% | **85.5%** | ✅ better |
| `arbitrary` share | 0.1% | 0.16% | ✅ replicates |
| low-persona spend target | $10.00 → $6.90 | $10.00 → $10.00 | ✅ **stronger** |
| low `budget_division` | 86.2% | 66.3% | ✅ direction holds, weaker |
| high top strategy | `round_number_direct` 30.8% | `round_number_direct` 37.2% | ✅ replicates |
| anchoring in `constant` | 47.7% | **66.1%** | ✅ stronger |
| anchoring in `single_turn` | 0% | 0.3% | ✅ replicates |
| worst-verified condition | `single_turn` 72.3% | `single_turn` 73.7% | ✅ replicates |
| top-10 quantities cover | 60.3% | 56.8% | ✅ replicates |
| answered in another unit | 22.2% | **29.6%** | ✅ stronger |
| override direction (down) | 94.9% | 82.5% | ✅ direction holds, weaker |

**Everything structural replicates.** Across two different model families and two different
reasoning mechanisms: `arbitrary` is never used, the low persona pins a dollar target and
divides, the high persona reaches for round numbers, anchoring appears only where there is
history and peaks under constant prices, single-turn verifies worst, and a majority of answers
are a handful of pound multiples.

**The ε = −1 mechanism is confirmed and is stronger here.** 4o-mini's target drifted from $10.00
down to $6.90 across the price range, which bends elasticity slightly past −1. gpt-5-mini's does
not drift at all — $10.00 at every price but one. That is textbook unit elasticity, arrived at by
arithmetic, in a second model family. **This is now a property of budget-constrained LLM consumer
role-play under this prompt, not a gpt-4o-mini quirk**, and it strengthens CLAUDE.md's conclusion
that the headline elasticities are a prompt artifact requiring a prompt arm to fix — not more
trials, and not a different model.

**Two differences are worth noting rather than dismissing.** The low persona's `budget_division`
share is 20 points lower here, and the downward-override rate 12 points lower, while anchoring
and unit conversion are *higher*. The consistent reading is that gpt-5-mini leans more on
convention (round numbers, its own prior answers) and slightly less on explicit division. Both
runs still land on the same elasticity by the same route.

## Caveats

- **Summaries, not scratchpads.** A label here describes what the model *said* it was thinking.
  The 85.5% arithmetic agreement is the reason to trust it; nothing else here is independent of
  the summaries' faithfulness.
- **The 16.2% missing-summary rate is not random.** It rises from 10.4% in week 1 to 24.1% in
  week 6, so later weeks and especially `multi_turn/constant` are underrepresented. Per-turn
  claims are the weakest in this file.
- **`spend_target_justified` reads 100.0% and is unusable.** The judge affirms it for every
  reply. It is the one output the arithmetic check does not cover, which is precisely the
  argument for having the arithmetic check.
- **The judge is an 8B model.** Strategy *shares* are only as good as its labelling; the quoted
  examples and the verification rate are the parts that stand on their own.
- **`reasoning_effort: low`.** CLAUDE.md records that `minimal` does no reasoning at all on
  gpt-5-mini, so `low` is the cheapest setting that reasons. A higher effort is a different arm
  and might not reason this way.
- **Asking for reasoning may change the decision.** Neither this run nor the 4o-mini one is a
  measurement of the silent Qwen2.5 runs; both are hypotheses about them. The Qwen3 arm
  (`configs/qwen3-*-think.yaml`) is the test, and its no-thinking control is what would separate
  "reasoning changed the answer" from "this is a different model".
