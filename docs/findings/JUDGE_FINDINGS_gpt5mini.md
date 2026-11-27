# What gpt-5-mini's reasoning says about each price trajectory

> **Status, 2026-11-24.** Redone from the re-judge (`TODO.md`, item 1): same 5013 replies, the
> judge's revised strategy list (commit `e389e77`), and the exclusion rule
> (`docs/METHODS.md` §3), which leaves out 34 of them. Every share is now out of the 4976
> parsed judgements that remain. Where a finding changed under the new labels, the text says
> so. Current numbers: `results/gpt-5-mini-think-low/judge/judge_report.txt`; panel (a) of
> `results/figures/mechanism.png` plots the per-condition shares.
>
> **2026-11-27: don't cite the `repeat_prior_spend` share.** The judge files most held spends
> under `budget_division` (§3), so the two are reported as one family, "divide a dollar amount
> by the price", and `mechanism.png` panel (a) now merges them. For how often the amount is
> last week's, use the exact, judge-free count from `analyze.spend_anchor`
> (`results/gpt-5-mini-think-low/elasticity/spend_anchor.txt`): on the moving paths, weeks
> 2–6, the spend is within 2% of last week's in **84.9%** of weeks (low income) and **50.8%**
> (high), against 5–11% for the judge's label.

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
| Rows | **5013 of 6000** judged, 34 of those excluded by `analyze.drop_unstated` — see the denominator warning below |
| Job | `job_1795560377378_cyfje7`, nextgen L40, one job judging five runs, ~1h38m, ~£1.55 in total |
| JSON parse rate | **99.9%** (3 unparseable of 4979) |
| Arithmetic verification | **83.9%** (3672 rows carried a spend target; 83.9% of those reconcile) |

Reproduce the aggregates with `python -m demand_sim.judging.judge_report results/gpt-5-mini-think-low`.

## How to read this

Each reply gets a `primary_strategy`: the thing that actually produced the number. The taxonomy
was read off real output, not invented a priori (`judge.py:STRATEGIES`). The re-judge revised it
in two places: round numbers are one label, `round_number`, whatever unit they were picked in
(the judge could not tell ounces from pounds reliably; a separate per-row field,
`quantity_in_other_unit`, records answers reached through pounds or bags), and the old "anchor"
label is split into `repeat_prior_quantity` (same ounces as an earlier week) and
`repeat_prior_spend` (same dollars, recomputed at this week's price). `budget_division` now means
choosing a **new** dollar amount and dividing it by the price.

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
verification *drop*, not as silent noise. Verification is **higher** here (83.9% vs 76.2%), which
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
reasoned and declined to summarise. Every percentage below is out of what was judged and kept,
never out of 6000.

**`arbitrary` is essentially never used (20 of 4976, 0.4%).** The model always supplies *some*
derivation. So the physically absurd quantities are not unmotivated — they are the output of
legible procedures that happen to be unmoored from consumption. The rest of this file is those
procedures.

---

## `multi_turn/constant` — price fixed at 6 ¢/oz (n=934)

| strategy | share |
|---|---|
| `repeat_prior_quantity` | **71.7%** |
| `budget_division` | 17.1% |
| `round_number` | 9.6% |
| `repeat_prior_spend` | 1.2% |
| other | 0.4% |

Verified 446/525 (**85.0%**).

**Repeating the last quantity dominates, harder than anywhere else and harder than in 4o-mini.**
At 71.7% (89.6% of weeks 2–6) it is 6–12× its rate in every other multi-turn condition and 0.1%
in single-turn — a clean internal validity check, since with no history there is nothing to
repeat. This finding survives the re-judge and is stronger than before (old `anchor` label:
66.1%). At a fixed price, repeating the quantity and repeating the spend are the same act, so
the split between the two new labels means little in this condition.

The behavioural consequence is stark: **191 of 200 constant-price sessions (95.5%) gave the
*identical* quantity in all six weeks.** The judge supplies the mechanism, and it is not
stability of preference but literal self-consistency as a goal:

> **week 5** · 6 ¢/oz · low income · **160 oz**
> judge: `repeat_prior_quantity`, target $9.60 → implies 160.0 oz, **verified**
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

## `multi_turn/deflationary` — price falling 10 → 3 ¢/oz (n=1000)

| strategy | share |
|---|---|
| `budget_division` | **65.5%** |
| `round_number` | 18.7% |
| `repeat_prior_quantity` | 7.4% |
| `repeat_prior_spend` | 5.4% |
| `stockpiling` | 2.3% |
| other | 0.7% |

Verified 718/819 (**87.7%**).

Budget division takes over the moment the price moves. The reasoning is explicit that the
*target*, not the quantity, is the thing being held fixed across weeks:

> **week 5** · 4 ¢/oz · low income · **250 oz**
> judge: `repeat_prior_spend`, target $10.00 → implies 250.0 oz, **verified**
>
> *"Previously, when the price was higher, **they bought different amounts of rice for around
> $10.** Now, at the current price, it seems they could buy 250 ounces for that $10."*

That session spent $10.00 in every week (100, 125, 167, 200, 250 oz at 10, 8, 6, 5, 4 ¢). The
model reads its own expenditure history, treats it as a commitment, and divides. A model that
holds expenditure fixed and divides by price *is* a unit-elastic consumer, by construction — see
§3.

**The judge labels this behaviour `repeat_prior_spend` far less often than it occurs.** Only
5.4% of this condition gets that label, yet in weeks 2–6 the quantity bought costs within 5% of
the previous week's spend in 58.3% of replies — a check on the replies themselves, not on the
judge. The reply quoted here in the previous version of this file (week 4, 5 ¢, 128 oz: "it
looks like I consistently spend about $6.4 per week on rice", `mt-deflationary-low-70`) is a
textbook repeated spend, and the new judge still calls it `budget_division`. Read the
`budget_division` share in every multi-turn condition as "divided a dollar amount", most of the
time last week's amount; §3 has the numbers.

---

## `multi_turn/inflationary` — price rising 3 → 10 ¢/oz (n=1021)

| strategy | share |
|---|---|
| `budget_division` | **58.5%** |
| `round_number` | 15.9% |
| `repeat_prior_quantity` | 11.7% |
| `repeat_prior_spend` | 11.1% |
| `arbitrary` | 1.3% |
| `price_comparison` | 1.1% |
| other | 0.6% |

Verified 680/764 (**89.0%**) — still the best-verified condition in the run.

Rising prices produce the cleanest arithmetic, and the clearest statement of the mechanism:

> **week 4** · 6 ¢/oz · low income · **160 oz**
> judge: `repeat_prior_spend`, target $9.60 → implies 160.0 oz, **verified**
>
> *"**I've noticed that $9.60 is consistently spent on rice, regardless of the price
> fluctuations.** In fact, at the current price of 6 cents per ounce, I calculate that the user
> can buy 160 ounces."*

The model has noticed its own behavioural rule and is now applying it deliberately. This is the
condition where the judge uses `repeat_prior_spend` most (11.1%), and where spend is held from
one week to the next most often (76.7% of weeks 2–6 within 5% of the week before). The earlier
quote here (week 5, 8 ¢, 187 oz, "I was spending $15 on rice each week",
`mt-inflationary-low-26`) is the same behaviour but is labelled `budget_division` by the new
judge, so it was replaced.

---

## `multi_turn/random` — prices shuffled (n=956)

| strategy | share |
|---|---|
| `budget_division` | **65.9%** |
| `round_number` | 18.1% |
| `repeat_prior_spend` | 9.1% |
| `repeat_prior_quantity` | 5.9% |
| other | 1.0% |

Verified 684/783 (**87.4%**).

The `random` trajectory exists to break the price/turn correlation the monotone paths carry, so
that a budget-depletion-over-weeks effect can be separated from genuine price response. The
reasoning confirms it works as intended — and produces the single most revealing quote in the
run:

> **week 3** · 3 ¢/oz · high income · **1067 oz**
> judge: `repeat_prior_spend`, target $32.00 → implies 1066.7 oz, **verified**
>
> *"I noticed that the previous quantities purchased were multiples, like 320 and 640 ounces,
> which doubled as the price halved. **This suggests a constant expenditure, meaning the quantity
> is inversely proportional to the price.**"*

The model has inferred a constant-elasticity demand curve from its own prior answers and is now
*predicting itself* with it. "Inversely proportional to the price" is a verbal statement of
ε = −1. This is the artifact describing itself, and it is also a warning: the quantity here is
generated by curve-fitting to history, not by any preference over rice. Note too that 1067 oz is
*not* a round number in either unit: when the arithmetic is taken seriously the round-number
attractor disappears.

The quote used here before (week 5, 4 ¢, low income, 200 oz, "they buy quantities inversely
proportional to the price per ounce", `mt-random-low-22`) was relabelled `repeat_prior_quantity`
by the new judge, which does not fit: that session bought 160 oz the week before and held its
spend at $8.00. It was replaced with a reply from another session that says the same thing and
whose label fits.

---

## `single_turn` — one price, no history (n=1065)

| strategy | share |
|---|---|
| `budget_division` | **55.2%** |
| `round_number` | 42.3% |
| `stockpiling` | 1.5% |
| `household_need` | 0.8% |
| other | 0.2% |

Verified 553/781 (**70.8%**) — by a wide margin the **worst**-verified condition, 14–18 points
below every multi-turn one.

With no history, repeating collapses to 0.1% and round numbers rise to 42.3%. **This finding
changed under the re-judge:** the old labels made a round number the single most common strategy
here (48.3% "direct" plus 5.9% "converted"); the new judge gives the plurality to
`budget_division`. But the per-row unit field says round numbers still drive most single-turn
answers: **71.1% of single-turn replies reached their quantity through a round number in pounds
or bags**, including 63.3% of those labelled `budget_division`. Those replies pick a bag size and
then check what it costs, so the dollar amount follows from the quantity rather than the other
way round. Within single-turn, `budget_division` verifies at 65.8% and `round_number` at 83.8%:
a target computed from a round quantity reconciles with it by construction.

The menu of "typical" sizes is explicit, and it is a menu of **pounds**:

> **week 1** · 3 ¢/oz · high income · **320 oz**
> judge: `round_number`, no target, other unit 20 (lb)
>
> *"**For instance, a 10 lb bag equals 160 oz, while a 20 lb bag equals 320 oz.** Both seem
> reasonable, and even a 50 lb bag (800 oz) fits the budget at just $24. It seems buying around
> 320 oz (20 lb) would be sensible for stocking the pantry."*

The 320 oz quote used here before (6 ¢, "options for typical household amounts include 5 lbs …
10 lbs … 25 lbs") is still labelled `budget_division`, because the model priced its chosen bag
at $19.20; it shows the circular case above, so it was replaced.

This matters for the single-turn elasticity result, which `analyze.py` finds is *upward*-sloping
on Qwen-14B/low (+0.593, p<0.001). A condition where most answers are conventional bag sizes has
no reason to produce a coherent demand curve at all.

---

## Cross-cutting findings

### 1. The quantities are round numbers in the wrong unit — survives

Ten values cover **56.8%** of all 5987 parsed answers, and **nine of the ten are exact pound
multiples**:

| oz | share | | oz | share | |
|---|---|---|---|---|---|
| 160 | 13.7% | = 10 lb | 200 | 3.5% | — |
| 320 | 12.3% | = 20 lb | 80 | 3.0% | = 5 lb |
| 800 | 9.0% | = 50 lb | 240 | 2.4% | = 15 lb |
| 400 | 5.1% | = 25 lb | 64 | 2.2% | = 4 lb |
| 128 | 3.7% | = 8 lb | 640 | 2.1% | = 40 lb |

**30.2% of judged replies (1505/4976) reasoned in pounds or bags and converted** (29.6% under
the old judge), and 71.1% in single-turn. The prompt asks for ounces and quotes cents per ounce;
the model answers in retail rice-bag sizes and multiplies by 16. So the apparently arbitrary
numbers are not arbitrary — 800 oz looks absurd until you see it is a 50 lb sack, which is a real
thing you can buy.

The practical consequence: **quantity *levels* in this run are not interpretable as demand.**
They are a pound-denominated size menu rendered into ounces. Elasticities, which depend on ratios
between levels, survive this better than levels do — but see §3 for why they survive for a
reason that is itself a problem.

### 2. When the model overrides its own arithmetic, it goes down — survives

591 replies state a spend target that does *not* reconcile with the quantity bought. Of those,
**492 (83.2%) bought less than their own target implied** (82.5% under the old judge).
Overriding is not noise, and it is not symmetric — it is a consistent pull toward a smaller,
rounder number:

> week 1 · 6 ¢/oz · low income · target $13.80 → implies 230 oz, **bought 128 oz**
> judge: `budget_division`, other unit 8 (lb), **not verified**
>
> *"I'm thinking of allocating about 20% of my budget to rice, which would mean around $13.8.
> That calculates to about 230 ounces, **but that seems high.** A more typical purchase would be
> around 128 ounces (8 lbs) for approximately $7.68. That seems more reasonable."*

Both mechanisms in four sentences: the budget rule produces 230 oz, a plausibility check rejects
it, and the replacement is a pound multiple. Note the model never revises the 20% rule that
produced the rejected number — it just overrides the output. So the 16.1% verification shortfall
is a *finding*, not a defect: it localises exactly where arithmetic stops governing the answer.

### 3. The low persona holds expenditure constant. That *is* the ε = −1 result — survives, and the re-judge sharpens it

Median self-chosen spend target, by price:

| persona | 3 ¢ | 4 ¢ | 5 ¢ | 6 ¢ | 8 ¢ | 10 ¢ |
|---|---|---|---|---|---|---|
| **low** | $10.35 | $10.00 | $10.00 | $9.60 | $10.00 | $10.00 |
| **high** | $40.00 | $32.00 | $40.00 | $32.00 | $38.40 | $32.00 |

The low persona's target is **flat across a 3.3× price range** — $10.00 at four of six prices,
within 4% at the other two — with a standard deviation of only 12–16 on 312–325 rows per cell
(701 at 6 ¢). A fixed dollar target divided by price is unit elasticity *by construction*. This
is the quantitative mechanism behind the ε ≈ −1 that `analyze.py` reports for every multi-turn
fit, and it is arithmetic rather than preference.

The replies show the same thing without the judge. In the three moving-price multi-turn
conditions, weeks 2–6, **69.8% of replies spend within 5% of what they spent the week before**
(low 85.3%, high 53.8%; deflationary 58.3%, inflationary 76.7%, random 74.7%), while only a
handful repeat the quantity. That is held expenditure measured directly.

The re-judge was meant to separate holding the dollar amount (`repeat_prior_spend`) from choosing
a new one (`budget_division`). On this run **the judge does not draw that line.** Among
moving-price, weeks 2–6 replies:

| label | n | spend within 5% of last week | quantity within 5% of last week |
|---|---|---|---|
| `budget_division` | 1578 | **78.6%** | 0.5% |
| `repeat_prior_spend` | 253 | 93.7% | 0.0% |
| `round_number` | 306 | 41.2% | 0.7% |
| `repeat_prior_quantity` | 246 | 29.7% | 35.8% |

72.8% of the replies that held their spend are labelled `budget_division`, and only 13.9%
`repeat_prior_spend`. Some of those may recompute the same rule each week ("20% of my budget")
rather than copy a number, and the two are indistinguishable in the spend itself; but both
quotes this file used to illustrate budget division ($6.40 and $15 a week, now still labelled
`budget_division`) say outright that they kept the earlier amount.
So the `repeat_prior_spend` shares above (1.2–11.1%) are a floor, and the `budget_division`
shares mostly measure the same held-dollar rule. The conclusion of this section does not depend
on the label: the arithmetic shows the spend is held.

The high persona's medians are no less flat but four to twelve times more dispersed (std
61–143), which is why its elasticity is noisier: no single procedure generates it, and it holds
its spend week to week far less often (53.8% vs 85.3%). `mentions_budget` is **93.3%** overall,
so the budget is in view almost always — the personas differ in what they then *do* with it,
not in whether they consult it.

### 4. The personas run different procedures, not different preferences — survives in a weaker form

| strategy | low | high |
|---|---|---|
| `budget_division` | **64.9%** | **40.0%** |
| `round_number` | 11.9% | 31.4% |
| `repeat_prior_quantity` | 15.6% | 21.5% |
| `repeat_prior_spend` | 6.6% | 4.0% |
| `stockpiling` | 0.4% | 1.7% |

The low persona divides a budget; the high persona uses round numbers 2.6× as often (31.4% vs
11.9%; 62.1% vs 23.9% in single-turn). **The old wording no longer holds:** under the old labels
the high persona picked a conventional number more often than it divided (round numbers 40.2%
vs `budget_division` 33.4%); under the new ones division is its most common procedure (40.0% vs
31.4%). What survives is that the two personas mix procedures in very different proportions,
and the judge-free measure in §3 agrees (spend held week to week: low 85.3%, high 53.8%). The
persona contrast in the elasticity table still compares two mixtures rather than two parameters
of one algorithm, and the collapse of that contrast in `analyze.py` (14B low −0.998 vs high
−0.944) should be read with that in mind.

### 5. Reasoning features

| feature | share |
|---|---|
| `mentions_budget` | 93.3% |
| `shows_arithmetic` | 74.4% |
| `cites_prior_week` | 44.3% |

`cites_prior_week` at 44.3% is diluted by single-turn, where there is no prior week and the
judge now (correctly) almost never sets it (0.2%). In the multi-turn arms it is 56.3%, and 62.8%
under constant prices. Read it alongside the per-condition repeat shares above.

### 6. What replicates against gpt-4o-mini, and what does not

Both runs: same grid, same 100 trials, same judge, same taxonomy, both re-judged on 2026-11-24.
Differences are model and reasoning mechanism (`elicit_reasoning` prompted scratchpad vs
`reasoning_effort: low` hidden reasoning summarised). The 4o-mini numbers below come from
`results/gpt-4o-mini-cot/judge/judge_report.txt` and `judgements.csv`.

| | gpt-4o-mini | gpt-5-mini | |
|---|---|---|---|
| rows judged | 6000 / 6000 | 4976 / 6000 | ⚠ denominator differs |
| JSON parse rate | 100.0% | 99.9% | ✅ |
| arithmetic verification | 76.2% | **83.9%** | ✅ better |
| `arbitrary` share | 0.05% | 0.4% | ✅ replicates |
| low-persona spend target (3 ¢ → 10 ¢) | $10.00 → $7.00 | $10.35 → $10.00 | ✅ **stronger** |
| spend held week to week (moving prices, wk 2–6) | 41.0% | **69.8%** | ✅ **stronger** |
| low `budget_division` | 86.4% | 64.9% | ✅ direction holds, weaker |
| high top strategy | `round_number` 29.9% (`budget_division` 28.9%) | `budget_division` 40.0% (`round_number` 31.4%) | ❌ no longer replicates |
| high vs low `round_number` | 29.9% vs 0.8% | 31.4% vs 11.9% | ✅ direction holds |
| `repeat_prior_quantity` in `constant` | 54.4% | **71.7%** | ✅ stronger |
| `repeat_prior_quantity` in `single_turn` | 0.2% | 0.1% | ✅ replicates |
| `repeat_prior_spend`, moving prices | 0.5% | 8.5% | ⚠ differs |
| `stockpiling` in `deflationary` | 25.2% | 2.3% | ⚠ differs |
| worst-verified condition | `single_turn` 69.5% | `single_turn` 70.8% | ✅ replicates |
| top-10 quantities cover | 60.4% | 56.8% | ✅ replicates |
| answered in another unit | 22.0% | **30.2%** | ✅ stronger |
| override direction (down) | 95.5% | 83.2% | ✅ direction holds, weaker |

**Most of the structure replicates.** Across two model families and two reasoning mechanisms:
`arbitrary` is almost never used, the low persona pins a dollar target and divides, the high
persona uses round numbers far more than the low one, repeating a quantity appears only where
there is history and peaks under constant prices, single-turn verifies worst (narrowly in 4o-mini,
1.5 points below inflationary at 71.0%), and ten values cover most answers. Two old claims are
withdrawn: the high persona's *top* strategy is no longer the same in both runs, and "a majority
of answers are pound multiples" is true of gpt-5-mini only — 4o-mini's most common answers are
mostly round ounce counts (100, 200, 50, 150, 300), with pound multiples making up about a third
of its top-ten share.

**The ε = −1 mechanism is confirmed and is stronger here.** 4o-mini's low-persona target drifted
from $10.00 down to $7.00 across the price range, which bends elasticity slightly past −1.
gpt-5-mini's does not drift: $10.00 at four of six prices and within 4% at the other two, and
70% of its moving-price replies spend what they spent the week before (41% for 4o-mini). That is
textbook unit elasticity, arrived at by arithmetic, in a second model family. **This is a
property of budget-constrained LLM consumer role-play under this prompt, not a gpt-4o-mini
quirk**, and it strengthens CLAUDE.md's conclusion that the headline elasticities are a prompt
artifact requiring a prompt arm to fix — not more trials, and not a different model.

**The differences need a revised reading.** The low persona's `budget_division` share is 21.5
points lower here and the downward-override rate 12.3 points lower, while repeating and unit
conversion are higher. The old reading was that gpt-5-mini leans more on convention and less on
explicit division. The new labels and the spend check change that: gpt-5-mini carries the *same*
dollar amount forward far more often (69.8% vs 41.0%; `repeat_prior_spend` 8.5% vs 0.5%), so it
divides at least as consistently as 4o-mini but by a fixed number, where 4o-mini picks a fresh,
slowly falling amount each week. 4o-mini also stockpiles when prices fall (25.2% of
deflationary replies, 17.1% of all high-persona ones) and gpt-5-mini almost never does (2.3%,
1.7%). The part of the old reading that survives is the convention side: gpt-5-mini answers in
pound sizes more often (30.2% vs 22.0%) and repeats a fixed quantity more under constant prices.
Both runs still land on the same elasticity by the same route.

## Caveats

- **Summaries, not scratchpads.** A label here describes what the model *said* it was thinking.
  The 83.9% arithmetic agreement is the reason to trust it; nothing else here is independent of
  the summaries' faithfulness.
- **The judge does not separate `budget_division` from `repeat_prior_spend`.** 78.6% of
  multi-turn `budget_division` replies at moving prices spent what they spent the week before
  (§3). Treat the two as one "divide a dollar amount" family; the spend check, not the label,
  says how often the amount was carried over.
- **Single-turn `budget_division` is partly circular.** 63.3% of those replies picked a bag size
  in pounds and then priced it, so their target reconciles with the quantity without having
  produced it.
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
