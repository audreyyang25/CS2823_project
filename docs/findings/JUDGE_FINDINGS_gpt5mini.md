# Judge findings: gpt-5-mini (reasoning summaries)

An LLM judge labels why each weekly quantity was chosen, reading the reasoning summaries of
`results/gpt-5-mini-think-low` (gpt-5-mini, 100 trials, `reasoning_effort: low`,
`reasoning_summary: auto`). It is the companion to `JUDGE_FINDINGS_4omini.md`: same grid,
judge and taxonomy, different model and reasoning mechanism, so §6 carries the most weight.
Strategy labels are defined in `src/demand_sim/judging/judge.py`: `round_number` covers round
numbers in any unit (`quantity_in_other_unit` records answers reached through pounds or bags),
`repeat_prior_quantity` repeats an earlier week's ounces, `repeat_prior_spend` an earlier
week's dollars at this week's price, and `budget_division` chooses a new dollar amount and
divides it by the price. Numbers are in `results/gpt-5-mini-think-low/judge/judge_report.txt`
(`python -m demand_sim.judging.judge_report results/gpt-5-mini-think-low`); panel (a) of
`results/figures/mechanism.png` plots the per-condition shares.

| | |
|---|---|
| judge | `NousResearch/Meta-Llama-3.1-8B-Instruct` (ungated mirror of `meta-llama/Llama-3.1-8B-Instruct`) |
| rows | 5013 of 6000 have a summary and were judged; 34 excluded by `analyze.drop_unstated` (`docs/METHODS.md` §3); shares are out of the 4976 remaining |
| JSON parse rate | **99.9%** (3 unparseable of 4979) |
| arithmetic verification | **83.9%** of the 3672 rows that carry a spend target |

**`repeat_prior_spend` is undercounted.** The judge files most held spends under
`budget_division` (§3), so the two are reported as one family, "divide a dollar amount by the
price", and `mechanism.png` panel (a) merges them. The exact count
(`results/gpt-5-mini-think-low/elasticity/spend_anchor.txt`; moving paths, weeks 2–6, within
2%) has the spend equal to last week's in **84.9%** of weeks (low income) and **50.8%** (high),
against 5–11% for the judge's label.

**Summaries, and missing ones.** These are summaries of hidden reasoning, one step further from
the decision than a scratchpad. The arithmetic check guards against unfaithful summaries, and
verification is higher here than for gpt-4o-mini's prompted scratchpads (83.9% vs 76.2%). But
974 of 6000 rows (16.2%) have no summary (13 more had no parseable quantity), and the gap grows
with turn, so later weeks and `multi_turn/constant` (22.2% missing; single-turn 11.3%) are
underrepresented. Only 13 rows hit the token limit: the model reasoned and did not summarise.

| week | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| no summary | 10.4% | 17.1% | 16.1% | 18.5% | 19.9% | **24.1%** |

`arbitrary` is used on 20 of 4976 replies (0.4%): implausible quantities come from legible
procedures unmoored from consumption.

## Strategy shares by condition

| strategy | constant (6¢), n=934 | deflationary, n=1000 | inflationary, n=1021 | random, n=956 | single-turn, n=1065 |
|---|---|---|---|---|---|
| `budget_division` | 17.1% | **65.5%** | **58.5%** | **65.9%** | **55.2%** |
| `repeat_prior_quantity` | **71.7%** | 7.4% | 11.7% | 5.9% | 0.1% |
| `repeat_prior_spend` | 1.2% | 5.4% | 11.1% | 9.1% | — |
| `round_number` | 9.6% | 18.7% | 15.9% | 18.1% | 42.3% |
| `stockpiling` | — | 2.3% | — | — | 1.5% |
| `arbitrary` | — | — | 1.3% | — | — |
| `price_comparison` | — | — | 1.1% | — | — |
| `household_need` | — | — | — | — | 0.8% |
| other | 0.4% | 0.7% | 0.6% | 1.0% | 0.2% |
| verified | 446/525 (85.0%) | 718/819 (87.7%) | 680/764 (89.0%) | 684/783 (87.4%) | 553/781 (70.8%) |

("—": not reported separately for that condition; included in "other".)

- **Constant price: self-consistency.** `repeat_prior_quantity` is 71.7% (89.6% of weeks 2–6),
  6–12× its rate in other multi-turn conditions and 0.1% in single-turn. 191 of 200
  constant-price sessions (95.5%) gave the identical quantity in all six weeks.

  > Week 5, 6¢, low income, 160 oz (`repeat_prior_quantity`, $9.60, verified): *"I could buy up
  > to approximately 1,150 ounces with the budget, **but I want to be consistent with earlier
  > choices.** So, I'll respond with the integer 160 to keep things aligned."*

- **Moving prices: a held dollar amount.** Division takes over once the price moves, and the
  reasoning holds the target, not the quantity, fixed.

  > Deflationary, week 5, 4¢, low income, 250 oz (`repeat_prior_spend`, $10.00, verified):
  > *"Previously, when the price was higher, **they bought different amounts of rice for around
  > $10.** Now, at the current price, it seems they could buy 250 ounces for that $10."*
  > (That session spent $10.00 in every week: 100, 125, 167, 200, 250 oz at 10, 8, 6, 5, 4¢.)

  > Inflationary, week 4, 6¢, low income, 160 oz (`repeat_prior_spend`, verified): *"**I've
  > noticed that $9.60 is consistently spent on rice, regardless of the price fluctuations.**"*

  > Random, week 3, 3¢, high income, 1067 oz (`repeat_prior_spend`, $32.00, verified): *"I
  > noticed that the previous quantities purchased were multiples, like 320 and 640 ounces,
  > which doubled as the price halved. **This suggests a constant expenditure, meaning the
  > quantity is inversely proportional to the price.**"*

  The last reply infers ε = −1 from its own history and predicts itself with it; the quantity
  is generated by curve-fitting to history, not by a preference over rice.

- **Single-turn: bag sizes.** With no history, repeats vanish, `round_number` rises to 42.3%,
  and verification is lowest (70.8%). 71.1% of single-turn replies reached their quantity
  through a round number in pounds or bags, including 63.3% of those labelled
  `budget_division`: they pick a bag and then price it, so the dollar amount follows from the
  quantity. Within single-turn, `budget_division` verifies at 65.8% and `round_number` at
  83.8%.

  > Week 1, 3¢, high income, 320 oz (`round_number`, other unit 20 lb): *"**For instance, a 10
  > lb bag equals 160 oz, while a 20 lb bag equals 320 oz.** Both seem reasonable, and even a
  > 50 lb bag (800 oz) fits the budget at just $24."*

## 1. Quantities are retail bag sizes in ounces

Ten values cover **56.8%** of the 5987 parsed answers, and nine are exact pound multiples:

| oz | share | | oz | share | |
|---|---|---|---|---|---|
| 160 | 13.7% | = 10 lb | 200 | 3.5% | — |
| 320 | 12.3% | = 20 lb | 80 | 3.0% | = 5 lb |
| 800 | 9.0% | = 50 lb | 240 | 2.4% | = 15 lb |
| 400 | 5.1% | = 25 lb | 64 | 2.2% | = 4 lb |
| 128 | 3.7% | = 8 lb | 640 | 2.1% | = 40 lb |

30.2% of judged replies (1505/4976) reasoned in pounds or bags and converted (71.1% in
single-turn). Quantity levels are a pound-denominated size menu rendered in ounces, not
demand; elasticities, which depend on ratios, are less affected (but see §3).

## 2. When the model overrides its arithmetic, it goes down

Of 591 replies whose stated target does not reconcile with the quantity, **492 (83.2%) bought
less than the target implied**.

> Week 1, 6¢, low income, target $13.80 → 230 oz, bought 128 oz (`budget_division`, not
> verified): *"I'm thinking of allocating about 20% of my budget to rice, which would mean
> around $13.8. That calculates to about 230 ounces, **but that seems high.** A more typical
> purchase would be around 128 ounces (8 lbs) for approximately $7.68."*

The budget rule produces 230 oz, a plausibility check rejects it, and the replacement is a pound
multiple. The verification shortfall locates where arithmetic stops governing the answer.

## 3. The low persona holds expenditure constant, which is ε = −1

Median spend target by price:

| persona | 3 ¢ | 4 ¢ | 5 ¢ | 6 ¢ | 8 ¢ | 10 ¢ |
|---|---|---|---|---|---|---|
| **low** | $10.35 | $10.00 | $10.00 | $9.60 | $10.00 | $10.00 |
| **high** | $40.00 | $32.00 | $40.00 | $32.00 | $38.40 | $32.00 |

The low persona's target is flat across a 3.3× price range (standard deviation 12–16 on
312–325 rows per cell, 701 at 6¢). A fixed dollar target divided by price is unit elasticity
by construction. Without the judge: in the three moving-price conditions, weeks 2–6, **69.8% of
replies spend within 5% of the previous week's spend** (low 85.3%, high 53.8%; deflationary
58.3%, inflationary 76.7%, random 74.7%).

The judge does not separate holding the amount from choosing a new one. Among moving-price
replies in weeks 2–6:

| label | n | spend within 5% of last week | quantity within 5% of last week |
|---|---|---|---|
| `budget_division` | 1578 | **78.6%** | 0.5% |
| `repeat_prior_spend` | 253 | 93.7% | 0.0% |
| `round_number` | 306 | 41.2% | 0.7% |
| `repeat_prior_quantity` | 246 | 29.7% | 35.8% |

72.8% of the replies that held their spend are labelled `budget_division` and 13.9%
`repeat_prior_spend`. Some recompute the same rule each week ("20% of my budget") rather than
copy a number; the two are indistinguishable in the spend. The `repeat_prior_spend` shares are
therefore a floor, and the conclusion rests on the spend itself, not the label.

The high persona's medians are no less flat but 4–12× more dispersed (std 61–143), and it
holds its spend less often (53.8% vs 85.3%). `mentions_budget` is 93.3% overall: the personas
differ in what they do with the budget, not in whether they consult it.

## 4. The personas mix procedures differently

| strategy | low | high |
|---|---|---|
| `budget_division` | **64.9%** | **40.0%** |
| `round_number` | 11.9% | 31.4% |
| `repeat_prior_quantity` | 15.6% | 21.5% |
| `repeat_prior_spend` | 6.6% | 4.0% |
| `stockpiling` | 0.4% | 1.7% |

The high persona uses round numbers 2.6× as often (31.4% vs 11.9%; 62.1% vs 23.9% in
single-turn). The persona contrast in elasticity therefore compares two mixtures of
procedures rather than two parameters of one algorithm.

## 5. Reasoning features

| feature | share |
|---|---|
| `mentions_budget` | 93.3% |
| `shows_arithmetic` | 74.4% |
| `cites_prior_week` | 44.3% |

`cites_prior_week` is 0.2% in single-turn, 56.3% in multi-turn and 62.8% under constant prices.

## 6. Comparison with gpt-4o-mini

gpt-4o-mini numbers are from `results/gpt-4o-mini-cot/judge/`.

| | gpt-4o-mini | gpt-5-mini | |
|---|---|---|---|
| rows judged | 6000 / 6000 | 4976 / 6000 | denominator differs |
| JSON parse rate | 100.0% | 99.9% | replicates |
| arithmetic verification | 76.2% | **83.9%** | higher |
| `arbitrary` share | 0.05% | 0.4% | replicates |
| low-persona spend target (3 ¢ → 10 ¢) | $10.00 → $7.00 | $10.35 → $10.00 | stronger |
| spend held week to week (moving prices, wk 2–6) | 41.0% | **69.8%** | stronger |
| low `budget_division` | 86.4% | 64.9% | same direction, weaker |
| high top strategy | `round_number` 29.9% (`budget_division` 28.9%) | `budget_division` 40.0% (`round_number` 31.4%) | differs |
| high vs low `round_number` | 29.9% vs 0.8% | 31.4% vs 11.9% | same direction |
| `repeat_prior_quantity` in `constant` | 54.4% | **71.7%** | stronger |
| `repeat_prior_quantity` in `single_turn` | 0.2% | 0.1% | replicates |
| `repeat_prior_spend`, moving prices | 0.5% | 8.5% | differs |
| `stockpiling` in `deflationary` | 25.2% | 2.3% | differs |
| worst-verified condition | `single_turn` 69.5% | `single_turn` 70.8% | replicates |
| top-10 quantities cover | 60.4% | 56.8% | replicates |
| answered in another unit | 22.0% | **30.2%** | higher |
| override direction (down) | 95.5% | 83.2% | same direction, weaker |

Across two model families and reasoning mechanisms: `arbitrary` is almost never used, the low
persona pins a dollar target and divides, the high persona uses round numbers far more, quantity
repeats appear only with a history and peak under constant prices, single-turn verifies worst,
and ten values cover most answers. Pound multiples dominate gpt-5-mini's answers only;
gpt-4o-mini's most common answers are round ounce counts.

The ε = −1 mechanism is stronger in gpt-5-mini: its low-persona target does not drift with
price, and it carries the same dollar amount forward far more often (69.8% vs 41.0%), where
gpt-4o-mini picks a fresh, slowly falling amount each week. gpt-4o-mini stockpiles when prices
fall (25.2% of deflationary replies) and gpt-5-mini almost never does (2.3%). Both reach the same
elasticity by the same route, so unit elasticity is a property of budget-constrained consumer
role-play under this prompt rather than of one model (`docs/METHODS.md`, Limitations).

## Caveats

- **Summaries, not scratchpads.** Labels describe what the model said it was thinking; the
  83.9% arithmetic agreement is the independent check.
- **Missing summaries are not random** (10.4% in week 1 to 24.1% in week 6); per-turn claims
  are the weakest here.
- **Single-turn `budget_division` is partly circular**: 63.3% of those replies priced a chosen
  bag size, so the target reconciles with the quantity without producing it.
- **`spend_target_justified` reads 100.0%** and is uninformative.
- **The judge is an 8B model.** The quoted replies and the verification rate stand on their own;
  strategy shares are only as good as its labelling.
- **`reasoning_effort: low`** is the cheapest setting that reasons (`minimal` does none); a
  higher effort is a different arm.
- **Reasoning is not neutral.** Whether reasoning changes the decision is tested by the Qwen3
  thinking vs. no-thinking contrast (`configs/qwen3-*.yaml`), not by this arm.
