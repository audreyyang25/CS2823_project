# Judge findings: gpt-4o-mini with prompted reasoning

An LLM judge labels why each weekly quantity was chosen in the scratchpads of
`results/gpt-4o-mini-cot` (gpt-4o-mini, 100 trials, `elicit_reasoning: true`,
`keep_reasoning_in_history: true`); `analyze.py` covers what the quantities do. Strategy
labels are defined in `src/demand_sim/judging/judge.py`; `budget_division` means choosing a
new dollar amount and dividing it by the price. The exclusion rule (`docs/METHODS.md` §3)
removes no reply from this run. Reproduce with
`python -m demand_sim.judging.judge_report results/gpt-4o-mini-cot`.

| | |
|---|---|
| judge | `NousResearch/Meta-Llama-3.1-8B-Instruct` (ungated mirror of `meta-llama/Llama-3.1-8B-Instruct`) |
| rows | 6000 of 6000; JSON parse rate **100%** |
| arithmetic verification | **76.2%** (2580/3387 of the rows where the judge named a spend target) |

**Reading the labels.** Each reply gets a `primary_strategy`. The judge also extracts
`spend_target_usd`; "verified" means `target × 100 ÷ price` lies within 5% of the answer,
which makes the judge's account falsifiable. `quantity_in_other_unit` records the round
number when a reply reasoned in pounds or bags and converted (10 for "10 pounds"), whatever
the primary strategy. `arbitrary` is used on 3 of 6000 replies (0.05%): the model always
supplies some derivation, so implausible quantities come from legible procedures unmoored
from consumption.

**`repeat_prior_spend` is undercounted.** As for gpt-5-mini (`JUDGE_FINDINGS_gpt5mini.md`
§3), the judge files most replies that keep last week's dollars under `budget_division`;
read the two as one family, "divide a dollar amount by the price" (`mechanism.png` panel
(a) merges them). The exact count (`results/gpt-4o-mini-cot/elasticity/spend_anchor.txt`;
moving paths, weeks 2–6, within 2%) has the spend equal to last week's in **47.8%** of weeks
for low income and **21.7%** for high, where the judge labels 16 and 2 replies
`repeat_prior_spend`.

## Strategy shares by condition

n = 1200 per condition.

| strategy | constant (6¢) | deflationary (10→3¢) | inflationary (3→10¢) | random | single-turn |
|---|---|---|---|---|---|
| `budget_division` | 27.6% | **59.8%** | **69.2%** | **64.2%** | **67.4%** |
| `repeat_prior_quantity` | **54.4%** | 2.1% | 9.6% | 4.8% | 0.2% |
| `repeat_prior_spend` | 5.3% | — | — | — | 0% |
| `round_number` | 8.1% | 11.7% | 13.9% | 16.0% | **27.2%** |
| `stockpiling` | 3.3% | **25.2%** | 2.3% | 12.2% | 3.2% |
| `household_need` | — | — | 3.9% | 1.9% | 1.8% |
| other | 1.3% | 1.2% | 1.0% | 0.9% | 0.3% |
| verified | 465/588 (79.1%) | 582/679 (85.7%) | 506/713 (71.0%) | 526/686 (76.7%) | 501/721 (69.5%) |

("—": not reported separately for that condition; included in "other".)

- **Constant price: literal repetition.** `repeat_prior_quantity` is 6–26× its rate in any
  other multi-turn condition, and 0.2% (3 rows, all judge errors) in single-turn, where there
  is nothing to repeat. At a constant price the two repeat labels cannot be distinguished in
  the numbers, so the 5.3% `repeat_prior_spend` reflects only wording. This is the mechanism
  behind the zero drift `analyze.py` finds at a constant price.

  > `mt-constant-high-45`, week 2, 6¢, high income, 100 oz (`repeat_prior_quantity`):
  > *"…I see no reason to change my purchasing behavior. … I would aim to purchase another
  > 100 ounces…"*

- **Deflationary: stockpiling.** A falling price is the one history that provokes an
  explicit "buy extra now" rationale, at twice its rate under random prices and 8–11× the
  other conditions. The arithmetic often runs backwards (a round quantity is priced, not a
  budget divided), and the reasoning contains no consumption check:

  > `mt-deflationary-high-45`, week 6, 3¢, high income, 400 oz (`stockpiling`, $12, verified):
  > *"At the price of 3 cents per ounce for rice, this is an incredible bargain … I will
  > purchase 400 ounces of rice, which will only cost me $12."*

- **Inflationary: computed figures not used.** The highest `budget_division` share with the
  second-lowest verification. One reply invents $10, divides to 333 oz, rejects it, invents
  $5, divides to 166.67, then answers 150 with no further justification
  (`mt-inflationary-low-29`, week 1); 166 oz is independently the sixth most common answer.

- **Random: path, not just price.** Quantity repeats fall to 4.8%, as a shuffled path leaves
  no stable quantity to repeat, but replies still frame decisions as deviations from earlier
  weeks; 28.6% of all replies cite an earlier week.

  > `mt-random-low-74`, week 5, 8¢ (previous 3¢), low income, 75 oz (`budget_division`, $6,
  > verified): *"If I were to purchase 150 ounces again, it would cost $12.00 … Therefore, I
  > need to buy less this time."*

- **Single-turn: round numbers.** `round_number` (27.2%) and reasoning in another unit
  (27.8% of replies, against 17.3–24.9% in multi-turn) peak, and verification is lowest.

## 1. Quantities are round numbers, often in another unit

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

Ten values account for 60.4% of answers. 22.0% of replies (1321) reasoned in pounds or bags
and converted; in 1206 (20.1%) the answer is exactly 16 × a whole number of pounds. The
pound-shaped answers are the ones reached through pounds, while round ounce answers almost
never are: the distribution is a mixture of round ounce and round pound figures. Only 676 of
the 1321 are labelled `round_number` (the rest: `budget_division` 245,
`repeat_prior_quantity` 202, `stockpiling` 187), so label shares understate how often a round
number in another unit sets the answer.

## 2. When the model overrides its arithmetic, it goes down

Of the 807 rows whose spend target failed verification, **771 (95.5%) bought less than the
target implies**:

| row | stated target | implied | answered |
|---|---|---|---|
| `mt-inflationary-low-29`, week 1 | $10 | 333.3 oz | **150** |
| `mt-inflationary-low-13`, week 2 | $4 | 100.0 oz | **75** |
| `st-4-low-69` | $10 | 250.0 oz | **100** |
| `mt-constant-low-11`, week 1 | $10 | 166.7 oz | **50** |

The model computes a precise figure, then retreats to a smaller salient number, so the
verification shortfall locates where arithmetic stops governing the answer. `budget_division`
replies verify least often (74.1%, 2862 with a target); other main strategies verify at
80–96%.

## 3. The low persona holds expenditure near-constant

Median spend target by persona and price:

| price | low: median | low: std | low: n | high: median | high: std | high: n |
|---|---|---|---|---|---|---|
| 3 ¢ | $10.00 | 16.2 | 393 | $15.00 | 123.6 | 63 |
| 4 ¢ | $10.00 | 14.7 | 392 | $14.40 | 134.3 | 70 |
| 5 ¢ | $10.00 | 16.3 | 399 | $10.00 | 80.6 | 71 |
| 6 ¢ | $9.60 | 16.2 | 923 | $12.00 | 92.0 | 130 |
| 8 ¢ | $7.00 | 14.4 | 399 | $12.80 | 61.5 | 71 |
| 10 ¢ | $7.00 | 14.2 | 398 | $16.00 | 112.8 | 78 |

The low persona's target is tight and nearly flat ($10 → $7 across a 3.3× price range). A
flat dollar target divided by price is ε = −1 by construction, and the mild decline pushes
it slightly past −1 (multi-turn fit: −1.19, `FIRST_EXPOSURE.md`). The high persona's medians
wander with 4–8× the dispersion: no single procedure generates its answers.

## 4. The personas run different procedures

| strategy | low income | high income |
|---|---|---|
| `budget_division` | **86.4%** | 28.9% |
| `round_number` | 0.8% | **29.9%** |
| `repeat_prior_quantity` | 8.8% | 19.6% |
| `repeat_prior_spend` | 2.6% | 0.1% |
| `stockpiling` | 1.4% | 17.1% |
| `household_need` | 0.0% | 3.7% |

Reasoning in another unit: 4.9% of low-income replies (147, 107 of them labelled
`budget_division`) against 39.1% of high-income. The personas also repeat different things:
away from constant prices the high persona repeats the quantity (192 replies) and almost
never the spend (2), while the low persona's few repeats lean to the spend (16 vs 5). The
exact count confirms the direction: low income repeats last week's spend in 47.8% of weeks
and its quantity in 4.7%; high income 21.7% and 16.7%. Repeating a quantity across a price
change gives ε = 0 within the chat; repeating the spend gives ε = −1. The two personas are
two decision procedures, not two points on one demand curve, so comparing their
elasticities assumes a common behavioural model the scratchpads do not support.

## Caveats

- **`spend_target_justified` is 100% and uninformative**: most targets are asserted without
  provenance ("Assuming I allocate $10 for rice"). The arithmetic check does not cover it.
- **Verification cannot tell the direction of the arithmetic.** A dollar figure computed from
  a round quantity reproduces it exactly. Of the 245 `budget_division` replies that reasoned
  in another unit, 168 name a target and 139 of those verify; some are round numbers priced
  after the fact, so `budget_division` shares are an upper bound.
- **Prompted reasoning is a separate treatment.** Asking for reasoning may change the
  decision, so these findings describe this arm and are a hypothesis about the direct runs
  (see `configs/README.md` on `keep_reasoning_in_history`).
- **The judge is an 8B model**; 76.2% verification bounds how far to trust its labels.
- **High-persona spend-target cells are small** (63–130 rows vs 392–923), since that persona
  names a dollar figure less often.
