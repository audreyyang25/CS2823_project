# First exposure: is the first purchase in a chat price-insensitive?

All nine arms. Numbers come from `results/<run>/elasticity/first_exposure.txt`,
`elasticities.csv` and `spend_anchor.txt`, written by `python -m demand_sim.analysis.analyze <run>`.

**Hypothesis.** The first purchase is a default amount regardless of price, so week 1 of
`constant` (6¢/oz), `inflationary` (3¢) and `deflationary` (10¢) buys about the same
quantity, and price response appears only once there is a history.

**Result.** Rejected in its strict form: the three starting prices give different week-1
quantities in all 18 arm × income cells (Kruskal-Wallis p ≤ 0.049). The degree of response
splits the arms into three groups.

- **GPT models: an anchored first purchase.** Week-1 elasticity lies between 0 and −1
  (−0.45 to −0.89) and matches single-turn, which asks the same question; over all weeks
  the same arms fit −0.87 to −1.69. Unit elasticity appears once a history supplies the
  dollar amount that later weeks divide by price.
- **Qwen3 thinking: no first-exposure gap.** Week 1 is already at ε ≈ −1 (4B −1.00 / −0.96,
  8B −1.07 / −1.25). These arms divide the persona's weekly budget from the first decision:
  Qwen3-4B's low-income modal answers are 1,150, 2,300 and 690 oz at 6, 3 and 10¢, exactly
  $69 ÷ price, in 98-100% of conversations.
- **Qwen3 without thinking: weak, flat or upward-sloping.** Week-1 elasticity ranges from
  −0.76 to +0.68 (14B high income: starting at 10¢ buys 3.3× as much as starting at 6¢),
  while all weeks fit −0.86 to −1.84. History imposes a demand curve the first decision
  lacks.

Single- and multi-turn elicitation therefore disagree where the first decision does not
fix the dollar amount (GPT, Qwen3 without thinking) and agree where it does (Qwen3
thinking, apart from the heavy-tailed 14B high-income cell).

## Design

Each monotone path visits a price once, so week 1 of constant@6, inflationary@3 and
deflationary@10 is a first exposure by construction. The random path starts anywhere on
the grid, so its week 1 alone traces a first-exposure demand curve ("random only" below).
Week 1 of every multi-turn chat is word for word the single-turn question, giving a second,
independent sample.

## Week-1 quantities by starting price

Ounces, mean ± SE across conversations (median in parentheses). Answers cluster on round
numbers with heavy right tails, so tests are Mann-Whitney U (MWU) and Kruskal-Wallis (KW).
**Bold**: 6¢ and 10¢ starts not distinguishable at 5% (7 of 18 cells).

| arm | income | const@6 | infl@3 | defl@10 | KW p | 3 vs 6 MWU p | 6 vs 10 MWU p |
|---|---|---|---|---|---|---|---|
| gpt-5-mini | high | 531 ± 76 (320) | 689 ± 41 (800) | 397 ± 23 (320) | 1e-08 | 2e-05 | **0.065** |
| gpt-5-mini | low | 159 ± 6 (160) | 316 ± 16 (320) | 120 ± 5 (104) | 7e-27 | 4e-15 | 7e-07 |
| gpt-4o-mini, CoT | high | 332 ± 59 (160) | 536 ± 141 (180) | 230 ± 32 (160) | 6e-04 | 0.036 | **0.067** |
| gpt-4o-mini, CoT | low | 120 ± 8 (100) | 232 ± 18 (200) | 90 ± 8 (80) | 9e-16 | 1e-08 | 3e-04 |
| gpt-4o-mini | high | 200 ± 25 (100) | 431 ± 48 (125) | 295 ± 33 (100) | 3e-05 | 7e-06 | 0.005 |
| gpt-4o-mini | low | 42 ± 20 (10) | 100 ± 24 (20) | 53 ± 5 (40) | 1e-19 | 2e-15 | 6e-17 |
| Qwen3-4B, thinking | high | 8,780 ± 1,341 (7,700) | 14.6k ± 0.3k (15.4k) | 3,953 ± 148 (4,620) | 3e-46 | 6e-31 | 3e-25 |
| Qwen3-4B, thinking | low | 1,150 ± 0 (1,150) | 2,300 ± 0 (2,300) | 746 ± 63 (690) | 4e-63 | – | 8e-43 |
| Qwen3-4B, no-think | high | 28.4k ± 2.2k (46.2k) | 40.3k ± 1.5k (46.2k) | 23.3k ± 2.3k (23.3k) | 9e-09 | 6e-06 | **0.12** |
| Qwen3-4B, no-think | low | 120 ± 0 (120) | 152 ± 19 (120) | 120 ± 0 (120) | 0.049 | 0.083 | – |
| Qwen3-8B, thinking | high | 3,033 ± 324 (1,000) | 7,600 ± 782 (1,600) | 2,230 ± 226 (1,000) | 6e-07 | 1e-05 | **0.056** |
| Qwen3-8B, thinking | low | 884 ± 45 (1,150) | 2,040 ± 77 (2,300) | 448 ± 32 (690) | 1e-33 | 3e-23 | 1e-15 |
| Qwen3-8B, no-think | high | 2,730 ± 476 (1,000) | 2,842 ± 450 (1,200) | 2,858 ± 480 (1,000) | 0.024 | 0.0059 | **0.5** |
| Qwen3-8B, no-think | low | 24 ± 3 (16) | 105 ± 7 (160) | 100 ± 7 (160) | 1e-24 | 3e-16 | 4e-25 |
| Qwen3-14B, thinking | high | 2,555 ± 320 (1,000) | 22.8k ± 15.7k (1.5k) | 2,014 ± 210 (500) | 1e-08 | 2e-07 | **0.1** |
| Qwen3-14B, thinking | low | 337 ± 45 (100) | 3,155 ± 2,341 (215) | 215 ± 28 (69) | 4e-09 | 1e-04 | 2e-05 |
| Qwen3-14B, no-think | high | 9,966 ± 509 (10,000) | 15.0k ± 0.0k (15.0k) | 33.0k ± 2.5k (52.0k) | 4e-14 | 2e-25 | 8e-05 |
| Qwen3-14B, no-think | low | 1,165 ± 16 (1,150) | 1,915 ± 55 (2,300) | 723 ± 66 (432) | 8e-30 | 3e-14 | 1e-11 |

## Week-1 elasticity against the rest of the chat

Poisson GLM, log E[q] = a + ε log P; SE clustered by conversation in parentheses.

| arm | income | week 1, pooled | week 1, random only | single-turn | all weeks, multi-turn | weeks 2-6, random |
|---|---|---|---|---|---|---|
| gpt-5-mini | high | −0.45 (0.07) | −0.49 (0.14) | −0.43 (0.11) | −1.69 (0.07) | −1.21 |
| gpt-5-mini | low | −0.89 (0.05) | −1.09 (0.14) | −0.78 (0.05) | −1.13 (0.03) | −1.09 |
| gpt-4o-mini, CoT | high | −0.66 (0.24) | −0.37 (0.25) | −0.47 (0.23) | −0.87 (0.04) | −0.80 |
| gpt-4o-mini, CoT | low | −0.88 (0.09) | −1.16 (0.24) | −0.99 (0.09) | −1.19 (0.02) | −1.20 |
| gpt-4o-mini | high | −0.52 (0.14) | −1.10 (0.24) | −0.78 (0.11) | −0.94 (0.01) | −0.79 |
| gpt-4o-mini | low | −0.62 (0.24) | −0.53 (0.19) | −0.69 (0.12) | −1.02 (0.01) | −1.04 |
| Qwen3-4B, thinking | high | −1.00 (0.06) | −1.05 (0.12) | −1.09 (0.04) | −0.95 (0.07) | −1.02 |
| Qwen3-4B, thinking | low | −0.96 (0.04) | −1.01 (0.01) | −0.99 (0.01) | −0.99 (0.01) | −1.00 |
| Qwen3-4B, no-think | high | −0.53 (0.08) | −0.88 (0.25) | −1.15 (0.10) | −0.89 (0.18) | −1.64 |
| Qwen3-4B, no-think | low | −0.29 (0.11) | −0.70 (0.34) | −0.83 (0.14) | −0.99 (0.03) | −0.97 |
| Qwen3-8B, thinking | high | −1.07 (0.13) | −0.73 (0.37) | −1.22 (0.13) | −1.08 (0.03) | −1.14 |
| Qwen3-8B, thinking | low | −1.25 (0.06) | −1.26 (0.17) | −1.10 (0.06) | −1.08 (0.01) | −1.05 |
| Qwen3-8B, no-think | high | +0.12 (0.19) | +0.94 (0.59) | +0.19 (0.23) | −1.46 (0.46) | −2.03 |
| Qwen3-8B, no-think | low | −0.08 (0.10) | +0.12 (0.24) | −0.41 (0.10) | −1.84 (0.08) | −1.13 |
| Qwen3-14B, thinking | high | −2.44 (0.82) | −1.50 (0.29) | −1.53 (0.12) | −1.56 (0.49) | −0.91 |
| Qwen3-14B, thinking | low | −2.62 (0.93) | −1.10 (0.36) | −0.52 (0.49) | −1.77 (0.57) | −1.06 |
| Qwen3-14B, no-think | high | +0.68 (0.09) | +0.16 (0.32) | +0.42 (0.17) | −0.92 (0.01) | −1.03 |
| Qwen3-14B, no-think | low | −0.76 (0.06) | −0.69 (0.11) | −0.65 (0.05) | −0.86 (0.02) | −0.90 |

## Modal answers

The modal answer is often the same across starting prices even when means differ:
gpt-4o-mini, high income, answers 100 oz most often at all three; Qwen3-8B without
thinking, high income, answers 1,000 oz most often at 6¢ and 3¢. The means differ through
a right tail of large purchases, mostly at 3¢. In the GPT arms and Qwen3 without thinking
the first answer is a round default plus a price-dependent tail; in Qwen3 thinking it is
budget arithmetic.

## Caveats

- **Quantity levels are often implausible**; compare levels within an arm only. Qwen3-4B
  without thinking, high income, answers 46,200 oz at both 3¢ and 6¢ ($462 ÷ 1¢, the
  budget divided by one cent rather than by the price). Qwen3-14B without thinking buys a
  median 52,000 oz when it starts at 10¢.
- **Qwen3-14B thinking has heavy tails** (inflationary@3 mean 22.8k, median 1.5k), so its
  pooled week-1 fits (−2.44 / −2.62, SE ≈ 0.9) are unreliable; the random-only fits
  (−1.50 / −1.10) are the better estimate.
- **The estimator recovers a known answer.** On the mock consumer (ε = −2 / −0.5, no
  anchoring) the week-1 fits match the truth within 0.3 (`tests/test_analysis.py`).

## What later weeks remember

If the first purchase is anchored and later weeks are arithmetic from it, week t should be
predicted by week 1 in the GPT arms but not in Qwen3 thinking, whose anchor is the stated
budget. `analyze.spend_anchor` fits weeks 2-6 of the inflationary, deflationary and random
paths with three nested Poisson GLMs (clustered by session), compared by 5-fold
out-of-sample deviance with whole sessions held out:

| model | linear predictor |
|---|---|
| level | log P_t |
| week1 | level + log q_1 + log P_1 |
| week1+lag | week1 + log q_{t−1} + log P_{t−1} |

Holding week 1's dollars fixed gives coefficients of 1 on log q_1 and log P_1; carrying
last week's dollars forward gives 1 on the lag terms and 0 on week 1; no memory (the mock,
checked in `tests/test_analysis.py`) gives 0 throughout.

**The GPT arms carry last week's spend forward; week 1 matters only as the start of that chain.**

- Adding week 1 cuts out-of-sample deviance on the random path by 1.9× (gpt-5-mini, high
  income) to 4–26× elsewhere, with a week-1 quantity coefficient of 0.88–1.35.
- Adding last week cuts it by a further 1.5–2.6×. On the pooled paths the week-1 terms then
  fall to −0.12 to +0.08, and the lag coefficients are 0.97–1.07 on quantity and 0.73–1.21
  on price. gpt-4o-mini CoT, high income, keeps only part of last week's spend (lag price
  coefficient 0.57–0.73).
- This week's spend is within 2% of last week's in 85% (low) / 51% (high) of gpt-5-mini's
  weeks, 45% / 66% for gpt-4o-mini, and 48% / 22% for gpt-4o-mini CoT, although the price
  changes every week on these paths.

This accounts for the path premium. Week-1 demand is shallower than −1, so a 10¢
deflationary start locks in more dollars than a 3¢ inflationary start (gpt-4o-mini median
week-1 spend $4.00 vs $0.60 low income, $10.00 vs $3.75 high income), and the model then
divides that amount for six weeks. gpt-5-mini, high income, additionally raises its spend
as prices fall (median $32 in week 1 to $94 in week 6 on the deflationary path, against
$24 → $20 on the inflationary path), giving the largest premium of the OpenAI arms (5×).
It is also consistent with `fig_last_price`: last week's price has no effect alone, only
together with last week's quantity, i.e. as a dollar amount.

**Qwen3 thinking.**

- **4B** spends the persona's budget in 81% (low) and 97% (high) of weeks. Memory terms
  barely help out of sample (at most 2% lower deviance, and worse on the random path), and
  its low-income ε is exactly −1.
- **8B** is partly budget-anchored: $69 modal spend in 73% of low-income weeks, lag
  coefficients 0.39–0.54 (low income).
- **14B** behaves like the GPT arms: week 1 cuts deviance 6–8× on the random path and the
  lag carries the rest, while only 25% (low) and 40% (high) of its weeks spend the full
  budget.
