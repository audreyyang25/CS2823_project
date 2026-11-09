# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research experiment, not a product: an LLM role-plays a consumer with an income persona and
picks a purchase quantity at each price. The pilot product is **rice bought in ounces at prices
in cents per ounce** (reference ~6 c/oz, grid 3-10). The code fits demand curves and price elasticities
across three axes — single-turn vs. multi-turn, price trajectory (constant / inflationary /
deflationary / random), and persona (low vs. high income). Prompts follow prompt 2 of
Gui & Toubia (2023). Changing a prompt or a trajectory changes the experiment, so treat
`prompts.py` and `trajectories.py` as scientific instruments rather than implementation
detail, and flag such changes rather than making them silently.

## Commands

```bash
pip install -e ".[analysis,dev]"      # local work needs the analysis + dev extras only

# End-to-end locally with no GPU, using the synthetic consumer:
python -m demand_sim.run --config configs/pilot.yaml --out results/mock --backend mock
python -m demand_sim.analyze results/mock

# Real inference: a C3 batch job (see the `c3` skill)
c3 deploy -f && c3 pull <job-id>
```

`pyproject.toml` sets `pythonpath = ["src"]` for pytest; scripts need `PYTHONPATH=src`
(which `run.sh` exports).

## Architecture

**`run.py` drives everything in lockstep by turn, not by session.** At turn *t*, every
still-active session gets its next user message appended, and all of them go to the backend
as one batch. Multi-turn histories therefore build up sequentially while each turn still gets
full GPU batching. Consequences worth remembering:

- `responses.jsonl` is appended one row per reply, flushed as it arrives, ordered by turn
  but in completion order within a turn. Key on `session_id` + `turn`; never assume adjacency.
- `transcripts.jsonl` is one line per session, rewritten at the end of every invocation,
  holding both the `messages` the model saw and a `turns` list with each week already parsed.
- **An output directory is resumable and extendable.** Re-running into the same `--out`
  replays the saved rows into each session's history and makes only the missing calls; a
  larger `--n-trials` adds trials. A call that fails after `model.max_retries` is skipped
  and left for the rerun. It refuses if the config differs in anything but `PLUMBING_KEYS`
  (`run.py`), so two experiments can never mix in one directory.
- **Seeds and random shuffles are keyed on session identity** (`stable_int`), never on grid
  position, so resuming or raising `n_trials` leaves existing trials bit-identical. Keep it
  that way: an order-dependent RNG would silently reshuffle trials already collected.
- **Random trajectories are paired across personas** (`paired_random`, default on): the
  shuffle key omits the persona, so `mt-random-low-k` and `mt-random-high-k` see one order.
  `results/pilot-qwen-{3b,7b,14b}` (100 trials, 2026-11-04) are paired; `results/pilot-huit`
  and `results/pilot-qwen-*-10trial` predate the key, so their `config.yaml` lacks it and
  resuming one keeps it unpaired automatically. The two sets' random conditions draw
  different price orders: treat the 10-trial runs as a separate baseline, not a subset,
  and don't compare them to the paired runs trial-by-trial.

**Backends are interchangeable behind `generate(conversations, seeds)`** (`backends.py`):
`vllm` (offline batch on the local GPU — what runs on C3), `openai` (any compatible endpoint,
for a served model or a frontier API), and `mock`. The mock is the test oracle, not a stub: it
is a constant-elasticity consumer with ε = −2 (low income) and −0.5 (high income), so a
correct `analyze.py` must recover roughly those numbers. Use it to validate pipeline or stats
changes. A mock run overwrites `model.name` with `"mock"` so synthetic rows can never be
mistaken for real model output.

**Grid construction is asymmetric on purpose** (`build_sessions`). Multi-turn enumerates
trajectory × persona × trial. Single-turn has no history, so the trajectory it "came from" is
meaningless; it enumerates each distinct price level × persona × trial instead. The pilot grid
is therefore 600 calls (constant_price 6 is already a grid level, so it adds no single-turn cell), not the 960 a naive 2×4×2×T×N count suggests.

**Trajectories deliberately share identical price levels** — inflationary is ascending,
deflationary descending, random a shuffle. That is what makes the path-dependence test
possible: quantities are compared at the *same* price under different histories. The `random`
pattern exists to break the price/turn correlation that the monotone paths have, which
separates a budget-depletion-over-weeks effect from genuine price response; the `constant`
pattern measures that drift directly.

**Units are configuration, not string literals** (`config.py:Units`). Switching the product
changes prompt wording, reply parsing and the mock's calibration in lockstep, so all three read
from the same `units:` block. Two consequences: `quantity_examples` appears in the system prompt
as the answer format and is a live anchoring risk (sweep it before trusting quantity *levels*,
as opposed to elasticities); and because cents prices carry no `$`, a reply like "32 ounces at
6 cents" holds two bare integers, so extraction prefers an `ANSWER:` line, then a number carrying
the quantity unit, then a convertible unit (pounds, converted and flagged `unit_mismatch`), then
the last integer no price word follows. Never reduce this to "last integer wins".

**Chain of thought is stored apart from the decision** (`prompts.py:parse_response`).
`reasoning` collects `<think>`-style scratchpads (closed, unclosed, or closing-tag-only) plus
any prose before an `ANSWER:` line; `answer_text` is the remainder and is what gets appended
to the conversation history. Flags to respect when analyzing: `truncated` (scratchpad cut off
by `max_tokens`), `quantity_from_reasoning` (salvaged from inside the scratchpad — low quality),
and `unit_mismatch` (answered in pounds and converted).

Two config flags change experimental meaning, not just plumbing:
`elicit_reasoning` swaps in a prompt asking for reasoning before the integer (a departure from
the source paper, so effectively another treatment arm; needs `max_tokens` ~256), and
`keep_reasoning_in_history` decides whether a week's scratchpad is visible to later weeks
(default off keeps multi-turn history comparable to a non-reasoning run). **With it off,
prompted reasoning collapses in multi-turn**: gpt-4o-mini reasoned in weeks 1-2, then saw
only bare `ANSWER: n` lines in its history and copied them, answering with no reasoning
from week 3 (smoke, 2026-11-05: 27/60 replies reasoned; with it on, 60/60). Check
`reasoning_chars` by `turn` before reading any elicit_reasoning multi-turn result.

**Reasoning models are a third mode, separate from `elicit_reasoning`.** Setting
`model.reasoning_effort` (openai backend) switches to the Responses API: it sends
`max_output_tokens` (= `model.max_tokens`, which INCLUDES hidden reasoning, so ~1000 not 16)
and `reasoning`, and no temperature/top_p/seed, so those rows have `seed: null` and are not
seed-reproducible; the backend refuses temperature/top_p other than 1.0 so rows never claim
settings that were not applied. The reasoning itself is hidden; `model.reasoning_summary`
requests a readable summary, saved as `reasoning_summary` and never put back into the
history (`keep_reasoning_in_history` does not apply to it). Summaries are not guaranteed
(gpt-5-mini "auto": 51/60). Effort `minimal` did no reasoning at all on gpt-5-mini (0
reasoning tokens), so it is not a reasoning arm; `low` is the cheapest that reasons.
Every reply also records `input_tokens`, `output_tokens`, `reasoning_tokens` and
`hit_token_limit`, and `run.py` prints the token totals, so a smoke run prices a full one.
A reply cut off by the token limit is `truncated`; under `elicit_reasoning`, one cut off
before its `ANSWER:` line gets `quantity: null` instead of a number salvaged from the
reasoning. `has_answer_line: false` with a quantity means the model answered loosely.

**`analyze.py`** estimates elasticity with a Poisson GLM, `log E[q] = a + ε·log P`, which
handles `q = 0` without a `log(q+1)` fudge, and clusters standard errors by `session_id`
because answers within one chat are not independent. It builds a `condition` column
(`single_turn` or `multi_turn/<trajectory>`) that the rest of the file groups on. The
constant-price condition has no price variation and is skipped by the elasticity fits by
design.

**Week-by-week elasticity has two estimators, and they are not interchangeable.** Within one
week only the `random` trajectory varies price across sessions (the others show every
session one price), so `weekly_elasticity` (cross-sectional eps_t) uses random alone.
`transition_elasticity` (within-chat, step t-1 -> t) is a two-period Poisson fixed-effects
fit, done as a binomial GLM on (q_t, q_{t-1}); for the monotone paths it reduces to
log(sum q_t / sum q_{t-1}) / dlogP, so week-to-week drift is folded in (the constant path's
log change is printed beside it). Lags are joined on `turn - 1`, never shifted, because
unparsed rows are already gone. Outputs: `weekly_elasticity.*`, `transition_elasticity.*`,
`elasticity_dynamics.txt`.

**`judge.py` is an LLM-as-judge over the scratchpads: *why* that number, not what.** It reads
a finished run dir, labels each reply's `reasoning` (or `reasoning_summary`, so both the
`elicit_reasoning` and reasoning-model arms work from one command) with a strategy from a
taxonomy read off real output, and writes `judgements.jsonl` / `judgements.csv` /
`judge_report.txt`. Three things are load-bearing:

- **It extracts `spend_target_usd` as a number, so the judge is falsifiable.** If it says the
  model aimed at $10 and the reply bought 250 oz at 4 c/oz, `verify()` confirms
  10 * 100 / 4 == 250. `judge_report.txt` prints that agreement rate; a low rate means the
  strategy shares are not to be trusted. An LLM grading free text is otherwise unfalsifiable.
- **`--limit N` samples by hash, not `head(N)`**, because `responses.jsonl` is turn-ordered so
  a head would be nearly all week 1. The sample is chosen before already-judged rows are
  subtracted, so `--limit` names the same rows every pass and a larger limit nests the
  smaller one. Passes are resumable and flushed per label.
- **Judging on C3 needs the input staged into `c3_judge/<run>/`.** `.c3ignore` excludes
  `results/`, so a job reading straight from it would upload with no data and judge zero rows
  in silence. `judge.sh` is a separate entry point (set `script: judge.sh` in `.c3`) and fails
  loudly when the staged folder is missing. Llama-3.1-8B-Instruct is **gated** (anonymous
  fetch returns 401) so it needs `HF_TOKEN` in `.env`; `NousResearch/Meta-Llama-3.1-8B-Instruct`
  is an ungated mirror of the same weights. Llama-3.3-70B cannot run (141 GB vs the 80 GB
  ceiling, no multi-GPU).

## C3

C3 GPU-job facts (`run.sh`, `c3env/`, `.c3`, the vLLM pin, deploy/resume) live in the
`c3` skill (`.claude/skills/c3/SKILL.md`); load it before any C3 work. They were established by
paid probes and are not in C3's docs: never "simplify" any of it without re-probing first.

## Status

The full 100-trial pilot is **done**: job `job_1793815072136_xewsay` (2026-11-04) ran the
3B/7B/14B ladder on one L40, 6000 calls each, parse rates 99.9/99.9/100%, 7m47s of billed
time for £0.12. `run.sh` points at `configs/pilot.yaml`; `configs/smoke.yaml` is the shakeout.

**The headline elasticities are a prompt artifact, not a finding.** Every multi-turn fit lands
near -1 and tightens with model size (14B deflationary/low = -0.998, SE 0.001), because the
model computes `quantity = rice_budget / price` with `rice_budget` a fixed *share* of the
stated grocery budget. Median weekly expenditure is flat across the whole 3.3x price range
(14B/high $45/48/50/60/48/50), so e = -1 is arithmetic. Two corollaries: the persona contrast
collapses (14B low -0.998 vs high -0.944), and single-turn is separately broken -- 14B/low
fits **+0.593, p<0.001**, an upward-sloping demand curve. Quantities stay absurd (14B/high
1000 oz = 62.5 lb of rice a week; 3B/low spends $60 of a $69 grocery budget on rice alone).
Fixing this needs a prompt arm, not more trials; see the four-arm proposal in TODO.

At constant price the models repeat the *identical* quantity every week (7B drift coefficient
exactly 0.0000, p=1.0; 14B/low has zero variance, hence a NaN SE), so there is no
budget-depletion drift to separate from price response.

Open experimental problems, all observed in real output, none solved:
- **Prompt anchoring dominates levels.** With `(e.g., 0, 8, 16)` in the system prompt, 6/8
  answers were exactly 8 or 16. Removing it swung answers to 5-10000. The `elicit_reasoning`
  template had the same anchor, "(e.g., ANSWER: 16)", until 2026-11-05; it is gone from both
  prompts and `quantity_examples` is now unused. No reasoning run predates the removal.
- **No sense of scale.** Nothing tells the model how much rice a household eats, so quantities
  stay physically absurd (12,500 oz = 781 lb) even when within budget. The untried fix is to
  sell rice in fixed-size bags and ask for a number of bags, restoring discrete units.
- **Budget arithmetic can force elasticity.** A persona budget that binds on the test product
  alone yields unit elasticity by construction, so `persona_text` states the budget covers ALL
  groceries. The low persona still produced exactly constant expenditure ($120 at both prices).
- **A non-binding budget flattens demand.** At a 0.30 food share the high persona was perfectly
  flat at 12,500 oz, giving no elasticity; its `budget_fraction` is now 0.12 (Engel's law).
- `budget_period` must match the turn cadence, which is weekly.

Check the parse rate that `analyze.py` prints before reading any result.
