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
pytest                                 # whole suite (fast; mock backend, no GPU)
pytest -q tests/test_core.py::test_parse_quantity   # single test

# End-to-end locally with no GPU, using the synthetic consumer:
python -m demand_sim.run --config configs/pilot.yaml --out results/mock --backend mock
python -m demand_sim.analyze results/mock

# Real inference: a C3 batch job (see "C3" below)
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
(default off keeps multi-turn history comparable to a non-reasoning run).

**`analyze.py`** estimates elasticity with a Poisson GLM, `log E[q] = a + ε·log P`, which
handles `q = 0` without a `log(q+1)` fudge, and clusters standard errors by `session_id`
because answers within one chat are not independent. It builds a `condition` column
(`single_turn` or `multi_turn/<trajectory>`) that the rest of the file groups on. The
constant-price condition has no price variation and is skipped by the elasticity fits by
design.

## C3

C3 (https://docs.cthree.cloud/) runs **batch GPU jobs, not a hosted inference API**, so real
inference means submitting a job that loads the model with vLLM in-process. `run.sh` is the
entry point and writes to `$C3_ARTIFACTS_DIR`, the only directory collected on exit.

Everything below was established by probe on 2026-10-30, costs real money to re-derive, and
is not in C3's docs. Do not "simplify" any of it without re-probing first.

**No Docker image. Use `python:` mode.** `.c3` points at `c3env/` (a `pyproject.toml` +
`uv.lock` pair, no virtualenv on disk); C3 builds that environment on a CPU worker that has
network and caches it across jobs. `c3env/` is deliberately separate from the repo's own
`pyproject.toml` because vLLM is linux-only and would break `pip install -e .` on macOS.
A custom image is not just unnecessary but impossible: **C3 refuses images over ~8 GB** with
`API error 409 (IMAGE_UNAVAILABLE)` (verified: 7.0 GB submits, 10.3 GB and 14.7 GB do not),
and vLLM's smallest official image is 10.3 GB. That error code is undocumented and names
neither size nor image.

**`provider: nextgen` is load-bearing.** nextgen jobs reach huggingface.co (DNS, TCP and HTTPS
all verified), so weights download in-job and nothing is uploaded. **crusoe jobs have no DNS
at all** — egress is provider-specific, so never generalise one provider's behaviour. The cost:
nextgen supports only legacy storage, so **every deploy needs `--storage=legacy`** and there is
no persistent workspace, meaning weights re-download each run. nextgen is also cheaper
(£0.95/hr vs £1.42). Pinning crusoe would require staging weights as a data resource and
running with `HF_HUB_OFFLINE=1`.

**vLLM is pinned to 0.19.1 by the host driver.** nextgen hosts have a CUDA 12.2 driver
(`found version 12020`). vLLM 0.20.0+ ships torch built for CUDA 13 and dies on load; 0.19.1
is the newest release whose torch (2.10.0) targets CUDA 12. Check `nvidia-*-cu12` vs `-cu13`
in `uv.lock` after any bump. vLLM 0.19.1 is API-compatible with `backends.py` (verified by
introspecting `LLM.chat` and `SamplingParams`).

**Hardware ceiling:** 80 GB is the largest profile and there are **no multi-GPU profiles**, so
`tensor_parallel_size > 1` is unavailable and Qwen2.5-72B (~145 GB in bf16) cannot run at all.
32B (65.5 GB) fits an 80 GB card.

**Resuming on C3 goes through the upload.** Legacy storage keeps nothing between jobs, so
`run.sh` passes `--resume-from c3_resume/<config-name>`, a folder the user stages from the
last `c3 pull`, and writes to `$C3_ARTIFACTS_DIR/<config-name>` (no timestamp). It is
deliberately not in `.gitignore` or `.c3ignore`: whether C3's upload honours `.gitignore`
is unverified, and ignoring it would silently start every job from scratch. Also
unverified: whether `$C3_ARTIFACTS_DIR` is collected when a job is killed at its `time:`
limit (rows are flushed as written, so a partial run survives if it is).

C3 cannot pass an environment variable into a job, so `run.sh` selects its config from the
`ACTIVE_CONFIG` variable in the file. `CONFIG=... c3 deploy` sets it only in the local CLI and
the job silently falls back to the default.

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
  answers were exactly 8 or 16. Removing it swung answers to 5-10000. `quantity_examples` is
  now used only by the `elicit_reasoning` template, where it is still an anchor.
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

## TODO

- **Remove the remaining `quantity_examples` anchor.** The default prompt no longer shows
  example quantities (see Status), but the `elicit_reasoning` template still says
  "(e.g., ANSWER: 16)". Removing it is a prompt change, so run it as its own arm and compare
  parse rate, `unit_mismatch` count, the quantity distribution and fitted ε against runs
  that had it.
