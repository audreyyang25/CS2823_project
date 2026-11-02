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
full GPU batching. Two consequences worth remembering:

- `responses.jsonl` is ordered by turn (all turn 1, then all turn 2, …) with sessions
  interleaved. Key on `session_id` + `turn`; never assume adjacency.
- `transcripts.jsonl` is one line per session, written at the end, holding both the
  `messages` the model saw and a `turns` list with each week already parsed.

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
is therefore 620 calls, not the 960 a naive 2×4×2×T×N count suggests.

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

C3 (https://docs.cthree.cloud/) runs **batch GPU jobs, not a hosted inference API**, so there
is no base URL to call — real inference means submitting a job that loads the model with vLLM
in-process. `.c3` requests the hardware and container; `run.sh` is the entry point and writes
results to `$C3_ARTIFACTS_DIR` (`/artifacts`), the only directory collected on exit. Hardware
classes are `l40` (48 GB, default), `a100`, `h100`.

Unverified assumptions in the current job config, worth confirming before trusting a run:
the pinned `vllm/vllm-openai` image tag is current, and C3 jobs have outbound internet to
download weights from HuggingFace. Gated models need `HF_TOKEN` in a `.env` file, which C3
uploads and `run.sh` sources — note that this ships the token to C3.

## Status

Everything has been validated against the mock backend only; **no real model has been run yet**.
`configs/smoke.yaml` (8 calls) exists to shake out a C3 job before paying for the 600-call pilot. The likeliest first failure on a real model is replies that aren't a single
integer, so check the parse rate that `analyze.py` prints before reading any result.

## TODO

- **Try prompting without `quantity_examples`** to remove the anchoring risk. Right now
  "(e.g., 0, 8, 16, ...)" in the system prompt (and "ANSWER: 16" in reasoning mode) is the
  only concrete quantity the model sees, and it may pull answers toward 0/8/16 or multiples
  of 8. The trade-off: without the examples the model may follow the format worse (prose,
  pounds, ranges), so compare parse rate and `unit_mismatch` count alongside the quantity
  distribution and fitted ε. This is a prompt change, so run it as its own arm and don't
  compare it silently with runs that had the examples. Today an empty string would leave
  "(e.g., , ...)" in the prompt, so the template needs to drop the clause when it's empty.
