# LLM consumer demand curves

An LLM role-plays a consumer with an income persona and decides how much of a
non-perishable, storable product to buy at each price. The pilot buys **rice in ounces
at prices in cents per ounce** (~6 c/oz is a normal shelf price; the grid spans 3-10).
We fit demand curves and price elasticities across:

- **Setup:** single-turn (each price in a fresh chat) vs. multi-turn (one chat, "next week…")
- **Price trajectory:** constant, inflationary (ascending), deflationary (descending), random (shuffled)
- **Persona:** low vs. high income

Prompts follow prompt 2 of Gui & Toubia (2023); see `src/demand_sim/prompts.py`.

**Status:** the pipeline runs end to end on C3 (Qwen2.5-3B-Instruct on an L40S, 8/8 replies
parsed). The 600-call pilot has not been run. Open experimental problems — prompt anchoring,
the model's missing sense of scale, and budgets that either force or flatten elasticity — are
listed with evidence at the end of `CLAUDE.md`.

## Layout

```
configs/pilot.yaml        full grid (600 calls); configs/smoke.yaml is an 8-call shakeout
src/demand_sim/
  prompts.py              system/user templates, integer parsing
  trajectories.py         price paths
  backends.py             vllm (offline GPU) | openai (any compatible API) | mock
  run.py                  builds sessions, runs turns in lockstep batches, writes JSONL
  analyze.py              Poisson-GLM elasticities, arc elasticities, hypothesis tests, plots
run.sh, .c3               C3 batch job entry point / config
c3env/                    pyproject.toml + uv.lock for the environment C3 builds
```

## Running

**Locally, no GPU (mock consumer, checks the pipeline):**
```bash
pip install -e ".[analysis,dev]"
pytest
python -m demand_sim.run --config configs/pilot.yaml --out results/mock --backend mock
python -m demand_sim.analyze results/mock
```

**On C3 (vLLM on one L40S):**
```bash
c3 deploy -f --storage=legacy        # --storage=legacy is REQUIRED (see below)
c3 pull <job-id>
python -m demand_sim.analyze <job-id>/artifacts/<config-name>-<timestamp>
```

vLLM still does the inference, but it is installed by C3's `python:` mode from
`c3env/uv.lock` — there is no Docker image, and no virtualenv to create locally. C3 builds
that environment on a CPU worker that has network and caches it between jobs.

Three C3 facts that are not in its docs and were established by probe; `CLAUDE.md` has the
full detail and the evidence:

- **`--storage=legacy` on every deploy.** `.c3` pins `provider: nextgen`, the provider whose
  jobs can reach huggingface.co, and nextgen supports only legacy storage. Without the flag
  the deploy is refused.
- **Which config runs is set in `run.sh`**, via `ACTIVE_CONFIG`. C3 cannot pass an environment
  variable into a job, so `CONFIG=... c3 deploy` sets it only in your local shell and the job
  falls back to the default. `MODEL=...` is likewise a local-run override only.
- **vLLM is pinned to 0.19.1** because the hosts have a CUDA 12.2 driver; 0.20.0+ ships a
  CUDA 13 torch that fails to load.

Gated models (e.g. Llama) need `HF_TOKEN` in a `.env` file. C3 uploads it and `run.sh` sources
it, but note that this sends the token to C3.

**Against an OpenAI-compatible server** (e.g. `vllm serve`, or a frontier API for final
validation): set `model.backend: openai`, `model.base_url`, and `model.api_key_env`.

## Outputs (per run directory)

- `responses.jsonl`: one row per (session, turn), with price, prev_price, parsed `quantity`,
  `reasoning`, `answer_text`, `raw_response`, `truncated`, and seed. **Row order is by turn**
  (all turn 1, then all turn 2, …), with sessions interleaved; key on `session_id` + `turn`.
- `transcripts.jsonl`: one line per session — the `messages` the model actually saw, plus a
  `turns` list giving each week split into price / reasoning / answer / quantity
- after `analyze`: `summary.csv`, `elasticities.csv`, `arc_elasticities.csv`, `tests.txt`, `demand_curves.png`

## Design notes

- **Single-turn is deduplicated by price.** An isolated query doesn't know which trajectory it
  "belongs" to, so each distinct price level is queried `n_trials` times per persona.
- **Inflationary and deflationary use the same price levels**, so H2 compares quantities at
  identical prices (price fixed effects + per-price Mann-Whitney tests).
- **Random trajectory** (the 4th pattern) breaks the price/turn correlation in the
  monotone paths. That helps separate a "budget depletion over weeks" effect from price.
  The constant trajectory directly measures drift over turns.
- **Elasticity** comes from `log E[q] = a + ε log P` (Poisson GLM), which handles `q = 0`.
  SEs are clustered by session.
- `temperature: 1.0` with per-call seeds gives variation across the N trials while staying reproducible.
- **Personas carry a derived budget**, not hand-written text: `annual_income / periods_per_year
  * budget_fraction`. `budget_period` must match the turn cadence (weekly), or a monthly budget
  is handed to the model afresh every week. `budget_fraction` is per-persona so Engel's law can
  be modelled — and it decides whether the constraint binds at all: at 0.30 the high persona
  was perfectly flat and yielded no elasticity, so it is now 0.12. The prompt says the budget
  covers ALL groceries, because a budget binding on the test product alone forces unit
  elasticity by arithmetic.
- **Units live in `units:`**, not in hard-coded strings, because moving from dollars-per-toy to
  cents-per-ounce changes prompt wording, reply parsing and the mock's calibration together.
  `quantity_examples` used to appear in the system prompt as the answer format and **dominated
  the results** — with `(e.g., 0, 8, 16)`, 6/8 smoke replies were exactly 8 or 16. It has been
  removed from the default prompt and now feeds only the `elicit_reasoning` template, where it
  remains an anchor.
- **Cents pricing makes parsing harder than dollars did.** With no `$`, "I'll buy 32 ounces at
  6 cents" has two bare integers. Extraction therefore prefers, in order: an explicit `ANSWER: n`,
  a number carrying the quantity unit (`32 ounces`, `32 oz`), a number in a convertible unit
  (`2 pounds` -> 32, flagged `unit_mismatch`), then the last integer no price word follows.
  Check the `unit_mismatch` count before trusting quantity levels.
- **Chain of thought** is always stored apart from the number. `reasoning` holds `<think>`-style
  scratchpads (closed, unclosed, or closing-tag-only) and any prose before an `ANSWER:` line;
  `answer_text` is what remains. `truncated` flags a scratchpad cut off by `max_tokens`, and
  `quantity_from_reasoning` flags a number that had to be read out of the scratchpad because
  nothing was left outside it — filter those out before analysis.
- The default prompt demands a bare integer, so `reasoning` is usually empty. Set
  `elicit_reasoning: true` (and raise `max_tokens`) for a CoT treatment, or point
  `model.name` at a thinking model. Either way `keep_reasoning_in_history: false` drops the
  scratchpad from the context the later weeks see, so the multi-turn history stays comparable
  to a non-reasoning run; set it true to study reasoning that compounds across weeks.
