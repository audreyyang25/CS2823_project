# LLM consumer demand curves

An LLM role-plays a consumer with an income persona and decides how much of a
non-perishable, storable product to buy at each price. The pilot buys **rice in ounces
at prices in cents per ounce** (~6 c/oz is a normal shelf price; the grid spans 3-10).
We fit demand curves and price elasticities across:

- **Setup:** single-turn (each price in a fresh chat) vs. multi-turn (one chat, "next week…")
- **Price trajectory:** constant, inflationary (ascending), deflationary (descending), random (shuffled)
- **Persona:** low vs. high income

Prompts follow prompt 2 of Gui & Toubia (2023); see `src/demand_sim/prompts.py`.

## Layout

```
configs/pilot.yaml        experiment grid + model settings
src/demand_sim/
  prompts.py              system/user templates, integer parsing
  trajectories.py         price paths
  backends.py             vllm (offline GPU) | openai (any compatible API) | mock
  run.py                  builds sessions, runs turns in lockstep batches, writes JSONL
  analyze.py              Poisson-GLM elasticities, arc elasticities, hypothesis tests, plots
run.sh, .c3               C3 batch job entry point / config
```

## Running

**Locally, no GPU (mock consumer, checks the pipeline):**
```bash
pip install -e ".[analysis,dev]"
pytest
python -m demand_sim.run --config configs/pilot.yaml --out results/mock --backend mock
python -m demand_sim.analyze results/mock
```

**On C3 (vLLM on one L40):**
```bash
c3 deploy -f                 # submits run.sh inside the vllm/vllm-openai image
c3 pull <job-id>             # results land under <config-name>-<timestamp>/
python -m demand_sim.analyze <pulled-dir>/pilot-<timestamp>
```
To change the model without editing the config, set `MODEL=...` in `run.sh`, or edit
`model.name` in the YAML. Gated models (e.g. Llama) need `HF_TOKEN` in a `.env` file. C3 uploads
it and `run.sh` sources it, but note that this sends the token to C3.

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
- **Units live in `units:`**, not in hard-coded strings, because moving from dollars-per-toy to
  cents-per-ounce changes prompt wording, reply parsing and the mock's calibration together.
  `quantity_examples` is shown in the system prompt as the answer format and sits right next to
  the decision, so it is an anchoring risk worth sweeping.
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
- Quantity parsing takes the **last** standalone integer, ignoring `$`-prefixed and decimal
  numbers, so a model that quotes the price back ("at $27.50 I'd buy 2") still scores 2.
