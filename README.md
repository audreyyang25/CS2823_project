# LLM consumer demand curves

An LLM role-plays a consumer with an income persona and decides how many units of a
discretionary, storable product (default: a Labubu) to buy at each price. We fit
demand curves and price elasticities across:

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

- `responses.jsonl`: one row per (session, turn), with price, prev_price, parsed quantity, raw reply, and seed
- `transcripts.jsonl`: full message histories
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
