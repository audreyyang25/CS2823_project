# Methods

Every result comes from one of two inference paths behind a single interface
(`backends.py: generate(conversations, seeds)`), so the design, prompts, parsing and
estimation are identical across them and only the inference substrate differs:

- **Path A, open-weight models:** offline batched vLLM on one GPU, run as batch jobs on the
  C3 platform. Qwen3 4B/8B/14B (thinking and non-thinking) and the Llama-3.1-8B judge.
- **Path B, hosted models:** an OpenAI-compatible endpoint (Harvard's HUIT API gateway).
  gpt-4o-mini and gpt-5-mini.

---

## 0. Experimental design

**Task.** An LLM is given an income persona and asked, in a simulated weekly grocery
setting, how many ounces of rice to buy at a stated price in cents per ounce. The price grid
is `[3, 4, 5, 6, 8, 10]` with 6 ¢/oz as the reference price. Prompts follow prompt 2 of Gui &
Toubia (2023).

**Design axes.**
1. **Setup:** `single_turn` (no history) vs. `multi_turn` (six sequential weeks).
2. **Price path:** `constant`, `inflationary` (ascending), `deflationary` (descending),
   `random` (shuffled). All four use the same set of prices, so path dependence compares
   quantities at identical prices. `random` breaks the correlation between price and week;
   `constant` measures drift over the weeks directly.
3. **Persona:** low income ($12,000/yr, food share 0.30, a $69/week grocery budget) vs. high
   income ($200,000/yr, food share 0.12, $462/week), following Engel's law. The persona
   states that the budget covers all groceries, because a budget that binds on rice alone
   forces unit elasticity by construction.

**Grid.** Multi-turn enumerates path × persona × trial. Single-turn has no history, so it
enumerates distinct price levels × persona × trial instead. With `n_trials: 100`:

| | sessions | calls |
|---|---|---|
| multi-turn | 4 paths × 2 personas × 100 = 800 | × 6 weeks = 4800 |
| single-turn | 6 prices × 2 personas × 100 = 1200 | × 1 = 1200 |
| **total** | **2000** | **6000** |

**Execution: lockstep by turn.** At turn *t* every active session receives its next message
and all of them are sent to the backend as one batch, so multi-turn histories build
sequentially while each turn is still fully batched.

**Seeding.** Per-call seeds and random price orders are keyed on session identity, never on
grid position:

```
stable_int(*parts) = int(sha256(":".join(parts))[:8], 16) >> 1     # 31-bit
turn_seed          = stable_int(cfg.seed, session_id, turn)
path shuffle       = random.Random(stable_int(cfg.seed, "trajectory", path, trial))
```

Resuming a run or raising `n_trials` therefore leaves existing trials, their seeds and their
price orders unchanged. The shuffle key omits the persona (`paired_random`), so both personas
see the same random price orders; every reported run is paired.

**Mock backend.** A synthetic constant-elasticity consumer (ε = −2 low income, −0.5 high
income) that the analysis must recover; it validates the pipeline without a GPU or API. A
mock run sets `model.name` to `"mock"`.

---

## 1. Path A: open-weight models on C3

### 1.1 Platform
C3 runs batch GPU jobs, not an inference API: a job uploads the repository, runs an entry
script on one rented GPU, and collects only `$C3_ARTIFACTS_DIR`. `run.sh` runs experiments
and `judge.sh` runs judge passes, so a judge pass cannot overwrite an experiment. C3 cannot
pass environment variables into a job, so each script selects its work from a variable in
the file (`ACTIVE_CONFIGS`, `ACTIVE_RUN`).

### 1.2 Environment
Jobs start from `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel` (the devel variant, because vLLM
compiles kernels with gcc), and the entry script installs the locked environment in-job with
`uv sync --project c3env --frozen`. `c3env/` (`pyproject.toml` + `uv.lock`) is separate from
the repository's own `pyproject.toml` because vLLM ships Linux-only wheels.

| component | version |
|---|---|
| vLLM | 0.19.1 |
| torch | 2.10.0 (CUDA 12) |
| Python | 3.12 |

The versions are fixed by the hosts' CUDA 12.2 driver: vLLM ≥ 0.20.0 ships torch built for
CUDA 13, which fails to load.

### 1.3 Hardware
One NVIDIA L40 (48 GB) per job. The platform has no multi-GPU profiles, so the largest
runnable model is bounded by a single 80 GB card. Only the `nextgen` provider's jobs reach
huggingface.co, so weights download in-job; that provider supports only legacy storage
(`c3 deploy --storage=legacy`), which keeps nothing between jobs.

### 1.4 Inference settings
Offline batched generation with `vllm.LLM(...).chat(...)`, one `SamplingParams` per
conversation so each call carries its own seed.

| | Qwen3 thinking | Qwen3 non-thinking |
|---|---|---|
| sizes | 4B / 8B / 14B | 4B / 8B / 14B |
| temperature / top_p | 0.6 / 0.95 | 0.6 / 0.95 |
| top_k / min_p | 20 / 0.0 | 20 / 0.0 |
| `max_tokens` | 3072 | 3072 |
| `max_model_len` | 5120 | 5120 |
| `chat_template_kwargs` | `{enable_thinking: true}` | `{enable_thinking: false}` |

- **Sampling** follows the Qwen3 model card's thinking-mode recipe, which warns that greedy
  sampling falls into endless repetition. `top_k` and `min_p` are sent to vLLM only when set,
  because vLLM's "disabled" value for them differs across versions.
- **`max_tokens: 3072`** was chosen from 100-call pilot runs per size: at 3072, 1.0 / 0.0 / 0.0%
  of replies hit the cap for 4B / 8B / 14B, against 3 / 13 / 10% at 2048.
- **`max_model_len: 5120`** covers the longest possible context, a week-6 history (~370
  tokens) plus the generation cap, without reserving KV cache the 14B model needs on a 48 GB
  card.
- **The thinking/non-thinking pair differs only in `enable_thinking`** (a test enforces it):
  same weights, prompt, sampling and token cap. It therefore measures whether the model
  reasons when invited, not whether reasoning ability changes demand; the non-thinking arm is
  not Qwen's recommended non-thinking configuration.

### 1.5 Resuming and truncation
An output folder is resumable: rerunning replays saved rows into each history and makes only
the missing calls, and a config that differs in anything but plumbing keys is refused. On C3,
`run.sh --resume-from c3_resume/<name>` reads a folder staged from the previous job's output.

A reply cut off inside its reasoning has no answer text and never enters the history; that
turn contributes an empty message, and the analysis excludes the conversation (§3). This also
matters for throughput: vLLM rejects an over-long prompt for the whole batch, so a scratchpad
leaking into later prompts could cost an entire turn.

### 1.6 Compute (L40)
Wall-clock time per job, including weight download and engine start-up (83 / 99 / 164 s for
4B / 8B / 14B):

| run | wall clock |
|---|---|
| Qwen3-4B thinking | 28 m 37 s (two jobs) |
| Qwen3-8B thinking | 1 h 07 m 48 s |
| Qwen3-14B thinking | 1 h 45 m 38 s |
| Qwen3 non-thinking, all three sizes | 7 m 08 s |

Prompt, grid and sampling are otherwise identical, so the difference between the two arms is
the decode cost of the reasoning.

---

## 2. Path B: hosted models

### 2.1 Endpoint
The official `openai` SDK with `base_url` set to the gateway
(`https://go.apis.huit.harvard.edu/ais-openai-direct-comdev/v2/`), which expects the key in an
`api-key` header (`api_key_env`, `api_key_header`). The same code serves any
OpenAI-compatible endpoint.

Requests within a turn run concurrently (`max_concurrency: 16`), and replies are written as
they complete. Each request has a 60 s timeout and up to 5 retries with the SDK's exponential
backoff. A call that exhausts its retries leaves its row missing for a resumed run to fill,
rather than failing the batch.

### 2.2 Arms

| | gpt-4o-mini | gpt-4o-mini, prompted reasoning | gpt-5-mini |
|---|---|---|---|
| config | `gpt-4o-mini-direct` | `gpt-4o-mini-cot` | `gpt-5-mini-think-low` |
| API | Chat Completions | Chat Completions | Responses |
| `elicit_reasoning` | false | true | false |
| `keep_reasoning_in_history` | false | true | false |
| temperature / top_p | 1.0 / 1.0 | 1.0 / 1.0 | not sent |
| seed | sent | sent | not available |
| token cap | 16 | 512 | 1000 (includes reasoning) |
| `reasoning_effort` / summary | — | — | `low` / `auto` |

**Prompted reasoning** (`elicit_reasoning: true`) uses a template that asks for reasoning
before a final `ANSWER: n` line. It departs from the source prompt and is a separate
treatment arm.

**Reasoning model.** Setting `model.reasoning_effort` switches the backend to the Responses
API, which accepts no temperature, top_p or seed: rows are saved with `seed: null`, and the
backend refuses non-default sampling values rather than record settings that were not
applied. The reasoning is hidden; the requested summary is saved as `reasoning_summary` and
never returned to the history, and 974 of 6000 replies carry none. Effort `minimal` produced
no reasoning tokens, so `low` is the lowest effort that reasons.

### 2.3 Telemetry
Each reply records `input_tokens`, `output_tokens`, `reasoning_tokens` and `hit_token_limit`
(`finish_reason == "length"`, or an incomplete Responses status with reason
`max_output_tokens`), and `run.py` prints totals, so a smoke run prices a full one.

---

## 3. Measurement and analysis

- **Storage.** `responses.jsonl` holds one row per reply, written in completion order within
  a turn, so rows are keyed on `session_id` + `turn`. `transcripts.jsonl` holds each
  session's messages as the model saw them.
- **Quantity extraction.** Prices are bare cents, so "32 ounces at 6 cents" contains two
  integers. Extraction prefers an `ANSWER:` line, then a number with the quantity unit, then a
  convertible unit (pounds to ounces, flagged `unit_mismatch`), then the last integer not
  followed by a price word.
- **Reasoning is stored apart from the decision.** `<think>` blocks and any prose before
  `ANSWER:` go to `reasoning`; only `answer_text` enters the history. Rows carry the flags
  `truncated`, `quantity_from_reasoning`, `unit_mismatch` and `has_answer_line`.
- **Exclusions.** A reply without a stated quantity (cut off by the token limit, read out of
  unfinished reasoning, or unparsable) is dropped before any fit; in multi-turn the whole
  conversation is dropped, since later weeks saw the non-answer (`analyze.drop_unstated`).
  This removes 54 of 6000 gpt-5-mini replies (9 conversations) and 144 / 846 / 123 of the
  Qwen3 4B / 8B / 14B thinking replies; each run's `tests.txt` states its count. The judge
  reports apply the same exclusion.
- **Estimator.** Elasticity is the slope of a Poisson GLM, `log E[q] = a + ε log P`, which
  handles `q = 0`, with standard errors clustered by session. The constant path has no price
  variation and is excluded from elasticity fits. Week 1 of a multi-turn chat is the
  single-turn question, so multi-turn estimates and the single- vs. multi-turn contrast (H1)
  are also reported for weeks 2-6.
- **Path dependence (H2)** compares deflationary and inflationary quantities at identical
  prices, with price fixed effects and with a Mann-Whitney test at each price. The effect size
  is the win rate: the share of (deflationary, inflationary) pairs in which the deflationary
  conversation bought more.
- **Week-by-week elasticity** has two estimators. `weekly_elasticity` compares sessions
  within a week and uses only the random path, the only one whose price varies across
  sessions. `transition_elasticity` is a within-chat fit from week *t−1* to *t* (a two-period
  Poisson fixed-effects model, fit as a binomial GLM on (q_t, q_{t−1})); on a monotone path
  it reduces to `log(Σq_t / Σq_{t−1}) / Δlog P`, so drift is included and the constant path's
  change is reported beside it.
- **LLM judge** (`judge.py`). `NousResearch/Meta-Llama-3.1-8B-Instruct` (an ungated mirror of
  `meta-llama/Llama-3.1-8B-Instruct`), greedy decoding, `max_model_len` 8192, a 900-token
  output cap, labels the strategy behind each reply from a fixed taxonomy and extracts the
  dollar amount the reply says it spends.
  - **Verification.** `verify()` checks whether that amount × 100 / price is within 5% of the
    quantity bought, which makes the labels falsifiable: gpt-5-mini 83.9%, gpt-4o-mini with
    prompted reasoning 76.2%, Qwen3 4B / 8B / 14B 99.2 / 93.4 / 95.5%, over the replies the
    analysis keeps.
  - **Parse rate.** 17780 of 18000 Qwen3 judgements parsed (4B 99.87%, 8B 96.95%, 14B 99.52%;
    every 8B failure was cut off at the output cap); gpt-5-mini 5010 of 5013, gpt-4o-mini
    6000 of 6000. All five arms were judged in one 1 h 38 m L40 job.
  - **Sampling.** `--limit N` samples by hash rather than taking the first N rows, which are
    ordered by turn; a larger limit contains a smaller one.
  - The judge undercounts `repeat_prior_spend`, filing most repeated spends under
    `budget_division`; how often a model keeps last week's spend is counted exactly by
    `analyze.spend_anchor`.

---

## 4. Reproducibility

Open-weight inference ran as single-GPU jobs (1 × NVIDIA L40, 48 GB) with vLLM 0.19.1 and
PyTorch 2.10.0 on CUDA 12, from a committed `uv.lock`. Hosted models were called through an
OpenAI-compatible gateway with the official SDK. Seeds and random price orders are SHA-256
functions of session identity, so runs can be resumed and extended without changing
collected trials, and random paths are paired across personas. Every statistic and figure is
regenerated from the replies by `scripts/reproduce.py analysis`: statistics to floating-point
precision, figures up to pixel-level differences between matplotlib installations. The Qwen3
replies are archived on Zenodo (doi:10.5281/zenodo.24597711).

Regenerating the replies is reproducible only in distribution: gpt-5-mini accepts no seed;
gpt-4o-mini was seeded, but OpenAI treats seeds as best effort; Qwen3 was seeded in vLLM,
which reproduces closely on the same vLLM version and GPU but not bit-for-bit, since batch
composition can change floating-point results.

### Limitations
1. **No sense of scale.** Nothing tells the model how much rice a household eats, so
   quantities can be implausible (12,500 oz = 781 lb a week) even when within budget.
   Elasticities are more trustworthy than levels.
2. **Elasticities near −1 are arithmetic.** The models mostly choose a dollar amount and
   divide it by the price, which forces ε = −1; `JUDGE_FINDINGS_qwen3.md` §2 confirms this
   from the reasoning at three model sizes.
3. **One small judge.** Llama-3.1-8B; a 70B judge exceeds the single-card limit. `verify()`
   constrains the arithmetic claims, but the strategy taxonomy is this judge's reading.
4. **gpt-5-mini's reasoning is seen only through summaries,** which are sometimes missing
   (974 of 6000) and verify less often than raw reasoning (83.9% vs. 93.4-99.2%).
5. **The prompt states no inventory.** In multi-turn chats the model's only memory is its own
   earlier answers, so the absence of stockpiling may reflect what it was told as much as how
   it reasons.
