# Technical setup (methods outline for the paper)

Two inference paths produce every result in this project, behind one interface
(`backends.py: generate(conversations, seeds)`) so that the experimental design, prompt
construction, parsing and estimation are **identical** across them and only the inference
substrate differs:

- **Path A — open-weight models, self-hosted.** Offline batched vLLM on a single rented
  GPU, submitted as a batch job to the C3 platform. Covers Qwen3 (4B/8B/14B, thinking
  and non-thinking) and the Llama-3.1-8B judge.
- **Path B — frontier models, hosted API.** An OpenAI-compatible endpoint reached through
  Harvard's HUIT API gateway. Covers gpt-4o-mini and gpt-5-mini.

Everything below is verified against the committed configs, `backends.py`, `c3env/uv.lock`
and the C3 job records; figures are not estimates unless labelled as such.

---

## 0. Shared experimental design (state once, before either path)

Both paths run the same grid, so this belongs in the paper before the infrastructure split.

**Task.** An LLM is given an income persona and asked, in a simulated weekly grocery
setting, how much rice to buy at a stated price. Product is rice in **ounces** priced in
**cents per ounce**; the price grid is `[3, 4, 5, 6, 8, 10]` with **6 ¢/oz as the
reference price** (not the grid median, 5.5). Prompts follow prompt 2 of Gui & Toubia
(2023).

**Three design axes.**
1. **Setup** — `single_turn` (no history) vs `multi_turn` (6 sequential weeks).
2. **Price trajectory** — `constant`, `inflationary` (ascending), `deflationary`
   (descending), `random` (shuffled). All four use the *identical set* of price levels,
   which is what makes path-dependence testable: quantities are compared at the *same*
   price under different histories. `random` breaks the price/turn correlation that the
   monotone paths carry, separating budget-depletion-over-weeks from genuine price
   response; `constant` measures that drift directly.
3. **Persona** — low income ($12,000/yr, food share 0.30 → **$69/week** grocery budget)
   vs high income ($200,000/yr, food share 0.12 → **$462/week**). The food shares follow
   Engel's law. `persona_text` states the budget covers **all** groceries, not rice alone,
   because a budget that binds on the test product alone forces unit elasticity by
   construction.

**Grid size (asymmetric by design).** Multi-turn enumerates trajectory × persona × trial.
Single-turn has no history, so the trajectory it "came from" is meaningless; it enumerates
each *distinct price level* × persona × trial instead. At `n_trials: 100`:

| | sessions | calls |
|---|---|---|
| multi-turn | 4 traj × 2 personas × 100 = 800 | × 6 turns = **4800** |
| single-turn | 6 levels × 2 personas × 100 = 1200 | × 1 turn = **1200** |
| **total** | **2000** | **6000** |

(Because `constant_price: 6` is already a grid level it contributes no extra single-turn
cell — so 6000, not the 9600 a naive 2×4×2×6×100 count implies.)

**Execution order: lockstep by turn, not by session.** At turn *t*, every still-active
session has its next user message appended and **all of them are sent to the backend as one
batch**. Multi-turn histories therefore build sequentially while each turn still receives
full batching. Worth stating in the paper because it is what makes 6000 multi-turn calls
affordable on one GPU, and because it determines the failure granularity (see §1.6).

**Determinism and seeding.** Per-call seeds and the random-trajectory shuffles are keyed on
**session identity**, never on grid position:

```
stable_int(*parts) = sha256(":".join(parts))[:4] as int >> 1      # 31-bit
turn_seed          = stable_int(cfg.seed, session_id, turn)
trajectory shuffle = random.Random(stable_int(cfg.seed, "trajectory", traj, trial))
```

Consequences to report: raising `n_trials` or resuming an interrupted run reuses every
saved reply and gives existing trials the same seeds and price orders, where an
order-dependent RNG would silently reshuffle already-collected data. A seed fixes the
inputs to a call; whether it also fixes the reply depends on the backend (§4).

**Paired randomness across personas** (`paired_random`, default on). The shuffle key omits
the persona, so `mt-random-low-k` and `mt-random-high-k` see the *same* price order. This
removes price-order variation from the persona contrast. Every run reported here is paired.

**Mock backend as test oracle.** A synthetic constant-elasticity consumer (ε = −2 low,
−0.5 high) that a correct `analyze.py` must recover. Used to validate the pipeline and the
estimator with no GPU. A mock run overwrites `model.name` with `"mock"` so synthetic rows
can never be mistaken for real output.

---

## 1. Path A — open-weight models on C3 (self-hosted, offline batched vLLM)

### 1.1 What C3 is, and why the design looks like this
C3 is a **batch GPU-job platform, not a hosted inference API**: you submit a repo plus an
entry script, it runs on one rented GPU, and only `$C3_ARTIFACTS_DIR` is collected on exit.
So "real inference" means a job that loads the model **in-process with vLLM** and writes
results to that directory. The entry point is `run.sh` (experiments) or `judge.sh` (judge
passes), as two separate scripts so a judge pass can never overwrite an experiment run.

### 1.2 Environment construction
No Docker image. C3's `python:` mode builds `c3env/` (a `pyproject.toml` + `uv.lock` pair)
on a CPU worker that has network, and caches it across jobs, so nothing is compiled or
downloaded locally. `c3env/` is deliberately **separate from the repo's own
`pyproject.toml`** because vLLM ships linux-only wheels and would break editable installs
on macOS; uv resolution is pinned to `sys_platform == 'linux' and platform_machine == 'x86_64'`.

A custom image is not merely unnecessary but impossible here: **C3 rejects images over
~8 GB** (`API error 409 IMAGE_UNAVAILABLE`; 7.0 GB submits, 10.3 GB and 14.7 GB do not) and
vLLM's smallest official image is 10.3 GB.

### 1.3 Software versions (and the constraint that fixes them)
| component | version | why |
|---|---|---|
| vLLM | **0.19.1** | newest release whose torch targets CUDA 12 |
| torch | **2.10.0** (cu12) | — |
| Python | 3.12 | `requires-python = ">=3.12,<3.13"` |

This is **driver-forced, not a preference**: the provider's hosts carry a **CUDA 12.2**
driver (reported as `found version 12020`), and vLLM ≥ 0.20.0 ships torch built for CUDA 13,
which fails at load. Any version bump must re-check `nvidia-*-cu12` vs `-cu13` in `uv.lock`.

### 1.4 Hardware and provider
- **GPU: 1 × NVIDIA L40, 48 GB**, £0.95/hr. Single-GPU only — **the platform offers no
  multi-GPU profiles**, so `tensor_parallel_size > 1` is unavailable and the 80 GB
  single-card ceiling is a hard model-size limit (Qwen2.5-72B at ~145 GB bf16 and
  Llama-3.3-70B at 141 GB cannot run at all; 32B at 65.5 GB fits an 80 GB card).
- **Provider choice is load-bearing, not a cost optimisation.** Only one provider's jobs
  reach `huggingface.co` (DNS, TCP and HTTPS all verified), so weights download in-job;
  another provider's jobs have **no DNS at all**, making its otherwise-available A100s
  unusable without staging weights offline. Egress is provider-specific and must not be
  generalised.
- **Cost of that choice:** the reachable provider supports only *legacy* storage, so every
  deploy passes `--storage=legacy`, there is **no persistent workspace**, and model weights
  re-download on every job.
- **Capacity is transient in both directions** and was the single most common cause of
  failed deploys (L40 returned `503 PROVIDER_UNAVAILABLE` on 2026-11-07 while A100 was
  fine; A100 returned `GPU_OUT_OF_STOCK` on 2026-11-09 while L40 was back). Availability
  should be checked before attributing a deploy failure to anything subtler.

### 1.5 Inference configuration
Offline batched generation via `vllm.LLM(...).chat(conversations, sampling_params, chat_template_kwargs)`,
one `SamplingParams` **per conversation** so each call carries its own seed.

| | Qwen3 thinking | Qwen3 non-thinking (control) |
|---|---|---|
| sizes | 4B / 8B / 14B | 4B / 8B / 14B |
| temperature | 0.6 | 0.6 |
| top_p | 0.95 | 0.95 |
| top_k / min_p | 20 / 0.0 | 20 / 0.0 |
| `max_tokens` | 3072 | 3072 |
| `max_model_len` | 5120 | 5120 |
| `gpu_memory_utilization` | 0.93 | 0.93 |
| `chat_template_kwargs` | `{enable_thinking: true}` | `{enable_thinking: false}` |

Points worth making explicit in the paper:

- **The Qwen3 sampling values are from the model card's thinking-mode recipe, not tuning.**
  Qwen warns that greedy or under-truncated sampling falls into endless repetition — which
  here would burn `max_tokens` and truncate the scratchpad — so they are correctness
  settings for that family. `top_k`/`min_p` are sent to vLLM **only when configured**,
  because vLLM's "disabled" sentinel for `top_k` has been both 0 and −1 across versions.
- **`max_tokens: 3072` was measured, not guessed.** A 100-call smoke per size, capped at
  3072, showed that a 3072 cap truncates 1.0 / 0.0 / 0.0% of replies for 4B/8B/14B, where
  2048 would have truncated 3.0 / 13.0 / 10.0%, past the 2% threshold `analyze.py` warns
  at. The smoke configs now cap at 4096, above the production cap, so a future smoke
  measures the real length distribution rather than its own ceiling.
- **`max_model_len: 5120` is also measured.** The longest context the grid can produce is a
  week-6 history (~370 tokens) plus the generation cap, ≈3440 even at the smoke's 3072.
  The 8192 it replaced was more than 2× what the experiment can use, which matters on a
  48 GB card: Qwen3-14B's 29.5 GB of weights leave ~14 GB for KV cache (vs ~42 GB on an
  80 GB card), so over-reserving context directly narrows the in-flight batch.
- **The thinking/non-thinking pair is the only cleanly attributable comparison.** Against
  any other model the thinking arm moves weights, `max_tokens` and sampling at once, so a
  shift in elasticity cannot be assigned to any one of them. The pair holds all three
  fixed and toggles only the chat template; a test asserts the two loaded configs differ
  in exactly `enable_thinking`. Both arms keep thinking-mode sampling so that sampling is not a second
  variable inside the contrast, at the cost of the control not being a fair standalone
  Qwen3 benchmark. It measures "does this model reason when invited", **not** "does
  reasoning capability change demand".

### 1.6 Resumability, and the failure mode worth reporting
Legacy storage keeps nothing between jobs, so resumption goes through the upload:
`run.sh --resume-from c3_resume/<name>`, staged from the previous `c3 pull`. An
output directory is resumable and extendable — re-running replays saved rows into each
session's history and makes only the missing calls — and it **refuses** if the config
differs in anything but designated plumbing keys, so two experiments can never mix in one
directory.

One methodological failure is worth a footnote because it shaped the data: **a reply
truncated mid-scratchpad must never re-enter the conversation history.** A reply cut off
inside `<think>` has no text after the tag, so a blanket "answer text, else raw" fallback
put the entire ~3070-token scratchpad into the context later weeks see — the opposite of
`keep_reasoning_in_history: false`. This killed the first Qwen3-4B job at turn 6 of 6: 32 of 5200
replies (0.6%) truncated, and the two sessions that truncated *twice* pushed their week-6
prompt to 5121 tokens against `max_model_len` 5120. Because **vLLM rejects an over-long
prompt for the entire batch**, two sessions out of 2000 destroyed a turn of 800 calls. The
fix restricts the raw fallback to replies with no scratchpad at all; a truncated turn now
contributes an empty message rather than a number the model never stated, and the
analysis excludes such conversations (§3).

### 1.7 Compute actually used (L40 @ £0.95/hr)
Durations are **start → finish** from the platform's job records (excluding queue wait).
Each figure includes weight download and engine init, which legacy storage forces on every
job: measured separately as 83 s / 99 s / 164 s for 4B / 8B / 14B.

| run | job | wall clock |
|---|---|---|
| Qwen3 smoke, 3 sizes × 100 calls | `job_1794236366413_9l3dx8` | 18 m 50 s |
| Qwen3-4B thinking (initial; failed at turn 6) | `job_1794239769015_2dtu5h` | 23 m 19 s |
| Qwen3-4B thinking (resumed, turn 6 only) | `job_1794271452660_yo79g3` | 5 m 18 s |
| Qwen3-8B thinking | `job_1794271956217_rmwqjj` | 1 h 07 m 48 s |
| Qwen3-14B thinking | `job_1794276642481_29h98g` | 1 h 45 m 38 s |
| Qwen3 non-thinking, all 3 sizes in one job | `job_1794314822658_7jkeoo` | **7 m 08 s** |

The non-thinking ladder finishing all three sizes in 7 minutes against the thinking arm's
~3 hours is itself a reportable quantity: it isolates the decode cost of the scratchpad,
since prompt, grid and sampling are otherwise identical.

---

## 2. Path B — hosted frontier models (OpenAI-compatible API)

### 2.1 Endpoint and client
Reached through **Harvard's HUIT API gateway**
(`https://go.apis.huit.harvard.edu/ais-openai-direct-comdev/v2/`), an OpenAI-compatible
proxy, via the official `openai` Python SDK with `base_url` overridden. The gateway expects
the credential in an **`api-key` header** rather than as a bearer token, so the backend
sends both (`api_key_env` → `api_key_header`). The same code path serves any
OpenAI-compatible endpoint, including a self-hosted `vllm serve`, which is why the
comparison is apples-to-apples.

**Concurrency and reliability.** Requests within a turn are issued by a
`ThreadPoolExecutor` with `max_concurrency: 16`, replies consumed as they complete
(`generate_stream`) and flushed to disk immediately. Per request: `timeout: 60 s`,
`max_retries: 5` with the SDK's exponential backoff on 429/5xx/timeouts. A call that
exhausts retries **yields an exception rather than aborting the batch** — the row is left
missing and picked up by a resumed run. Contrast with Path A, where the unit of failure is
the whole GPU batch.

### 2.2 Three hosted arms
The two reasoning arms are *different modes of the API*, not just different models, and
the paper should separate them; the direct arm is the no-reasoning baseline for both.

| | gpt-4o-mini (direct) | gpt-4o-mini (prompted CoT) | gpt-5-mini (reasoning model) |
|---|---|---|---|
| config | `gpt-4o-mini-direct.yaml` | `gpt-4o-mini-cot.yaml` | `gpt-5-mini-think-low.yaml` |
| API | Chat Completions | Chat Completions | **Responses** |
| `elicit_reasoning` | false | **true** | false |
| `keep_reasoning_in_history` | false | **true** | false |
| temperature / top_p | 1.0 / 1.0 (sent) | 1.0 / 1.0 (sent) | 1.0 / 1.0 (**not sent**) |
| seed | sent | sent | **none available** |
| token cap | `max_tokens: 16` | `max_tokens: 512` | `max_output_tokens: 1000` |
| `reasoning_effort` | — | — | `low` |
| `reasoning_summary` | — | — | `auto` |

**Chat Completions arm (gpt-4o-mini).** Reasoning is *prompted*: `elicit_reasoning: true`
swaps in a template asking for visible reasoning before a final `ANSWER: n` line. This is a
departure from the source paper and therefore effectively **another treatment arm**, not a
free observation — worth flagging rather than presenting as the same experiment.

**Responses API arm (gpt-5-mini).** Setting `model.reasoning_effort` switches API surface
entirely: the backend sends `max_output_tokens` and a `reasoning` block, and sends **no
temperature, top_p or seed**, because reasoning models fix sampling. Three consequences to
report:
1. **Those rows are not seed-reproducible** — they are saved with `seed: null`, and the
   backend *refuses* a temperature or top_p other than 1.0 so that no saved row can claim a
   setting that was never applied.
2. **The reasoning itself is hidden.** `reasoning_summary: auto` requests a readable
   summary, stored as `reasoning_summary` and **never** fed back into the conversation
   history. Summaries are not guaranteed: 974 of 6000 replies carried none.
3. **`max_output_tokens` includes the hidden reasoning**, so it must be ~1000, not the 16
   that suffices for a bare integer.

Calibration worth stating: **effort `minimal` produced zero reasoning tokens** on
gpt-5-mini and is therefore not a reasoning arm at all; `low` is the cheapest setting that
actually reasons.

### 2.3 Per-reply telemetry
Every hosted reply records `input_tokens`, `output_tokens`, `reasoning_tokens` and
`hit_token_limit`, and `run.py` prints run totals — so a smoke run prices a full one before
committing to it. `hit_token_limit` is read from `finish_reason == "length"` (Chat
Completions) or `status == "incomplete"` with `incomplete_details.reason ==
"max_output_tokens"` (Responses).

---

## 3. Measurement and analysis (common to both paths)

- **Storage.** `responses.jsonl`, one row per reply, flushed as it arrives, ordered by turn
  but in *completion order within a turn* — so key on `session_id` + `turn` and never assume
  adjacency. `transcripts.jsonl`, one line per session, holds both the messages the model
  saw and a per-week parsed `turns` list.
- **Quantity extraction is ordered, not "last integer wins."** Because cents prices carry
  no `$`, a reply like "32 ounces at 6 cents" holds two bare integers. Extraction prefers
  an `ANSWER:` line, then a number carrying the quantity unit, then a convertible unit
  (pounds → ounces, flagged `unit_mismatch`), then the last integer not followed by a price
  word.
- **Reasoning is stored apart from the decision.** `reasoning` collects `<think>`-style
  scratchpads (closed, unclosed, or closing-tag-only) plus any prose before `ANSWER:`;
  `answer_text` is the remainder and is what enters the history. Analysis flags:
  `truncated`, `quantity_from_reasoning` (salvaged from inside a scratchpad — low quality),
  `unit_mismatch`, `has_answer_line`.
- **Exclusions.** A reply whose quantity the model never stated is dropped before any fit:
  one cut off by the token limit, one whose number had to be read out of its unfinished
  reasoning, or one with no usable number at all. In a multi-turn chat the whole
  conversation is dropped, because every later week saw that non-answer in its history;
  a single-turn reply loses only itself (`analyze.drop_unstated`). This removes 54 of 6000
  gpt-5-mini replies (9 conversations) and, of the Qwen3 thinking arms, 144 / 846 / 123 for
  4B / 8B / 14B; every arm's `tests.txt` states its count. The judge reports apply the same
  exclusion, so strategy shares describe the replies the elasticities do.
- **Estimator.** Elasticity from a **Poisson GLM**, `log E[q] = a + ε·log P`, which handles
  `q = 0` without a `log(q+1)` fudge, with **standard errors clustered by `session_id`**
  because answers within one chat are not independent. The constant-price condition has no
  price variation and is excluded from the elasticity fits by design. Week 1 of a
  multi-turn chat is the single-turn question itself, so every multi-turn estimate, and the
  single- vs multi-turn interaction (H1), is also reported for weeks 2-6 only.
- **Path dependence (H2)** compares deflationary and inflationary quantities at identical
  prices with price fixed effects, and at each price with a Mann-Whitney test. Its effect
  size is reported as a win rate: the share of (deflationary, inflationary) pairs in which
  the deflationary conversation bought more (U divided by the number of pairs).
- **Week-by-week elasticity uses two non-interchangeable estimators.** Within a single week
  only the `random` trajectory varies price across sessions, so the cross-sectional
  `weekly_elasticity` uses `random` alone. `transition_elasticity` (within-chat, step
  *t−1* → *t*) is a two-period Poisson fixed-effects fit implemented as a binomial GLM on
  (q_t, q_{t−1}); for the monotone paths it reduces to
  `log(Σq_t / Σq_{t−1}) / Δlog P`, so week-to-week drift is folded in and the constant
  path's log change is printed beside it for comparison.
- **LLM-as-judge over the scratchpads** (`judge.py`) labels *why* a number was chosen, from
  a taxonomy read off real output: first from gpt-4o-mini, then revised after checking all
  five judged arms, where the judge could not reliably tell round numbers in ounces from
  round numbers in pounds, and "repeated last week" mixed a repeated quantity with a
  repeated dollar amount. Every arm was re-judged with the revised list on 2026-11-24. It
  runs as its own C3 job with
  **`NousResearch/Meta-Llama-3.1-8B-Instruct`** (an ungated mirror of
  `meta-llama/Llama-3.1-8B-Instruct`, chosen so no gated-model token need be uploaded),
  greedy at temperature 0, `max_model_len` 8192. Two design points make it reportable:
  - **It is falsifiable.** The judge extracts `spend_target_usd` as a *number*, and
    `verify()` recomputes `S·100/P` against the actual quantity (within 5%). The agreement
    rate is printed, and a low rate invalidates the strategy shares.
  - **`--limit N` samples by hash, not `head(N)`**, because `responses.jsonl` is
    turn-ordered and a head would be almost entirely week 1. The sample is chosen *before*
    already-judged rows are subtracted, so a given limit names the same rows on every pass
    and a larger limit nests the smaller one.

  Judge compute (start → finish): `job_1795560377378_cyfje7`, all five arms with the
  revised list in one job, 1 h 38 m on an L40 at a 900-token output cap. 17780 of 18000
  Qwen3 labels parsed (98.78%; 4B 99.87%, 8B 96.95%, 14B 99.52%), and every one of 8B's 183
  failures was a judgement cut off at the cap; gpt-5-mini parsed 5010 of 5013, gpt-4o-mini
  CoT 6000 of 6000. Verification (target × 100 / price within 5% of the quantity, over the
  replies the analysis keeps): gpt-5-mini 83.9%, gpt-4o-mini CoT 76.2%, Qwen3 4B / 8B / 14B
  99.2 / 93.4 / 95.5%. The first list's labels came from earlier jobs
  (`job_1794238207968_k3j77s`, `job_1794319890788_1meoxe`, `job_1794325159998_g537p5`,
  `job_1794327043214_ijuu2d`) and survive only in git history.

---

## 4. Reproducibility statement (suggested wording)

> All open-weight inference ran as single-GPU batch jobs (1 × NVIDIA L40, 48 GB) with vLLM
> 0.19.1 / PyTorch 2.10.0 on CUDA 12, pinned by the provider's CUDA 12.2 driver; the
> environment is specified by a committed `uv.lock`. Hosted models were accessed through an
> OpenAI-compatible gateway with the official SDK. Per-call seeds and random price orders
> are SHA-256 functions of session identity, so runs are resumable and extendable without
> perturbing collected trials; random trajectories are paired across personas. Every
> statistic and figure is regenerated from the replies (`scripts/reproduce.py analysis`):
> statistics to floating-point precision, figures up to pixel-level differences between
> matplotlib installations; the Qwen3 replies are too large for the repository and are
> archived separately. Regenerating the replies themselves is reproducible
> only in distribution: gpt-5-mini rows carry no seed, because the Responses API exposes
> none; gpt-4o-mini rows were seeded, but OpenAI treats seeds as best effort and does not
> guarantee identical outputs; Qwen3 rows were seeded in vLLM, which should reproduce them
> closely on the same vLLM version and GPU type but does not guarantee bit-identical
> outputs, since batch composition can change floating-point results.

### Limitations to carry into the paper
1. **Prompt anchoring dominates quantity levels.** With `(e.g., 0, 8, 16)` in the system
   prompt, 6 of 8 answers were exactly 8 or 16; removing it swung answers to 5–10,000. The
   anchor is now gone from both prompts, but **no reasoning run predates its removal**, so
   elasticities are more trustworthy than levels.
2. **No sense of scale.** Nothing tells the model how much rice a household eats, so
   quantities stay physically absurd (12,500 oz = 781 lb) even when within budget.
3. **The headline elasticities are a prompt artifact, not a behavioural finding** — the
   models compute `quantity = budget_share / price`, so ε = −1 is arithmetic. See
   `JUDGE_FINDINGS_qwen3.md` §2, where this is confirmed from the models' own reasoning at
   three sizes with 93.4–99.2% arithmetic agreement.
4. **Single judge, and a small one.** Llama-3.1-8B; the 70B alternative exceeds the
   single-card ceiling. Arithmetic claims are tightly constrained by `verify()`, but the
   strategy taxonomy is that judge's reading.
5. **gpt-5-mini reasoning is observed only through summaries**, which are both incomplete
   (974/6000 absent) and less faithful than raw scratchpads (83.9% vs 93.4–99.2%
   verification).
6. **The prompt states no inventory.** In multi-turn chats the model's only memory is its own
   earlier answers, as bare numbers; nothing says what it already has at home. The absence
   of stockpiling and pantry depletion may therefore reflect what the model was told as
   much as how it reasons.
