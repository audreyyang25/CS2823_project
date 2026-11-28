# CLAUDE.md

Guidance for Claude Code in this repository.

## What this is

A research experiment, not a product: an LLM role-plays a consumer with an income persona and
picks how many ounces of rice to buy at prices of 3-10 cents per ounce. The code fits demand
curves and price elasticities across single- vs. multi-turn elicitation, four price paths
(constant / inflationary / deflationary / random), two income personas, and nine model arms.
Prompts follow prompt 2 of Gui & Toubia (2023).

`prompts.py`, `trajectories.py` and the configs are scientific instruments: changing one
changes the experiment. Flag such changes rather than making them silently.

## Commands

```bash
pip install -e ".[analysis,dev]"
python scripts/reproduce.py check      # tests + a mock run end to end
python scripts/reproduce.py analysis   # rebuild every result and figure from committed data
```

README.md covers rerunning the models (OpenAI and C3). Figures are PNG only; never write PDFs.

## Layout and naming

`configs/<name>.yaml` produces `results/<name>/`, named `<model>-<size>-<mode>` with mode
`direct`, `cot` or `think`. `results/runs.yaml` lists every run (label, reasoning mode, role,
C3 jobs) in the order the paper's figures use; `demand_sim/analysis/runs.py` reads it, and a test
checks each run's saved `config.yaml` against its config. Shakeouts live in `configs/smoke/`
and write to the ignored `results/smoke/`, so they can never resume into a real run.
Inside a run folder the run itself (`config.yaml`, `responses.jsonl`, `transcripts.jsonl`)
sits at the top and derived outputs go in `demand/`, `elasticity/`, `reasoning/` and
`judge/`; always get a path from `demand_sim.layout.output()`, never spell it out.
Configs inherit through `extends:` from `configs/base/`; `python -m demand_sim.experiment.config <file>`
prints one fully resolved. `configs/README.md` explains each arm's settings.

The Qwen3 runs' `responses.jsonl` are not committed (too large); they are on Zenodo
(doi:10.5281/zenodo.24597711) and `scripts/raw_replies.py fetch` restores them. Without
them, `analyze.load` rebuilds the thinking arms from `reasoning.csv` after checking it holds
every reply, but the `-direct` arms (and figures that read every arm's replies, such as
`spend_vs_price`) need the fetch first.

## How a run works

**`run.py` advances every session in lockstep by turn.** At turn *t* each active session
gets its next message and all of them go to the backend as one batch, so multi-turn
histories build up while each turn still batches fully on the GPU.

- `responses.jsonl` gets one row per reply as it arrives, in completion order within a turn.
  Key on `session_id` + `turn`; never assume adjacency.
- **An output folder is resumable.** Rerunning into it replays saved rows into each history
  and makes only the missing calls; a larger `--n-trials` adds trials. It refuses a config
  that differs in anything but `PLUMBING_KEYS`, so two experiments never mix in one folder.
- **Seeds and shuffles are keyed on session identity** (`stable_int`), never grid position,
  so resuming or extending leaves existing trials bit-identical. Keep it that way.
- **Random paths are paired across personas** (`paired_random`): `mt-random-low-k` and
  `mt-random-high-k` see the same price order.
- **Single-turn enumerates price levels, not paths**: an isolated question has no path.
  The paths share the same six prices, which is what lets path dependence compare
  quantities at identical prices.

**Backends** (`backends.py`) share `generate(conversations, seeds)`: `vllm` (offline batch,
what runs on C3), `openai` (any compatible endpoint), and `mock`. The mock is the test
oracle: a constant-elasticity consumer with ε = −2 (low income) and −0.5 (high income), so
analysis changes must still recover those. A mock run sets `model.name` to `"mock"`.

**Reply parsing** (`prompts.py:parse_response`). Prices are bare cents, so "32 ounces at 6
cents" holds two integers. Extraction prefers an `ANSWER:` line, then a number with the
quantity unit, then a convertible unit (pounds, flagged `unit_mismatch`), then the last
integer no price word follows. Never reduce this to "last integer wins". Reasoning
(`<think>` blocks, or prose before `ANSWER:`) goes to `reasoning`; only `answer_text`
goes back into the history.

**A reply cut off mid-reasoning must never reach the history.** It has no answer text, and
an old `answer_text or raw` fallback once put a whole ~3000-token scratchpad into later
weeks' context. That pushed one prompt past `max_model_len`, and vLLM rejects an
over-long prompt for the entire batch, so one session cost a turn of 800 calls. Such turns
now contribute an empty message, and `analyze.drop_unstated` removes every reply without a
stated quantity (cut off, salvaged from reasoning, or unparsed): the row in single-turn, the
whole session in multi-turn, from every fit and every judge report.

## Reasoning modes

- **Prompted** (`elicit_reasoning: true`): a different prompt asking for reasoning before
  `ANSWER: n`, so a separate treatment. It needs `keep_reasoning_in_history: true`; without
  it gpt-4o-mini copied the bare answers in its history and stopped reasoning by week 3.
- **Reasoning API models** (`model.reasoning_effort`): the openai backend switches to the
  Responses API. `max_tokens` includes hidden reasoning; temperature, top_p and seed are not
  sent (rows have `seed: null`), and the backend refuses non-default values rather than
  record settings that were not applied. `reasoning_summary` is saved, never put back into
  the history.
- **Native `<think>`** (Qwen3, `chat_template_kwargs: {enable_thinking: ...}`): the prompt
  stays byte-identical, so thinking vs. direct is a one-variable contrast (a test enforces
  it). `top_k` and `min_p` are sent to vLLM only when set, because vLLM's "disabled" value
  has changed across versions. With thinking off, `reasoning_chars` must be 0 on every row.

## Analysis

`analyze.py` fits `log E[q] = a + ε log P` as a Poisson GLM (handles `q = 0`) with standard
errors clustered by session. Week-by-week elasticity has two estimators that are not
interchangeable: `weekly_elasticity` compares sessions within a week and uses only the random
path, the only one whose price varies across sessions; `transition_elasticity` is a
within-chat fit from week t−1 to t. Lags join on `turn - 1`, never a shift, because excluded
rows leave gaps. Check the parse rate and exclusion count `analyze` prints before reading
any result.

`judge.py` labels each reply's reasoning with an LLM (Llama-3.1-8B-Instruct on C3) and
extracts the dollar target the model says it spends, so `verify()` can check that
target × 100 / price equals the quantity bought. That check is what makes the labels
falsifiable; `judge_report.txt` prints its agreement rate. `--limit N` samples by hash, not
`head(N)`, because replies are ordered by turn. A C3 judge job reads its input from
`c3_judge/<run>/`, since `.c3ignore` keeps `results/` out of the upload.

## Figure style

Every figure follows one color, marker and order scheme, set on 2026-11-22: the legend is
the docstring of `analysis/style.py`, and arms are listed in `results/runs.yaml` order (a
test enforces the rule). Take colors from the named maps in `style.py`, never by list
position, and check a new color for color-blind readers before adding it: the palette is
nearly full. Figure files are named for what they show, with no `fig_` prefix
(`persona.png`, not `fig_persona.png`); the functions that draw them keep `fig_`.

Every figure has been regenerated in this style (2026-11-24). `STRATEGY_COLORS` is an indigo
ramp with `budget_division` darkest; keep it that way if the strategy labels change again.

The judge undercounts `repeat_prior_spend`: it files most held spends under
`budget_division`, so `fig_mechanism` merges the two, and how often a model keeps last
week's dollars is counted exactly by `analyze.spend_anchor` (`elasticity/spend_anchor.txt`),
never taken from the judge's share.

## C3

C3 facts (`run.sh`, `c3env/`, `.c3`, the vLLM pin, deploy and resume) are in the `c3` skill,
`.claude/skills/c3/SKILL.md`; load it before any C3 work. They come from paid probes and are
not in C3's docs, so don't simplify any of it without probing again.

## What the results show, and open problems

Most demand curves are arithmetic: the model picks a dollar amount for rice and divides it by
the price, which forces ε = −1. Elicitation decides whether that amount stays fixed, and the
persona rescales it without changing the elasticity. Problems seen in real output, unsolved:

- **Example answers anchor levels.** `(e.g., 0, 8, 16)` in the prompt made 6 of 8 answers
  exactly 8 or 16; it was removed from every prompt before any reported run.
- **No sense of scale.** Nothing says how much rice a household eats, so quantities can be
  absurd (hundreds of pounds a week). Selling rice in fixed-size bags is the untried fix.
- **The budget decides the elasticity.** A budget that binds on rice alone forces ε = −1, so
  the persona says it covers all groceries; one that never binds flattens demand, so the
  high-income food share is 0.12 (Engel's law). `budget_period` must match the weekly turns.
