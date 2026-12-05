# LLM consumer demand curves

An LLM role-plays a consumer with an income persona and decides how much rice to buy,
in ounces, at prices of 3-10 cents per ounce. From its answers we fit demand curves and
price elasticities, and ask how they depend on:

- **Setup:** single-turn (each price in a fresh chat) vs. multi-turn (one chat over six weeks)
- **Price path:** constant, inflationary, deflationary, or random
- **Persona:** low vs. high income
- **Model and reasoning:** gpt-5-mini (the lead arm), gpt-4o-mini with and without prompted
  reasoning, and Qwen3-4B/8B/14B with thinking on and off

Prompts follow prompt 2 of Gui & Toubia (2023); see `src/demand_sim/experiment/prompts.py`. The arms
are described in `configs/README.md`, the method in `docs/METHODS.md`, and the findings from
reading the models' reasoning in `docs/findings/`.

## Layout

```
configs/                  one YAML per model arm; configs/<name>.yaml writes results/<name>/
  base/                   settings the arms share, inherited via `extends:`
  smoke/                  cheap shakeouts, run before a full arm
  products/               the product sweep (appendix): why rice; writes results/products/
src/demand_sim/
  experiment/             config, prompts, price paths, model backends, run the grid
  analysis/               analyze a run; every cross-run figure; the run list and plot style
  judging/                the LLM judge over the reasoning, and its report
scripts/                  reproduce.py: check the pipeline, rebuild every result
results/
  runs.yaml               every run: model, role, C3 job (checked against configs by a test)
  <name>/                 one run: replies, analysis outputs, judge labels
  products/<product>/     the product sweep, one run per product
  figures/                cross-run and paper figures (see figures/README.md)
docs/                     METHODS.md and findings
run.sh, judge.sh, .c3     C3 GPU job entry points and job config
c3env/                    the environment C3 builds for those jobs (vLLM)
```

## Setup

```bash
pip install -e ".[analysis,dev]"      # add ,openai to rerun the OpenAI arms
```

## Reproducing the results

There are three levels. The first two need no model calls and cost nothing.

**1. Check the pipeline** (about a minute). Runs the tests, then the full experiment
against a synthetic consumer with known elasticities (−2 low income, −0.5 high income), and
analyzes it:

```bash
python scripts/reproduce.py check
```

**2. Rebuild every result from the committed replies** (a few minutes). Reruns the
analysis of every run, the judge reports, and every figure, then lists any file under
`results/` that no longer matches the committed version (ideally none):

```bash
python scripts/reproduce.py analysis
```

The committed results were made with Python 3.11, pandas 3.1.0, numpy 2.4.6, scipy
1.17.1, statsmodels 0.15.0 and matplotlib 3.11.2. Other versions should give the same
statistics, but figures may differ by a few pixels, which `git status` will show.

The Qwen3 runs' raw replies (`responses.jsonl`, `transcripts.jsonl`; ~320 MB) are too
large to commit and are archived on Zenodo
([doi:10.5281/zenodo.24597711](https://doi.org/10.5281/zenodo.24597711)). Without them the thinking arms are still
rebuilt from `reasoning.csv`, which holds every reply, but the no-thinking arms
(`qwen3-*-direct`) and `figures/spend_vs_price.png` are skipped and their committed
outputs kept. To rebuild those too, fetch the replies first (checked against SHA-256):

```bash
python scripts/raw_replies.py fetch
```

**3. Rerun the experiments** (costs money; see below).

## Rerunning the experiments

A run is resumable: rerunning the same command into the same folder makes only the
missing calls, and a different config into an existing folder is refused. Run the smoke
config first; it prints token totals, so you can price the full run before paying for it.

### OpenAI arms (Harvard HUIT gateway)

The key goes in `OPENAI_API_KEY`. In PowerShell, from `.env.local`:

```powershell
Get-Content .env.local | Where-Object { $_ -match '^OPENAI_API_KEY=' } |
  ForEach-Object { $env:OPENAI_API_KEY = ($_ -split '=', 2)[1].Trim() }
```

Then, for each of `gpt-5-mini-think-low`, `gpt-4o-mini-cot` and `gpt-4o-mini-direct`:

```bash
python -m demand_sim.experiment.run --config configs/smoke/gpt-4o-mini-direct.yaml --out results/smoke/gpt-4o-mini-direct
python -m demand_sim.experiment.run --config configs/gpt-5-mini-think-low.yaml --out results/gpt-5-mini-think-low
python -m demand_sim.analysis.analyze results/gpt-5-mini-think-low
```

### Qwen3 arms (vLLM on a C3 GPU)

C3 runs batch jobs, not an API: `run.sh` loads each model with vLLM inside the job.
Read `.claude/skills/c3/SKILL.md` before deploying; it records C3 behaviour that is not in
its docs.

1. In `run.sh`, set `ACTIVE_CONFIGS` to the configs for this job. C3 cannot pass
   environment variables into a job, so this edit is the only way to choose. A thinking
   arm takes one job per size (4B ~30 min, 8B ~70 min, 14B ~105 min on an L40). The three
   `-direct` arms fit one job (~7 min).
2. Deploy and download: `c3 deploy -f --storage=legacy`, then `c3 pull <job-id>`.
3. Copy `<job-id>/artifacts/<name>/` to `results/<name>/`, then
   `python -m demand_sim.analysis.analyze results/<name>`.

If a job stops partway, copy its pulled folder to `c3_resume/<name>/` and deploy again; the
job makes only the missing calls. Delete `c3_resume/` afterwards: a folder left there makes
the next job of that config resume from it.

### The product sweep (appendix)

Qwen3-8B with thinking off, asked about 12 products instead of rice, single-turn
(`configs/README.md`, "The product sweep"). It is one C3 job, about an hour. Run the
smoke configs first. In `run.sh`, `ACTIVE_CONFIGS` selects them, and the full sweep is
the commented line below it. Copy each pulled `<job-id>/artifacts/products/<product>/`
to `results/products/<product>/`, then:

```bash
for d in results/products/*/; do python -m demand_sim.analysis.analyze "$d"; done
python -m demand_sim.analysis.figures      # products.png and products.csv
```

### The judge (LLM reading the reasoning)

`judge.py` labels each reply's reasoning with Llama-3.1-8B-Instruct on C3. Stage the run
(`.c3ignore` keeps `results/` out of the upload), point `.c3` at `judge.sh`, and set
`ACTIVE_RUN` in `judge.sh`:

```bash
python scripts/stage_judge.py <name> ...   # rebuilds Qwen3 inputs from reasoning.csv
c3 deploy -f --storage=legacy              # with `script: judge.sh` in .c3
c3 pull <job-id>                           # then copy judgements.jsonl into results/<name>/judge/
python -m demand_sim.judging.judge_report results/<name>
```

Delete `c3_judge/` once the pass is pulled; a test fails if it is ever committed.

## Outputs of one run (`results/<name>/`)

The run itself sits at the top; everything derived from it is grouped by topic
(`src/demand_sim/layout.py` holds the map, and new runs follow it automatically).

```
config.yaml           the settings the run used, as resolved at the time
responses.jsonl       one row per reply: price, parsed quantity, reasoning, the raw reply,
                      parse flags, token counts (key on session_id + turn; not committed
                      for the Qwen3 runs)
transcripts.jsonl     one line per conversation: exactly the messages the model saw
demand/               what was bought
  summary.csv           mean, spread and count per condition x persona x price; parse rate
  demand_curves*.png    demand curves: raw, minus the constant-path level, ratio to it;
                        shared or own y-axis per persona
elasticity/           how purchases respond to price
  elasticities.csv      eps per condition x persona, all weeks and weeks 2-6
  arc_elasticities.csv  eps between adjacent prices
  tests.txt             single vs multi-turn (H1), path premium and win rates (H2),
                        drift at a constant price, persona difference (H3)
  first_exposure.txt    week 1 only: quantities and elasticity by starting price
  weekly_elasticity.*   eps for each week, random path
  transition_elasticity.*   eps for each week-to-week step
  elasticity_dynamics.txt   tests on the weekly numbers (equal weeks, trend, last week's price)
reasoning/            runs whose replies carry reasoning
  reasoning.csv         every reply with its reasoning text
  reasoning_quality.csv share with reasoning, its length, how often it was cut off
judge/                the LLM judge's reading of the reasoning
  judgements.jsonl      one label per reply (judgements.csv: the same as a table)
  judge_report.txt      strategy shares and how often the stated budget explains the quantity
```

## How the analysis works

- **Elasticity** comes from a Poisson GLM, `log E[q] = a + ε log P`, which handles `q = 0`.
  Standard errors are clustered by conversation, since answers within one chat are not
  independent.
- **Replies without a stated quantity are excluded.** A reply cut off while reasoning,
  whose number had to be read out of its unfinished reasoning, or with no usable number at
  all is dropped. In a multi-turn chat its whole conversation is dropped, because every
  later week saw that non-answer (`analyze.drop_unstated`); each run's `tests.txt` states
  how many replies this removed.
- **Week 1 is a single-turn question,** so every multi-turn estimate is also reported for
  weeks 2-6 only, the clean comparison with single-turn.
- **The price paths share the same six prices**, so path dependence compares quantities at
  identical prices. The random path breaks the link between price and week, and the
  constant path measures drift over the weeks.
- **Single-turn has no history**, so it asks each distinct price `n_trials` times per
  persona rather than once per path.
- **Reasoning is stored apart from the decision.** Only the answer goes back into the
  conversation, so later weeks see the same kind of history whether or not the model
  reasoned (except `gpt-4o-mini-cot`; see `configs/README.md`).
