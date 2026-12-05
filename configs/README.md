# Configs

One file per model arm. `configs/<name>.yaml` writes `results/<name>/`, and
`results/runs.yaml` lists every run with a test checking it against its config.
Names read `<model>-<size>-<mode>`, where mode is `direct` (no reasoning), `cot`
(prompted to reason) or `think` (reasons natively).

| Config | Model | Reasoning |
|---|---|---|
| `gpt-5-mini-think-low` | gpt-5-mini (lead) | native, hidden; effort `low` |
| `gpt-4o-mini-cot` | gpt-4o-mini | prompted, visible |
| `gpt-4o-mini-direct` | gpt-4o-mini | none |
| `qwen3-{4b,8b,14b}-think` | Qwen3 | native, visible `<think>` |
| `qwen3-{4b,8b,14b}-direct` | Qwen3 | thinking switched off |

Every arm shares the experiment itself: the Gui & Toubia prompt (except `cot`), rice
in ounces at 3-10 cents per ounce, two income personas, four price paths over six
weeks, single- and multi-turn, 100 trials (6000 calls per arm). Tests check that the
grid is identical across arms and that each family differs only where it should.

Configs inherit with `extends:`: `base/experiment.yaml` holds the shared experiment,
`base/openai.yaml` and `base/qwen3.yaml` add each family's model settings, and an arm lists
only what is its own. Nested blocks such as `model:` merge; lists are replaced. To see
everything an arm runs with:

    python -m demand_sim.experiment.config configs/qwen3-8b-think.yaml

`smoke/` holds cheap shakeouts, each extending the arm it tests; they write to
`results/smoke/`, which is not committed.

`products/` is the product sweep for the paper's appendix, which shows why rice is the
test good (see "The product sweep" below). It writes to `results/products/`, outside
`runs.yaml`.

A `null` in an override removes the inherited key, which is how a product drops rice's
pounds-to-ounces conversion.

## Why the settings are what they are

**gpt-5-mini.** Effort `minimal` used no reasoning tokens at all on a probe
(2026-11-05), so `low` is the cheapest setting that reasons. `max_tokens` counts the
hidden reasoning; `low` used about 200 per call.

**gpt-4o-mini, CoT.** `keep_reasoning_in_history` is on because with it off the model
saw only bare `ANSWER: n` lines from earlier weeks, copied them, and stopped reasoning
from week 3 (27 of 60 smoke replies reasoned, against 60 of 60 with it on). Its
multi-turn history therefore carries reasoning that no other arm's does.

**Qwen3, thinking.** Thinking is one chat-template switch, so the prompt is
byte-identical to the other arms and `elicit_reasoning` stays off, like gpt-5-mini.
Sampling follows Qwen3's thinking-mode recipe (temperature 0.6, top_p 0.95, top_k 20,
min_p 0); the model card warns that greedier sampling loops until it hits
`max_tokens`. `max_tokens: 3072` comes from the smoke runs (job
`job_1794236366413_9l3dx8`, 100 calls per size):

| Truncated at cap | 2048 | 2560 | 3072 |
|---|---|---|---|
| Qwen3-4B | 3% | 3% | 1% |
| Qwen3-8B | 13% | 4% | 0% |
| Qwen3-14B | 10% | 0% | 0% |

`max_model_len: 5120` covers a week-6 history (~370 tokens) plus the cap; a larger
value only reserves KV cache a 48 GB L40 cannot spare for the 14B. Sizes 4B/8B/14B are
the newest Qwen generation that ships all three.

**Qwen3, direct.** The control for the thinking arm: same weights, prompt, sampling
and `max_tokens`, with only `enable_thinking` changed, so the comparison has one
variable. It keeps the thinking-mode sampling on purpose, so it is not Qwen's
recommended non-thinking setup. With thinking off the template pre-closes an empty
`<think></think>` in the prompt, so `reasoning_chars` must be 0 on every row; anything
else means the switch did not take effect. Both modes are things the model was trained
to do, so the pair measures whether it reasons when invited, not whether reasoning
ability changes demand.

**Smoke runs.** The Qwen3 shakeouts cap `max_tokens` above the full run's so the
lengths they measure are real rather than the cap, and run five weeks so a collapse
in reasoning by turn would show. The gpt-4o-mini one checks the gateway key and that
replies parse.

## The product sweep

We first chose rice by trying other products in chat interfaces, and those chats
weren't saved. `products/` re-runs that comparison systematically: `qwen3-8b-direct`,
single-turn, 50 trials, so 600 calls per product. Only the product changes. A test
checks that each config differs from `qwen3-8b-direct` only in the product, its units
and wording, the price grid, the budget wording (below) and the grid size. Twelve
products are grouped by why each was expected to make a worse test good than rice:

| Group | Products | Unit |
|---|---|---|
| divisible staple | rice (control), dried beans, flour, potatoes | oz; lb |
| perishable | strawberries, apples, milk | lb; gallon |
| necessity | eggs, toilet paper, gasoline | dozen; roll; gallon |
| discrete, pricey | scented candles, Labubu blind boxes | each |

**Prices.** Each grid is the product's reference price (a rough 2025-26 US shelf price,
in the config's first line) times the rice grid's ratios, 3, 4, 5, 6, 8 and 10 over 6.
A test enforces this, so elasticities compare across products. Prices are in dollars
("3.3 dollars per gallon"), except rice, which keeps its cents.

**Budget.** For gasoline, candles and Labubu, `base/products-nongrocery.yaml` sets
`budget_scope: household spending` (the prompt says the budget must cover "ALL of your
household spending" instead of "groceries"). Because a grocery-sized budget would not
cover those products, it also raises the budget to the share of income a household
spends at all, roughly as in the BLS Consumer Expenditure Survey: 1.0 at low income
($231 a week) and 0.55 at high ($2,115). Every other product, and every main run, keeps
the grocery wording and budget unchanged.

**What decides the appendix** (in `results/figures/products.csv`, settled before the
run): parse rate and unit mismatches (does the model answer in the unit asked), the share
of answers of 0-2 and the number of distinct answers (is the quantity fine-grained
enough for a curve), and the median amount and spend at the reference price (is it
plausible for a household's week). The elasticity is reported, but it is the result, not
a selection criterion.
