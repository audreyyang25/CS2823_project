"""LLM-as-judge over a run's chain of thought: *why* did the consumer pick that number?

`analyze.py` measures what the quantities do; this measures the stated reason behind
each one. It reads a finished run directory, sends each scratchpad to a judge model
and writes one structured label per reply.

The point is the mechanism behind an apparently arbitrary quantity. Hand-reading the
gpt-4o-mini run found three distinct routes to a number that looks random:

  "If I aim to spend around $10 on rice, at 4 cents per ounce ... 250 ounces"
      -> a SELF-INVENTED dollar target, divided by price. The target is the arbitrary
         part, and because it barely moves with price it forces elasticity to -1.
  "A common purchase might be around 10 pounds (or 160 ounces)"
      -> a round number in a DIFFERENT unit, converted. 160 oz looks arbitrary; 10 lb
         does not. This alone explains much of the odd-looking quantity distribution.
  "I've been consistently buying 120 ounces in the previous weeks"
      -> an anchor on its own earlier answer, which is path dependence, not a price
         response.

So the judge extracts `spend_target_usd` as a NUMBER rather than only labelling a
strategy. That makes its central claim arithmetically checkable: if the judge says the
model aimed at $10 and the reply bought 250 oz at 4 c/oz, then 10 * 100 / 4 == 250
confirms it. `verify()` does that check for every row, and `judge_report.txt` reports
the agreement rate. A judge that cannot survive that check should not be believed, and
an LLM grading free text is otherwise unfalsifiable.

Usage:
    python -m demand_sim.judging.judge results/gpt-4o-mini-cot \\
        --model meta-llama/Llama-3.1-8B-Instruct --backend vllm

Judging is resumable: rows already in judgements.jsonl are skipped, and each label is
flushed as it arrives, so an interrupted pass loses only the calls in flight.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import replace
from pathlib import Path

from ..experiment.backends import Backend, as_reply, make_backend
from ..experiment.config import ExperimentConfig, ModelConfig
from ..experiment.run import stable_int
from ..layout import output

# The strategy taxonomy, read off real scratchpads rather than invented. First drawn
# from gpt-4o-mini-cot; revised after checking all five judged arms, where the judge
# could not tell round numbers in ounces from round numbers in pounds (now one label,
# with the unit in `quantity_in_other_unit`), and "repeated last week" mixed repeating
# the quantity with repeating the dollar amount (now two labels). `arbitrary` is the
# residual: a high rate there would mean the list is missing a strategy.
STRATEGIES = {
    "budget_division": "chose a new dollar amount to spend this week and divided it by "
                       "the price",
    "repeat_prior_spend": "kept the dollar amount it spent in an earlier week and "
                          "recomputed the quantity at this week's price",
    "repeat_prior_quantity": "bought the same quantity as in an earlier week, or nudged it "
                             "slightly",
    "round_number": "chose a round amount (e.g. 100 or 500 ounces, 10 pounds, 2 bags), "
                    "converting it to ounces if it was in another unit",
    "stockpiling": "bought extra specifically because the price was low",
    "household_need": "reasoned from how much the household actually eats",
    "shelf_life": "reasoned about storage, spoilage or how long it keeps",
    "price_comparison": "compared this price to an earlier week's price",
    "arbitrary": "stated a number with no derivation or justification at all",
}

# Fields the judge must return. Kept flat and small: a long schema makes an 8B model
# drop keys, and every field here is either aggregated or used by verify().
SCHEMA = {
    "strategies": "list of one or more keys from the strategy list",
    "primary_strategy": "the single strategy that actually produced the number",
    "spend_target_usd": "the dollar amount it decided to spend, as a number, or null",
    "spend_target_justified": "true if it said WHERE that dollar amount came from",
    "quantity_in_other_unit": "the round number in another unit, e.g. 10 for '10 pounds', or null",
    "cites_prior_week": "true if it referred to an earlier week's price or quantity",
    "shows_arithmetic": "true if it performed a visible calculation",
    "mentions_budget": "true if it referred to its grocery budget or income",
    "rationale": "one short sentence: why this number, in your own words",
}

JUDGE_SYSTEM = """You are a careful research assistant coding the reasoning of a \
simulated grocery shopper. You will be shown the shopper's private reasoning for one \
weekly purchase decision, plus the price it faced and the quantity it chose.

Your job is to explain WHY that specific number was chosen, using only the reasoning \
text. Do not judge whether the decision was wise and do not invent motives that are \
not stated.

Strategy labels:
{strategies}

Return ONLY a JSON object, no prose and no code fence, with exactly these keys:
{schema}

Rules:
- `spend_target_usd` is the key field. If the reasoning names a dollar amount it \
intends to spend on this product ("about $10 on rice"), put that number here. If it \
names none, use null. Do not compute it yourself from the quantity.
- `quantity_in_other_unit`: if it reasoned in pounds, bags or similar and converted, \
put that number here. Otherwise null.
- `primary_strategy` must be one of the labels above, and must also appear in \
`strategies`.
- Use `arbitrary` when a number appears with no derivation.
"""

JUDGE_USER = """Price this week: {price} {price_phrase}
Quantity chosen: {quantity} {quantity_unit}{prev}

Shopper's reasoning:
\"\"\"
{reasoning}
\"\"\"

JSON:"""


def reasoning_text(row: dict) -> str:
    """The text to judge: prompted scratchpad first, else a reasoning-model summary.

    A run has one or the other, never both: `elicit_reasoning` fills `reasoning`, while
    a Responses-API reasoning model hides its thinking and fills `reasoning_summary`
    (see `docs/METHODS.md` §2.2). Judging whichever is present lets one command cover both arms.
    """
    return (row.get("reasoning") or row.get("reasoning_summary") or "").strip()


def build_prompt(row: dict, cfg: dict) -> list[dict[str, str]]:
    units = cfg.get("units") or {}
    prev = ""
    if row.get("prev_price") is not None:
        prev = f"\nPrice last week: {row['prev_price']} {units.get('price_phrase', '')}"
    system = JUDGE_SYSTEM.format(
        strategies="\n".join(f"- {k}: {v}" for k, v in STRATEGIES.items()),
        schema="\n".join(f'- "{k}": {v}' for k, v in SCHEMA.items()),
    )
    user = JUDGE_USER.format(
        price=row["price"],
        price_phrase=units.get("price_phrase", "per unit"),
        quantity=row["quantity"],
        quantity_unit=units.get("quantity_unit", "units"),
        prev=prev,
        reasoning=reasoning_text(row),
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_judgement(text: str) -> tuple[dict, bool]:
    """Extract the JSON object from a judge reply, tolerantly.

    Small instruct models wrap JSON in prose or a ```json fence however firmly they are
    told not to, so the first balanced-looking object wins. Returns (fields, ok) and
    never raises: an unparseable judgement is recorded with judge_parse_ok=False and
    excluded from the aggregates rather than aborting a 6000-row pass.
    """
    match = _JSON_RE.search(text)
    if not match:
        return {}, False
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}, False
    if not isinstance(obj, dict):
        return {}, False

    out: dict = {}
    strategies = obj.get("strategies") or []
    if isinstance(strategies, str):
        strategies = [strategies]
    out["strategies"] = [s for s in strategies if s in STRATEGIES]
    primary = obj.get("primary_strategy")
    out["primary_strategy"] = primary if primary in STRATEGIES else None
    # A primary label that the model left out of `strategies` is still the one that
    # produced the number, so keep the lists consistent rather than dropping it.
    if out["primary_strategy"] and out["primary_strategy"] not in out["strategies"]:
        out["strategies"].append(out["primary_strategy"])

    for key in ("spend_target_usd", "quantity_in_other_unit"):
        val = obj.get(key)
        out[key] = float(val) if isinstance(val, (int, float)) else None
    for key in ("spend_target_justified", "cites_prior_week", "shows_arithmetic",
                "mentions_budget"):
        out[key] = bool(obj.get(key))
    out["rationale"] = str(obj.get("rationale") or "")[:400]
    return out, out["primary_strategy"] is not None


def verify(row: dict, judged: dict) -> dict:
    """Check the judge's `spend_target_usd` against the arithmetic it implies.

    Prices are CENTS per unit, so a $S target at price P buys S * 100 / P units. If
    that lands within 5% of what the reply actually bought, the judge's account of the
    decision is confirmed by the numbers instead of merely asserted. `None` means the
    judge reported no target, which is not a failure -- only `False` is.
    """
    target, price, quantity = judged.get("spend_target_usd"), row.get("price"), row.get("quantity")
    if not target or not price or not quantity:
        return {"implied_quantity": None, "spend_target_explains_quantity": None}
    implied = target * 100.0 / price
    return {
        "implied_quantity": round(implied, 1),
        "spend_target_explains_quantity": abs(implied - quantity) <= 0.05 * quantity,
    }


class MockJudge(Backend):
    """Deterministic stand-in judge, so the pipeline and verify() are testable with no GPU.

    Not a stub: it reads a dollar figure out of the text with a regex and reports it, so
    a correct verify() must confirm the rows where that figure really does explain the
    quantity. Mirrors MockBackend's role as the test oracle.
    """

    _DOLLARS = re.compile(r"\$\s*(\d+(?:\.\d+)?)")
    _OTHER_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:pounds?|lbs?|bags?)", re.IGNORECASE)

    def generate(self, conversations, seeds):
        replies = []
        for messages, _ in zip(conversations, seeds):
            text = messages[-1]["content"]
            dollars = self._DOLLARS.findall(text)
            other = self._OTHER_UNIT.findall(text)
            if dollars:
                strategy, target = "budget_division", float(dollars[-1])
            elif other:
                strategy, target = "round_number", None
            else:
                strategy, target = "arbitrary", None
            replies.append(json.dumps({
                "strategies": [strategy],
                "primary_strategy": strategy,
                "spend_target_usd": target,
                "spend_target_justified": False,
                "quantity_in_other_unit": float(other[-1]) if other else None,
                "cites_prior_week": "last week" in text.lower(),
                "shows_arithmetic": bool(dollars),
                "mentions_budget": "budget" in text.lower(),
                "rationale": f"mock: {strategy}",
            }))
        return replies


def make_judge(model: ModelConfig) -> Backend:
    """A backend for the judge model, reusing the experiment's backend implementations.

    The backends take an ExperimentConfig but only read `.model` (and, for the mock,
    the units), so a shell config carrying the judge's ModelConfig is enough. Reusing
    them means the judge inherits vLLM batching, the OpenAI retry/concurrency handling
    and the reasoning-model paths for free rather than duplicating any of it.
    """
    if model.backend == "mock":
        return MockJudge()
    return make_backend(replace(ExperimentConfig(), model=model))


def judge_run(
    run_dir: Path,
    model: ModelConfig,
    limit: int | None = None,
    out_name: str = "judgements.jsonl",
) -> Path:
    cfg = {}
    cfg_path = run_dir / "config.yaml"
    if cfg_path.exists():
        import yaml

        cfg = yaml.safe_load(cfg_path.read_text()) or {}

    rows = [json.loads(line) for line in (run_dir / "responses.jsonl").open()]
    # Only rows that HAVE reasoning and a parsed quantity can be judged: the question is
    # why a given number was chosen, which needs both the number and the stated reason.
    todo = [r for r in rows if reasoning_text(r) and r.get("quantity") is not None]
    skipped = len(rows) - len(todo)

    out_path = output(run_dir, "judgements.jsonl", make=True).with_name(out_name)
    done: set[tuple] = set()
    if out_path.exists():
        for line in out_path.open():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:  # a line cut off mid-write by an interruption
                continue
            done.add((rec["session_id"], rec["turn"]))
    if limit is not None:
        # A hash-ordered sample, not the first N: replies are ordered by turn, so a
        # head would be almost all week 1. Chosen before removing rows already judged,
        # so `--limit N` names the same rows on every pass and a resumed pass finishes.
        todo.sort(key=lambda r: stable_int("judge-sample", r["session_id"], r["turn"]))
        todo = todo[:limit]
    todo = [r for r in todo if (r["session_id"], r["turn"]) not in done]

    print(f"{len(rows)} replies, {skipped} without reasoning or quantity (skipped), "
          f"{len(done)} already judged, {len(todo)} to judge")
    print(f"judge: {model.name} (backend={model.backend})")
    if not todo:
        return out_path

    backend = make_judge(model)
    conversations = [build_prompt(r, cfg) for r in todo]
    # Keyed on the reply being judged, not on batch position, so a resumed pass gives
    # the same label for the same row -- the same reason run.py keys seeds on identity.
    seeds = [stable_int("judge", model.name, r["session_id"], r["turn"]) for r in todo]

    n_bad = 0
    with out_path.open("a", encoding="utf-8") as f:
        for i, reply in backend.generate_stream(conversations, seeds):
            row = todo[i]
            if isinstance(reply, Exception):
                print(f"  [call failed, left for a rerun] {row['session_id']} t{row['turn']}: "
                      f"{type(reply).__name__}")
                continue
            # hit_token_limit is kept: a judgement cut off by max_tokens is the likeliest
            # cause of unparseable JSON, which calls for a higher cap, not a new prompt.
            reply = as_reply(reply)
            judged, ok = parse_judgement(reply.text)
            n_bad += not ok
            record = {
                "session_id": row["session_id"], "turn": row["turn"],
                "setup": row["setup"], "trajectory": row["trajectory"],
                "persona": row["persona"], "price": row["price"],
                "quantity": row["quantity"], "trial": row.get("trial"),
                "judge_model": model.name, "judge_parse_ok": ok,
                "judge_hit_token_limit": reply.hit_token_limit,
                "judge_output_tokens": reply.output_tokens,
                **judged, **verify(row, judged),
                "reasoning_chars": row.get("reasoning_chars", len(reasoning_text(row))),
            }
            f.write(json.dumps(record) + "\n")
            f.flush()  # a killed pass keeps every label already earned
    print(f"done; {n_bad}/{len(todo)} judge replies were not parseable JSON")
    return out_path


def summarize(path: Path, exclude: set[tuple[str, int]] = frozenset()) -> tuple["object", str]:
    """Aggregate the labels and write the report that answers the research question.

    `exclude` holds (session_id, turn) pairs the analysis drops (analyze.excluded_keys),
    so the shares describe the same replies the elasticities do.
    """
    import pandas as pd

    df = pd.read_json(path, lines=True)
    n_all = len(df)
    df = df[[key not in exclude for key in zip(df.session_id, df.turn)]]
    ok = df[df.judge_parse_ok].copy()
    ok["condition"] = ok.setup.where(ok.setup == "single_turn",
                                     "multi_turn/" + ok.trajectory)

    lines = [f"{n_all - len(df)} of {n_all} judgements excluded with their replies "
             "(analyze.drop_unstated)",
             f"{len(df)} judgements, {df.judge_parse_ok.mean():.1%} parsed, "
             f"judge = {df.judge_model.iloc[0]}", ""]
    if "judge_hit_token_limit" in df and df.judge_hit_token_limit.any():
        lines += [f"WARNING: {df.judge_hit_token_limit.sum()} judgements were cut off by "
                  f"--max-tokens; raise it rather than rewriting the prompt", ""]

    lines.append("== primary strategy share, by condition ==")
    share = (ok.groupby("condition").primary_strategy.value_counts(normalize=True)
             .unstack(fill_value=0.0).round(3))
    lines += [share.to_string(), ""]

    lines.append("== primary strategy share, by persona ==")
    share_p = (ok.groupby("persona").primary_strategy.value_counts(normalize=True)
               .unstack(fill_value=0.0).round(3))
    lines += [share_p.to_string(), ""]

    # Single-turn has no history, so this is the persona's own first-exposure strategy.
    # The judge files most held spends under budget_division, so the two dollar-amount
    # labels are also shown merged (as in fig_mechanism).
    single = ok[ok.condition == "single_turn"]
    if len(single):
        lines.append("== primary strategy share, single-turn, by persona ==")
        share_s = (single.groupby("persona").primary_strategy.value_counts(normalize=True)
                   .unstack(fill_value=0.0))
        share_s["dollars_over_price"] = sum(
            share_s.get(k, 0.0) for k in ("budget_division", "repeat_prior_spend"))
        lines += [share_s.round(3).to_string(), ""]

    # The verification layer: does the judge's account survive arithmetic?
    checked = ok[ok.spend_target_explains_quantity.notna()]
    if len(checked):
        agree = checked.spend_target_explains_quantity.mean()
        lines += [
            "== verification: does the stated dollar target explain the quantity? ==",
            f"  judge named a spend target on {len(checked)}/{len(ok)} judged replies "
            f"({len(checked) / len(ok):.1%})",
            f"  target * 100 / price lands within 5% of the actual quantity: {agree:.1%}",
            "  (a low rate means the judge's reading is NOT confirmed by the numbers;",
            "   treat the strategy shares above as unreliable if so)", ""]

        # Why the quantities look random: if the model invents a different dollar target
        # each week, the quantity inherits that noise even at a fixed price.
        lines.append("== self-invented spend target, by persona and price ==")
        tgt = (checked.groupby(["persona", "price"]).spend_target_usd
               .agg(["count", "median", "std", "nunique"]).round(2))
        lines += [tgt.to_string(), ""]
        justified = checked.spend_target_justified.mean()
        lines += [f"  spend target was justified (model said where it came from): "
                  f"{justified:.1%}", ""]

    lines.append("== reasoning features ==")
    feats = ok[["cites_prior_week", "shows_arithmetic", "mentions_budget"]].mean().round(3)
    lines += [feats.to_string(), ""]

    other = ok[ok.quantity_in_other_unit.notna()]
    lines += [f"== answered via a round number in another unit: {len(other)}/{len(ok)} "
              f"({len(other) / max(len(ok), 1):.1%}) ==", ""]

    lines.append("== sample rationales, by primary strategy ==")
    for strategy, g in ok.groupby("primary_strategy"):
        lines.append(f"  [{strategy}] n={len(g)}")
        for r in g.rationale.head(2):
            lines.append(f"      {r[:150]}")
    return share, "\n".join(lines)


def _excluded(run_dir: Path) -> set[tuple[str, int]]:
    """Replies the analysis drops, or none (with a note) if the replies cannot be read."""
    from ..analysis.analyze import excluded_keys

    try:
        return excluded_keys(run_dir)
    except FileNotFoundError as exc:
        print(f"note: no exclusions applied ({exc})")
        return set()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct",
                        help="judge model (default: %(default)s)")
    parser.add_argument("--backend", default="vllm", help="vllm | openai | mock")
    parser.add_argument("--base-url", default=None, help="openai backend endpoint")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--max-tokens", type=int, default=400,
                        help="judge output cap; the JSON needs ~150 (default: %(default)s)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0 for a reproducible label (default: %(default)s)")
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None,
                        help="judge only the first N rows, for a cheap shakeout")
    parser.add_argument("--out", default="judgements.jsonl")
    args = parser.parse_args()

    model = ModelConfig(
        backend=args.backend, name=args.model,
        temperature=args.temperature, top_p=1.0, max_tokens=args.max_tokens,
        base_url=args.base_url, api_key_env=args.api_key_env,
        max_concurrency=args.max_concurrency,
        # The longest judge prompt over the Qwen3 scratchpads is 3549 tokens, and vLLM
        # rejects an over-long prompt for the whole batch, so 8192 leaves real margin.
        # A scratchpad is bounded by the experiment's max_tokens, so this stays enough.
        vllm_kwargs={"max_model_len": 8192, "gpu_memory_utilization": 0.90},
    )
    path = judge_run(args.run_dir, model, limit=args.limit, out_name=args.out)

    # c3env has no pandas, and the labels are already saved, so a C3 job stops here
    # and the report is built locally with judge_report.
    try:
        import pandas as pd
    except ImportError:
        print(f"\nwrote {path.name} ({sum(1 for _ in path.open())} labels).")
        print("pandas is not installed here (expected inside a C3 job); summarise after "
              f"pulling with:\n  python -m demand_sim.judging.judge_report {args.run_dir}")
        return

    _, report = summarize(path, _excluded(args.run_dir))
    output(args.run_dir, "judge_report.txt").write_text(report, encoding="utf-8")
    pd.read_json(path, lines=True).to_csv(output(args.run_dir, "judgements.csv"), index=False)
    print("\n" + report)
    print(f"\nwrote {path.name}, judgements.csv and judge_report.txt in {args.run_dir}")


if __name__ == "__main__":
    main()
