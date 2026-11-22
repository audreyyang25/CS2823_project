"""Run the purchase-quantity experiment grid.

Usage:
    python -m demand_sim.run --config configs/qwen3-8b-think.yaml --out results/qwen3-8b-think

Re-running the same command into the same --out directory RESUMES it: every reply is
saved the moment it arrives, and only the calls not yet in responses.jsonl are made.
Pass a larger --n-trials (or raise n_trials in the config) to EXTEND a finished run
with more trials; the existing trials are reused exactly and only the new ones run.

--resume-from DIR starts a NEW --out directory from an earlier run's saved rows. That is
how C3 resumes: a job has no storage from earlier jobs, so run.sh points this at the
previous job's results, uploaded with the repo, and writes into $C3_ARTIFACTS_DIR.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .backends import Message, Reply, as_reply, make_backend
from .config import ExperimentConfig
from .prompts import parse_response, persona_text, system_prompt, user_prompt
from .trajectories import make_trajectory

# Config keys that may differ between the original run and a resume/extension
# without changing the experiment. Everything else must match exactly, so that
# rows from two invocations can never silently mix two different experiments.
PLUMBING_KEYS = {"name", "n_trials", "model.max_concurrency", "model.max_retries", "model.timeout"}


@dataclass
class Session:
    """One chat: a single price (single-turn) or a full trajectory (multi-turn)."""

    session_id: str
    setup: str
    trajectory: str
    persona: str
    trial: int
    prices: list[float]
    messages: list[Message] = field(default_factory=list)  # what the model sees
    turns: list[dict] = field(default_factory=list)  # per-turn parsed records


def stable_int(*parts) -> int:
    """A 31-bit integer determined only by `parts`, identical across processes.

    Seeds and random trajectories are keyed on a session's identity rather than its
    position in the grid. Otherwise raising n_trials would reshuffle the existing
    trials and a resumed run would resample them with different seeds.
    """
    digest = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "big") >> 1


def build_sessions(cfg: ExperimentConfig) -> list[Session]:
    sessions: list[Session] = []

    if "multi_turn" in cfg.setups:
        for traj in cfg.trajectories:
            for persona_key in cfg.personas:
                for trial in range(cfg.n_trials):
                    # Paired: the key omits the persona, so both personas draw the
                    # same order for trial k. Unpaired is the pre-2026-11-04 scheme.
                    key = (traj, trial) if cfg.paired_random else (traj, persona_key, trial)
                    rng = random.Random(stable_int(cfg.seed, "trajectory", *key))
                    prices = make_trajectory(traj, cfg.prices, cfg.constant_price, rng)
                    sessions.append(
                        Session(f"mt-{traj}-{persona_key}-{trial}", "multi_turn", traj,
                                persona_key, trial, prices)
                    )

    if "single_turn" in cfg.setups:
        # A single-turn query depends only on the price, not the trajectory it came
        # from, so query each distinct price level once per persona/trial.
        levels = set(cfg.prices)
        if "constant" in cfg.trajectories:
            levels.add(make_trajectory("constant", cfg.prices, cfg.constant_price)[0])
        for price in sorted(levels):
            for persona_key in cfg.personas:
                for trial in range(cfg.n_trials):
                    sessions.append(
                        Session(f"st-{price:g}-{persona_key}-{trial}", "single_turn", "none",
                                persona_key, trial, [price])
                    )

    for s in sessions:
        s.messages.append(
            {"role": "system",
             "content": system_prompt(persona_text(cfg.personas[s.persona]), cfg.product,
                                      cfg.units, cfg.elicit_reasoning)}
        )
    return sessions


def turn_seed(cfg: ExperimentConfig, session: Session, turn: int) -> int:
    return stable_int(cfg.seed, session.session_id, turn)


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and v:
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def config_differences(saved: dict, current: dict) -> list[str]:
    """Experiment-relevant keys whose values differ between two config dicts."""
    a, b = _flatten(saved), _flatten(current)
    return [f"{k}: {a.get(k)!r} (saved) vs {b.get(k)!r} (now)"
            for k in sorted(set(a) | set(b))
            if k not in PLUMBING_KEYS and a.get(k) != b.get(k)]


def _user_message(cfg: ExperimentConfig, s: Session, t: int) -> Message:
    """`t` is 0-indexed."""
    return {"role": "user",
            "content": user_prompt(t + 1, s.prices[t], cfg.product, cfg.category, cfg.units)}


def _assistant_message(cfg: ExperimentConfig, raw: str, answer_text: str,
                       reasoning: str = "") -> Message:
    """Build the assistant turn the LATER weeks will see.

    By default only the answer goes back into the context, so the scratchpad does not
    accumulate across weeks. `reasoning` is needed to honour that: a reply cut off
    mid-scratchpad has NO text after its `<think>`, so `answer_text` is empty, and a
    blanket `answer_text or raw` fallback put the entire scratchpad into the history --
    the exact opposite of what keep_reasoning_in_history: false promises.

    That is not hypothetical. It killed job_1794239769015_2dtu5h (Qwen3-4B thinking,
    2026-11-09) at turn 6 of 6: 32 of 5200 replies (0.6%) hit the 3072-token cap, each
    adding ~3070 tokens to its own session's history, and the two sessions that
    truncated TWICE pushed their week-6 prompt past max_model_len 5120. vLLM rejects an
    over-long prompt for the whole batch, so two sessions out of 2000 destroyed a turn
    of 800 calls.

    So `raw` is a fallback ONLY for a reply that produced no scratchpad at all (a plain
    model answering loosely, which is what the fallback was written for). When
    reasoning WAS split out and no answer survives, the turn contributes an empty
    message: an honest missing observation. The alternative -- injecting the salvaged
    `quantity` -- would put a number in the history that the model never actually
    stated, and those salvaged numbers carry `quantity_from_reasoning` precisely
    because a figure lifted from inside a scratchpad is as likely a price or a budget
    as a quantity. Affected rows are flagged `truncated`, so analysis can drop the
    sessions that contain one.
    """
    if cfg.keep_reasoning_in_history:
        return {"role": "assistant", "content": raw}
    if answer_text:
        return {"role": "assistant", "content": answer_text}
    return {"role": "assistant", "content": "" if reasoning else raw}


def _parse(cfg: ExperimentConfig, reply: Reply):
    """Parse a reply, using what the API reported about it.

    A reply cut off by the token limit is `truncated`. Under elicit_reasoning, a reply
    cut off before its ANSWER: line has no decision at all, so its quantity is dropped
    rather than salvaged from the reasoning (where a number is as likely a price or a
    budget figure as a quantity).
    """
    parsed = parse_response(reply.text, cfg.units)
    if reply.hit_token_limit:
        parsed = dataclasses.replace(parsed, truncated=True)
        if cfg.elicit_reasoning and not parsed.has_answer_line:
            parsed = dataclasses.replace(parsed, quantity=None, quantity_from_reasoning=False,
                                         unit_mismatch=False)
    return parsed


def _make_row(cfg: ExperimentConfig, s: Session, t: int, parsed, seed: int,
              reply: Reply) -> dict:
    persona = cfg.personas[s.persona]
    return {
        "session_id": s.session_id,
        "setup": s.setup,
        "trajectory": s.trajectory,
        "persona": s.persona,
        "annual_income": persona.annual_income,
        "budget": round(persona.budget, 2),
        "budget_period": persona.budget_period,
        "trial": s.trial,
        "turn": t + 1,
        "price": s.prices[t],
        "prev_price": s.prices[t - 1] if t > 0 else None,
        "quantity": parsed.quantity,
        "quantity_unit": cfg.units.quantity_unit,
        "parse_ok": parsed.parse_ok,
        "reasoning": parsed.reasoning,
        "reasoning_chars": len(parsed.reasoning),
        "answer_text": parsed.answer_text,
        "raw_response": parsed.raw,
        "truncated": parsed.truncated,
        "quantity_from_reasoning": parsed.quantity_from_reasoning,
        "unit_mismatch": parsed.unit_mismatch,
        "has_answer_line": parsed.has_answer_line,
        "reasoning_summary": reply.reasoning_summary,
        "input_tokens": reply.input_tokens,
        "output_tokens": reply.output_tokens,
        "reasoning_tokens": reply.reasoning_tokens,
        "hit_token_limit": reply.hit_token_limit,
        # The Responses API (reasoning models) takes no seed, so it is not applied there.
        "seed": None if cfg.model.reasoning_effort else seed,
        "backend": cfg.model.backend,
        "model": cfg.model.name,
        "temperature": cfg.model.temperature,
        "elicit_reasoning": cfg.elicit_reasoning,
        "reasoning_effort": cfg.model.reasoning_effort,
    }


def _load_rows(path: Path) -> list[dict]:
    """Rows already saved, minus a final line torn by an interruption mid-write.

    The file is rewritten without the torn line so new rows append cleanly.
    """
    if not path.exists():
        return []
    rows, torn = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            torn = True
    if torn:
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        os.replace(tmp, path)
    return rows


def _restore(cfg: ExperimentConfig, sessions: list[Session], rows: list[dict]) -> None:
    """Replay saved rows into the sessions so they continue exactly where they stopped."""
    by_id = {s.session_id: s for s in sessions}
    saved: dict[str, dict[int, dict]] = {}
    for r in rows:
        saved.setdefault(r["session_id"], {}).setdefault(r["turn"], r)  # first copy wins
    unknown = sorted(set(saved) - set(by_id))
    if unknown:
        raise RuntimeError(f"{len(unknown)} saved sessions are not in this grid "
                           f"(e.g. {unknown[0]}); use a fresh --out directory")
    for sid, turns in saved.items():
        s = by_id[sid]
        for t in range(len(s.prices)):
            r = turns.get(t + 1)
            if r is None:
                break
            if r["price"] != s.prices[t]:
                raise RuntimeError(
                    f"{sid} turn {t + 1} was run at price {r['price']} but this grid has "
                    f"{s.prices[t]} (made by an older version?); use a fresh --out directory")
            s.messages.append(_user_message(cfg, s, t))
            s.messages.append(_assistant_message(cfg, r["raw_response"], r["answer_text"],
                                                 r.get("reasoning") or ""))
            s.turns.append(r)


def seed_from(src: Path, out_dir: Path) -> bool:
    """Copy an earlier run's rows and config into an empty `out_dir` to resume from.

    Only responses.jsonl and config.yaml are needed; transcripts are rebuilt. Returns
    False (and copies nothing) when `src` holds no run, or `out_dir` already has one,
    in which case the run in `out_dir` is the one resumed.
    """
    if not (src / "responses.jsonl").exists():
        return False
    if (out_dir / "responses.jsonl").exists():
        print(f"--resume-from ignored: {out_dir} already holds a run, resuming that instead")
        return False
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("responses.jsonl", "config.yaml"):
        shutil.copyfile(src / name, out_dir / name)
    print(f"seeded {out_dir} from {src}")
    return True


def run(cfg: ExperimentConfig, out_dir: Path) -> int:
    """Run (or resume, or extend) the grid in `out_dir`. Returns calls still missing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path, resp_path = out_dir / "config.yaml", out_dir / "responses.jsonl"

    if cfg_path.exists() and resp_path.exists():
        saved = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if "paired_random" not in saved:
            # Saved before pairing existed, so its random trajectories are unpaired.
            # Keep them unpaired, or every saved random row would fail the price check.
            print("note: this run predates paired_random; continuing it unpaired")
            saved["paired_random"] = False
            cfg = dataclasses.replace(cfg, paired_random=False)
        diffs = config_differences(saved, dataclasses.asdict(cfg))
        if diffs:
            raise RuntimeError(
                f"{out_dir} holds a run with a different config, so its rows cannot be "
                "combined with this one. Use a fresh --out directory, or restore:\n  "
                + "\n  ".join(diffs))
        # An output directory only ever grows: never drop trials already collected.
        cfg = dataclasses.replace(cfg, n_trials=max(cfg.n_trials, saved.get("n_trials", 0)))
    cfg_path.write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False),
                        encoding="utf-8")

    sessions = build_sessions(cfg)
    _restore(cfg, sessions, _load_rows(resp_path))
    n_calls = sum(len(s.prices) for s in sessions)
    n_done = sum(len(s.turns) for s in sessions)
    print(f"{len(sessions)} sessions ({cfg.n_trials} trials), {n_calls} generation calls, "
          f"backend={cfg.model.backend}, model={cfg.model.name}")
    print(f"product={cfg.product!r} in {cfg.units.quantity_unit}, "
          f"prices={[f'{p:g}' for p in cfg.prices]} {cfg.units.price_phrase}")
    if n_done:
        print(f"resuming: {n_done}/{n_calls} calls already saved, {n_calls - n_done} to go")

    max_turns = max(len(s.prices) for s in sessions)
    backend = make_backend(cfg) if n_done < n_calls else None
    n_failed = 0

    # Turns are generated in lockstep: at turn t every session due for turn t is sent
    # to the backend as one batch, so multi-turn histories are built sequentially
    # while each turn still gets full GPU batching. Each reply is written and flushed
    # as soon as it arrives, so an interruption loses only the calls in flight.
    with open(resp_path, "a", encoding="utf-8") as f:
        for t in range(max_turns if backend else 0):
            # len(turns) == t: due for this turn. Sessions further ahead were restored
            # from disk; sessions behind failed an earlier turn and wait for a rerun.
            active = [s for s in sessions if len(s.prices) > t and len(s.turns) == t]
            if not active:
                continue
            for s in active:
                s.messages.append(_user_message(cfg, s, t))
            seeds = [turn_seed(cfg, s, t + 1) for s in active]

            start, errors = time.time(), []
            for i, reply in backend.generate_stream([s.messages for s in active], seeds):
                s = active[i]
                if isinstance(reply, Exception):
                    errors.append(reply)
                    s.messages.pop()  # leave the session as it was, ready for a rerun
                    continue
                reply = as_reply(reply)
                parsed = _parse(cfg, reply)
                s.messages.append(_assistant_message(cfg, parsed.raw, parsed.answer_text,
                                                     parsed.reasoning))
                row = _make_row(cfg, s, t, parsed, seeds[i], reply)
                s.turns.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
            print(f"turn {t + 1}/{max_turns}: {len(active) - len(errors)}/{len(active)} "
                  f"calls in {time.time() - start:.1f}s")
            if errors:
                print(f"  {len(errors)} calls failed after retries, e.g. "
                      f"{type(errors[0]).__name__}: {errors[0]}")
                if len(errors) == len(active):  # nothing works (bad key, wrong model...)
                    raise errors[0]
                n_failed += len(errors)

    # One line per session: the chat as the model saw it, plus each turn split into
    # price / reasoning / answer / quantity. Rewritten in full on every invocation.
    with open(out_dir / "transcripts.jsonl", "w", encoding="utf-8") as f:
        for s in sessions:
            f.write(json.dumps({
                "session_id": s.session_id,
                "setup": s.setup,
                "trajectory": s.trajectory,
                "persona": s.persona,
                "trial": s.trial,
                "prices": s.prices,
                "complete": len(s.turns) == len(s.prices),
                "messages": s.messages,
                "turns": [
                    {k: r[k] for k in ("turn", "price", "quantity", "reasoning",
                                       "answer_text", "raw_response", "truncated",
                                       "unit_mismatch")} | {"reasoning_summary": r.get("reasoning_summary", "")}
                    for r in s.turns
                ],
            }) + "\n")

    records = [r for s in sessions for r in s.turns]
    n_missing = n_calls - len(records)
    n_bad = sum(not r["parse_ok"] for r in records)
    n_trunc = sum(r["truncated"] for r in records)
    n_cot = sum(r["reasoning_chars"] > 0 for r in records)
    n_unit = sum(r["unit_mismatch"] for r in records)
    print(f"done; {n_bad}/{len(records)} replies failed to parse, "
          f"{n_cot}/{len(records)} carried reasoning text, {n_trunc} were truncated mid-scratchpad.")
    if n_unit:
        print(f"  {n_unit} replies answered in another unit and were converted to "
              f"{cfg.units.quantity_unit} (flagged unit_mismatch) -- check those raw replies.")
    if n_trunc:
        print(f"  {n_trunc} replies were cut off by model.max_tokens; raise it if that matters.")
    if cfg.model.reasoning_summary:
        n_sum = sum(bool(r.get("reasoning_summary")) for r in records)
        print(f"  {n_sum}/{len(records)} replies came with a reasoning summary.")
    if cfg.elicit_reasoning:
        n_noans = sum(not r.get("has_answer_line", True) for r in records)
        print(f"  {n_noans}/{len(records)} replies had no 'ANSWER:' line.")
    tokens = {k: sum(r.get(k) or 0 for r in records)
              for k in ("input_tokens", "output_tokens", "reasoning_tokens")}
    if any(tokens.values()):
        print("  tokens: " + ", ".join(f"{k.split('_')[0]} {v:,}" for k, v in tokens.items())
              + " (output includes reasoning)")
    if n_missing:
        print(f"INCOMPLETE: {n_missing}/{n_calls} calls missing ({n_failed} failed this time). "
              "Rerun the same command to fill them in.")
    print(f"Results in {out_dir}")
    return n_missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True,
                        help="output directory; an existing run there is resumed/extended")
    parser.add_argument("--backend", help="override model.backend (e.g. mock)")
    parser.add_argument("--model", help="override model.name")
    parser.add_argument("--n-trials", type=int, help="override n_trials (e.g. to extend a run)")
    parser.add_argument("--resume-from", type=Path,
                        help="earlier run directory to continue from (skipped if it has no run)")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    if args.backend:
        cfg.model.backend = args.backend
    if args.model:
        cfg.model.name = args.model
    if args.n_trials:
        cfg.n_trials = args.n_trials
    if cfg.model.backend == "mock":
        cfg.model.name = "mock"  # never label synthetic data with a real model name
    if args.resume_from:
        seed_from(args.resume_from, Path(args.out))
    sys.exit(1 if run(cfg, Path(args.out)) else 0)


if __name__ == "__main__":
    main()
