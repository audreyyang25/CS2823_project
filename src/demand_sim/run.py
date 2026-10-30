"""Run the purchase-quantity experiment grid.

Usage:
    python -m demand_sim.run --config configs/pilot.yaml --out results/pilot
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .backends import Message, make_backend
from .config import ExperimentConfig
from .prompts import parse_response, persona_text, system_prompt, user_prompt
from .trajectories import make_trajectory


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


def build_sessions(cfg: ExperimentConfig) -> list[Session]:
    rng = random.Random(cfg.seed)
    sessions: list[Session] = []

    if "multi_turn" in cfg.setups:
        for traj in cfg.trajectories:
            for persona_key in cfg.personas:
                for trial in range(cfg.n_trials):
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


def run(cfg: ExperimentConfig, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))

    sessions = build_sessions(cfg)
    n_calls = sum(len(s.prices) for s in sessions)
    print(f"{len(sessions)} sessions, {n_calls} generation calls, "
          f"backend={cfg.model.backend}, model={cfg.model.name}")
    print(f"product={cfg.product!r} in {cfg.units.quantity_unit}, "
          f"prices={[f'{p:g}' for p in cfg.prices]} {cfg.units.price_phrase}")

    backend = make_backend(cfg)
    max_turns = max(len(s.prices) for s in sessions)

    # Turns are generated in lockstep: at turn t every still-active session is sent
    # to the backend as one batch, so multi-turn histories are built sequentially
    # while each turn still gets full GPU batching.
    with open(out_dir / "responses.jsonl", "w") as f:
        for t in range(max_turns):
            active = [s for s in sessions if len(s.prices) > t]
            for s in active:
                s.messages.append(
                    {"role": "user",
                     "content": user_prompt(t + 1, s.prices[t], cfg.product,
                                            cfg.category, cfg.units)}
                )
            seeds = [cfg.seed * 1_000_003 + i * 101 + t for i, _ in enumerate(active)]

            start = time.time()
            replies = backend.generate([s.messages for s in active], seeds)
            print(f"turn {t + 1}/{max_turns}: {len(active)} calls in {time.time() - start:.1f}s")

            for s, reply, seed in zip(active, replies, seeds):
                parsed = parse_response(reply, cfg.units)
                # By default only the answer goes back into the context, so the
                # scratchpad does not accumulate across weeks.
                s.messages.append({
                    "role": "assistant",
                    "content": parsed.raw if cfg.keep_reasoning_in_history
                    else (parsed.answer_text or parsed.raw),
                })
                row = {
                    "session_id": s.session_id,
                    "setup": s.setup,
                    "trajectory": s.trajectory,
                    "persona": s.persona,
                    "annual_income": cfg.personas[s.persona].annual_income,
                    "budget": round(cfg.personas[s.persona].budget, 2),
                    "budget_period": cfg.personas[s.persona].budget_period,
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
                    "seed": seed,
                    "backend": cfg.model.backend,
                    "model": cfg.model.name,
                    "temperature": cfg.model.temperature,
                    "elicit_reasoning": cfg.elicit_reasoning,
                }
                s.turns.append(row)
                f.write(json.dumps(row) + "\n")
            f.flush()

    # One line per session: the chat as the model saw it, plus each turn split into
    # price / reasoning / answer / quantity.
    with open(out_dir / "transcripts.jsonl", "w") as f:
        for s in sessions:
            f.write(json.dumps({
                "session_id": s.session_id,
                "setup": s.setup,
                "trajectory": s.trajectory,
                "persona": s.persona,
                "trial": s.trial,
                "prices": s.prices,
                "messages": s.messages,
                "turns": [
                    {k: r[k] for k in ("turn", "price", "quantity", "reasoning",
                                       "answer_text", "raw_response", "truncated",
                                       "unit_mismatch")}
                    for r in s.turns
                ],
            }) + "\n")

    records = [r for s in sessions for r in s.turns]
    n_bad = sum(not r["parse_ok"] for r in records)
    n_trunc = sum(r["truncated"] for r in records)
    n_cot = sum(r["reasoning_chars"] > 0 for r in records)
    n_unit = sum(r["unit_mismatch"] for r in records)
    print(f"done; {n_bad}/{n_calls} replies failed to parse, "
          f"{n_cot}/{n_calls} carried reasoning text, {n_trunc} were truncated mid-scratchpad.")
    if n_unit:
        print(f"  {n_unit} replies answered in another unit and were converted to "
              f"{cfg.units.quantity_unit} (flagged unit_mismatch) -- check those raw replies.")
    if cfg.elicit_reasoning and n_trunc:
        print("  raise model.max_tokens: scratchpads are being cut off.")
    print(f"Results in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--backend", help="override model.backend (e.g. mock)")
    parser.add_argument("--model", help="override model.name")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    if args.backend:
        cfg.model.backend = args.backend
    if args.model:
        cfg.model.name = args.model
    if cfg.model.backend == "mock":
        cfg.model.name = "mock"  # never label synthetic data with a real model name
    run(cfg, Path(args.out))


if __name__ == "__main__":
    main()
