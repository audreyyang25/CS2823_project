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
from .prompts import parse_quantity, system_prompt, user_prompt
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
    messages: list[Message] = field(default_factory=list)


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
            {"role": "system", "content": system_prompt(cfg.personas[s.persona], cfg.product)}
        )
    return sessions


def run(cfg: ExperimentConfig, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))

    sessions = build_sessions(cfg)
    n_calls = sum(len(s.prices) for s in sessions)
    print(f"{len(sessions)} sessions, {n_calls} generation calls, "
          f"backend={cfg.model.backend}, model={cfg.model.name}")

    backend = make_backend(cfg.model)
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
                     "content": user_prompt(t + 1, s.prices[t], cfg.product, cfg.category)}
                )
            seeds = [cfg.seed * 1_000_003 + i * 101 + t for i, _ in enumerate(active)]

            start = time.time()
            replies = backend.generate([s.messages for s in active], seeds)
            print(f"turn {t + 1}/{max_turns}: {len(active)} calls in {time.time() - start:.1f}s")

            for s, reply, seed in zip(active, replies, seeds):
                s.messages.append({"role": "assistant", "content": reply})
                q = parse_quantity(reply)
                row = {
                    "session_id": s.session_id,
                    "setup": s.setup,
                    "trajectory": s.trajectory,
                    "persona": s.persona,
                    "trial": s.trial,
                    "turn": t + 1,
                    "price": s.prices[t],
                    "prev_price": s.prices[t - 1] if t > 0 else None,
                    "quantity": q,
                    "parse_ok": q is not None,
                    "raw_response": reply,
                    "seed": seed,
                    "backend": cfg.model.backend,
                    "model": cfg.model.name,
                    "temperature": cfg.model.temperature,
                }
                f.write(json.dumps(row) + "\n")
            f.flush()

    with open(out_dir / "transcripts.jsonl", "w") as f:
        for s in sessions:
            f.write(json.dumps({"session_id": s.session_id, "prices": s.prices,
                                "messages": s.messages}) + "\n")

    n_bad = sum(parse_quantity(m["content"]) is None
                for s in sessions for m in s.messages if m["role"] == "assistant")
    print(f"done; {n_bad}/{n_calls} replies failed to parse. Results in {out_dir}")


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
