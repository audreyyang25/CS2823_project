import json
import random

from demand_sim.config import ExperimentConfig, ModelConfig
from demand_sim.prompts import parse_quantity, user_prompt
from demand_sim.run import build_sessions, run
from demand_sim.trajectories import make_trajectory

PRICES = [15, 20, 25, 30, 35, 40]


def test_parse_quantity():
    assert parse_quantity("3") == 3
    assert parse_quantity(" 2 units.") == 2
    assert parse_quantity("<think>maybe 5</think>1") == 1
    assert parse_quantity("1,000") == 1000
    assert parse_quantity("none") is None
    assert parse_quantity("-1") is None


def test_trajectories_share_price_levels():
    inf = make_trajectory("inflationary", PRICES)
    dfl = make_trajectory("deflationary", PRICES)
    rnd = make_trajectory("random", PRICES, rng=random.Random(1))
    assert inf == sorted(PRICES) and dfl == sorted(PRICES, reverse=True)
    assert sorted(rnd) == sorted(PRICES)
    assert make_trajectory("constant", PRICES) == [27.5] * 6


def test_prompts():
    assert "priced at $15.00" in user_prompt(1, 15, "a Labubu", "toys")
    assert user_prompt(2, 20, "a Labubu", "toys").startswith("Next week")


def _cfg(**kw):
    return ExperimentConfig(personas={"low": "low income", "high": "high income"},
                            prices=PRICES, n_trials=3, model=ModelConfig(backend="mock"), **kw)


def test_grid_size():
    sessions = build_sessions(_cfg())
    mt = [s for s in sessions if s.setup == "multi_turn"]
    st = [s for s in sessions if s.setup == "single_turn"]
    assert len(mt) == 4 * 2 * 3
    assert len(st) == 7 * 2 * 3  # 6 levels + the constant (median) price


def test_mock_run_end_to_end(tmp_path):
    run(_cfg(), tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "responses.jsonl").open()]
    assert len(rows) == 4 * 2 * 3 * 6 + 7 * 2 * 3
    assert all(r["parse_ok"] for r in rows)
    transcript = json.loads((tmp_path / "transcripts.jsonl").open().readline())
    roles = [m["role"] for m in transcript["messages"]]
    assert roles == ["system"] + ["user", "assistant"] * 6
