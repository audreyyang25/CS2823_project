import json
import random

from demand_sim.config import ExperimentConfig, ModelConfig
from demand_sim.prompts import parse_quantity, parse_response, user_prompt
from demand_sim.run import build_sessions, run
from demand_sim.trajectories import make_trajectory

PRICES = [15, 20, 25, 30, 35, 40]


def test_parse_quantity():
    assert parse_quantity("3") == 3
    assert parse_quantity(" 2 units.") == 2
    assert parse_quantity("1,000") == 1000
    assert parse_quantity("none") is None
    assert parse_quantity("-1") is None
    # A price quoted back must not be read as the quantity.
    assert parse_quantity("At $27.50 I would buy 2") == 2
    assert parse_quantity("I'll take 3 at $30.00.") == 3


def test_reasoning_is_split_from_answer():
    r = parse_response("<think>maybe 5, but money is tight</think>\nANSWER: 1")
    assert (r.quantity, r.reasoning, r.answer_text) == (
        1, "maybe 5, but money is tight", "ANSWER: 1")
    assert not r.truncated and not r.quantity_from_reasoning

    # Prose before an explicit ANSWER: line counts as reasoning.
    r = parse_response("Prices are rising, so I stock up. ANSWER: 4")
    assert (r.quantity, r.reasoning) == (4, "Prices are rising, so I stock up.")

    # Plain integer reply: no reasoning, answer only.
    r = parse_response("2")
    assert (r.quantity, r.reasoning, r.answer_text) == (2, "", "2")

    # Scratchpad cut off by max_tokens: flagged, quantity salvaged but marked.
    r = parse_response("<think>I think 3 units")
    assert r.truncated and r.quantity == 3 and r.quantity_from_reasoning

    # Closing tag without an opening one (DeepSeek-R1 style).
    r = parse_response("weighing it up</think>0")
    assert (r.quantity, r.reasoning, r.answer_text) == (0, "weighing it up", "0")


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


def test_reasoning_run_stores_cot_separately(tmp_path):
    run(_cfg(elicit_reasoning=True), tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "responses.jsonl").open()]
    assert all(r["reasoning"] and r["parse_ok"] for r in rows)
    assert all(r["reasoning"] not in r["answer_text"] for r in rows)

    # Reasoning is stripped from the context the later turns see, but kept in the record.
    transcript = next(json.loads(line) for line in (tmp_path / "transcripts.jsonl").open()
                      if json.loads(line)["setup"] == "multi_turn")
    assert all("<think>" not in m["content"] for m in transcript["messages"])
    assert all(t["reasoning"] for t in transcript["turns"])
    assert len(transcript["turns"]) == 6


def test_reasoning_kept_in_history_when_requested(tmp_path):
    run(_cfg(elicit_reasoning=True, keep_reasoning_in_history=True), tmp_path)
    transcript = next(json.loads(line) for line in (tmp_path / "transcripts.jsonl").open()
                      if json.loads(line)["setup"] == "multi_turn")
    assert any("<think>" in m["content"] for m in transcript["messages"])
