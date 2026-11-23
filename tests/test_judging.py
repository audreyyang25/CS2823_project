"""demand_sim.judging: the LLM judge and its report."""

import json

from demand_sim.experiment.config import ModelConfig
from demand_sim.experiment.run import run
from helpers import mock_config


def test_judge_parses_fenced_and_messy_json():
    from demand_sim.judging.judge import parse_judgement

    fenced = '```json\n{"strategies": ["budget_division"], ' \
             '"primary_strategy": "budget_division", "spend_target_usd": 10, ' \
             '"rationale": "divided $10 by the price"}\n```'
    fields, ok = parse_judgement(fenced)
    assert ok and fields["spend_target_usd"] == 10.0
    assert fields["primary_strategy"] == "budget_division"

    chatty = 'Sure! Here is my coding:\n{"primary_strategy": "arbitrary", ' \
             '"strategies": [], "rationale": "no derivation"} Hope that helps!'
    fields, ok = parse_judgement(chatty)
    assert ok and fields["primary_strategy"] == "arbitrary"
    # A primary label omitted from `strategies` is still the operative one.
    assert fields["strategies"] == ["arbitrary"]

    # Unparseable and invalid-label replies are flagged, never raised.
    assert parse_judgement("I cannot determine this.") == ({}, False)
    _, ok = parse_judgement('{"primary_strategy": "made_up_label", "strategies": []}')
    assert not ok


def test_judge_verification_checks_the_arithmetic():
    """The judge's spend target is only believed when it reproduces the quantity."""
    from demand_sim.judging.judge import verify

    # $10 at 4 cents/oz buys 250 oz: the judge's account is confirmed.
    good = verify({"price": 4, "quantity": 250}, {"spend_target_usd": 10.0})
    assert good["implied_quantity"] == 250.0
    assert good["spend_target_explains_quantity"] is True

    # Same claim against a quantity it cannot explain.
    bad = verify({"price": 4, "quantity": 900}, {"spend_target_usd": 10.0})
    assert bad["spend_target_explains_quantity"] is False

    # No target reported is "not applicable", NOT a failed check.
    none = verify({"price": 4, "quantity": 250}, {"spend_target_usd": None})
    assert none["spend_target_explains_quantity"] is None


def test_judge_limit_samples_across_conditions_and_resumes(tmp_path):
    from demand_sim.judging.judge import judge_run
    from demand_sim.experiment.config import ModelConfig

    run(mock_config(elicit_reasoning=True), tmp_path)
    judge = ModelConfig(backend="mock", name="mock-judge")

    out = judge_run(tmp_path, judge, limit=40)
    first = [json.loads(line) for line in out.open()]
    assert len(first) == 40
    # A head(40) of a turn-ordered file would miss conditions; a sample must not.
    assert len({r["trajectory"] for r in first}) > 1

    # Re-running the same limit is a no-op, and a larger limit NESTS the first sample.
    judge_run(tmp_path, judge, limit=40)
    assert len([1 for _ in out.open()]) == 40
    judge_run(tmp_path, judge, limit=80)
    rows = [json.loads(line) for line in out.open()]
    assert len(rows) == 80
    keys = [(r["session_id"], r["turn"]) for r in rows]
    assert len(set(keys)) == 80, "a resumed judge pass must not duplicate rows"
    assert set((r["session_id"], r["turn"]) for r in first) <= set(keys)


def test_judge_skips_replies_with_no_reasoning(tmp_path):
    """Without a scratchpad there is no stated reason, so there is nothing to judge."""
    from demand_sim.judging.judge import judge_run, reasoning_text
    from demand_sim.experiment.config import ModelConfig

    run(mock_config(), tmp_path)  # elicit_reasoning off -> no reasoning text
    rows = [json.loads(line) for line in (tmp_path / "responses.jsonl").open()]
    assert not any(reasoning_text(r) for r in rows)

    out = judge_run(tmp_path, ModelConfig(backend="mock", name="mock-judge"))
    assert not out.exists() or sum(1 for _ in out.open()) == 0


def test_judge_unwraps_a_reply_object(tmp_path):
    """Backends yield Reply, not str. The mock judge returns str, so this is the guard."""
    from demand_sim.experiment.backends import Backend, Reply
    from demand_sim.experiment.config import ModelConfig
    from demand_sim.judging.judge import judge_run
    import demand_sim.judging.judge as judge_mod

    class ReplyJudge(Backend):
        def generate(self, conversations, seeds):
            return [Reply(text='{"strategies": ["arbitrary"], '
                               '"primary_strategy": "arbitrary", "rationale": "r"}',
                          output_tokens=20, hit_token_limit=False)
                    for _ in conversations]

    run(mock_config(elicit_reasoning=True), tmp_path)
    original = judge_mod.make_judge
    judge_mod.make_judge = lambda model: ReplyJudge()
    try:
        out = judge_run(tmp_path, ModelConfig(backend="mock", name="reply-judge"), limit=5)
    finally:
        judge_mod.make_judge = original

    rows = [json.loads(line) for line in out.open()]
    assert len(rows) == 5
    assert all(r["judge_parse_ok"] for r in rows), "a Reply must parse like a str"
    assert all(r["judge_output_tokens"] == 20 for r in rows)


def test_judge_report_leaves_out_excluded_replies(tmp_path):
    from demand_sim.judging.judge import parse_judgement, summarize, verify

    def record(session_id, quantity, strategy):
        row = {"session_id": session_id, "turn": 1, "setup": "multi_turn",
               "trajectory": "random", "persona": "low", "price": 6, "quantity": quantity}
        judged, ok = parse_judgement(json.dumps({"strategies": [strategy],
                                                 "primary_strategy": strategy}))
        return {**row, "judge_model": "mock", "judge_parse_ok": ok, **judged,
                **verify(row, judged)}

    path = tmp_path / "judgements.jsonl"
    lines = [record("a", 100, "budget_division"), record("b", 50, "arbitrary")]
    path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    _, report = summarize(path, exclude={("b", 1)})
    assert report.startswith("1 of 2 judgements excluded")
    assert "arbitrary" not in report
