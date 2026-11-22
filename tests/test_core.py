import dataclasses
import json
import random

from demand_sim.experiment.config import ExperimentConfig, ModelConfig, Persona, Units
from demand_sim.experiment.prompts import (parse_quantity, parse_response, persona_text,
                                 system_prompt, user_prompt)
from demand_sim.experiment.run import build_sessions, run
from demand_sim.experiment.trajectories import make_trajectory

PRICES = [3, 4, 5, 6, 8, 10]  # cents per ounce
UNITS = Units()  # ounces / cents per ounce


def test_parse_quantity():
    assert parse_quantity("3") == 3
    assert parse_quantity(" 16 ounces.") == 16
    assert parse_quantity("1,024") == 1024
    assert parse_quantity("none") is None
    assert parse_quantity("-1") is None


def test_price_in_reply_is_not_read_as_quantity():
    # The trap of cents-per-ounce pricing: a bare "6" in the reply is a price, and a
    # naive last-integer rule would return it.
    assert parse_quantity("I'll buy 32 ounces at 6 cents per ounce") == 32
    assert parse_quantity("At 6 cents per ounce, 32 oz") == 32
    assert parse_quantity("32 ounces") == 32
    # No unit word anywhere: fall back to the last integer that isn't a price.
    assert parse_quantity("maybe 48") == 48


def test_unit_mismatch_is_converted_and_flagged():
    r = parse_response("I'd buy 2 pounds")
    assert r.quantity == 32 and r.unit_mismatch  # 2 lb -> 32 oz
    # An explicit ounce figure wins over a pounds aside, with no flag.
    r = parse_response("2 pounds, that is 32 ounces")
    assert r.quantity == 32 and not r.unit_mismatch


def test_reasoning_is_split_from_answer():
    r = parse_response("<think>money is tight, maybe less</think>\nANSWER: 16")
    assert (r.quantity, r.reasoning, r.answer_text) == (
        16, "money is tight, maybe less", "ANSWER: 16")
    assert not r.truncated and not r.quantity_from_reasoning

    # Prose before an explicit ANSWER: line counts as reasoning.
    r = parse_response("Prices are rising, so I stock up. ANSWER: 64")
    assert (r.quantity, r.reasoning) == (64, "Prices are rising, so I stock up.")

    # Plain integer reply: no reasoning, answer only.
    r = parse_response("16")
    assert (r.quantity, r.reasoning, r.answer_text) == (16, "", "16")

    # Scratchpad cut off by max_tokens: flagged, quantity salvaged but marked.
    r = parse_response("<think>I think 24 ounces")
    assert r.truncated and r.quantity == 24 and r.quantity_from_reasoning

    # Closing tag without an opening one (DeepSeek-R1 style).
    r = parse_response("weighing it up</think>0")
    assert (r.quantity, r.reasoning, r.answer_text) == (0, "weighing it up", "0")


def test_trajectories_share_price_levels():
    inf = make_trajectory("inflationary", PRICES)
    dfl = make_trajectory("deflationary", PRICES)
    rnd = make_trajectory("random", PRICES, rng=random.Random(1))
    assert inf == sorted(PRICES) and dfl == sorted(PRICES, reverse=True)
    assert sorted(rnd) == sorted(PRICES)
    assert make_trajectory("constant", PRICES, constant_price=6) == [6] * 6


def test_prompts_use_configured_units():
    first = user_prompt(1, 6, "rice", "dry pantry staples", UNITS)
    assert "priced at 6 cents per ounce" in first  # no forced "6.00"
    assert "how many ounces would you like to purchase?" in first
    later = user_prompt(2, 4.5, "rice", "dry pantry staples", UNITS)
    assert later.startswith("Next week") and "4.5 cents per ounce" in later
    assert "integer number of ounces" in system_prompt("low income", "rice", UNITS)


def test_persona_budget_is_derived_and_covers_all_groceries():
    low = Persona("low income, must be careful", annual_income=12000,
                  budget_fraction=0.30, budget_period="month")
    assert low.budget == 300.0                  # 12000 / 12 * 0.30
    text = persona_text(low)
    assert "$12,000" in text and "$300 per month" in text

    # The period must match the turn cadence ("next week"), or a monthly budget is
    # handed to the model afresh every week.
    weekly = Persona("low income", annual_income=12000, budget_fraction=0.30)
    assert weekly.budget_period == "week"
    assert round(weekly.budget, 2) == 69.23      # 12000 / 52 * 0.30
    assert "$69 per week" in persona_text(weekly)
    # The budget must not read as available for the test product alone: a binding
    # single-good budget forces unit elasticity by arithmetic.
    assert "ALL of your household groceries" in text

    # budget_fraction is per-persona, so Engel's law can be modelled.
    high = Persona("high income", annual_income=200000, budget_fraction=0.12,
                   budget_period="month")
    assert high.budget == 2000.0


def _cfg(**kw):
    kw.setdefault("n_trials", 3)
    kw.setdefault("model", ModelConfig(backend="mock"))
    return ExperimentConfig(
        product="rice", units=UNITS, prices=PRICES, constant_price=6,
        personas={"low": Persona("low income", 12000), "high": Persona("high income", 200000)},
        **kw)


def test_grid_size():
    sessions = build_sessions(_cfg())
    mt = [s for s in sessions if s.setup == "multi_turn"]
    st = [s for s in sessions if s.setup == "single_turn"]
    assert len(mt) == 4 * 2 * 3
    assert len(st) == 6 * 2 * 3  # constant_price=6 is already a grid level


def test_mock_run_end_to_end(tmp_path):
    run(_cfg(), tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "responses.jsonl").open()]
    assert len(rows) == 4 * 2 * 3 * 6 + 6 * 2 * 3
    assert all(r["parse_ok"] and r["quantity_unit"] == "ounces" for r in rows)
    # Quantities should land in the tens of ounces, not single units.
    assert max(r["quantity"] for r in rows) > 20
    transcript = json.loads((tmp_path / "transcripts.jsonl").open().readline())
    roles = [m["role"] for m in transcript["messages"]]
    assert roles == ["system"] + ["user", "assistant"] * 6


def test_mock_demand_is_downward_sloping_and_persona_split(tmp_path):
    """The mock is the oracle for analyze.py: low income must be the elastic one."""
    run(_cfg(n_trials=40), tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "responses.jsonl").open()]

    def mean_at(persona, price):
        qs = [r["quantity"] for r in rows
              if r["persona"] == persona and r["price"] == price and r["setup"] == "single_turn"]
        return sum(qs) / len(qs)

    for persona in ("low", "high"):
        assert mean_at(persona, 3) > mean_at(persona, 10)
    # eps = -2 vs -0.5: low income's quantity must fall far harder over the same range.
    low_ratio = mean_at("low", 10) / mean_at("low", 3)
    high_ratio = mean_at("high", 10) / mean_at("high", 3)
    assert low_ratio < high_ratio


def test_weekly_and_transition_elasticity_recover_the_mock(tmp_path):
    """The mock has no history effects: every week and every step must give its true eps."""
    from demand_sim.analysis.analyze import load, transition_elasticity, weekly_elasticity

    run(_cfg(n_trials=60), tmp_path)
    ok = load(tmp_path)
    ok = ok[ok.parse_ok].assign(quantity=lambda d: d.quantity.astype(int))
    truth = {"low": -2.0, "high": -0.5}

    weekly, _ = weekly_elasticity(ok)
    assert sorted(weekly.turn.unique()) == [1, 2, 3, 4, 5, 6]
    for persona, g in weekly.groupby("persona"):
        assert (g.elasticity - truth[persona]).abs().max() < 0.35, g

    trans, text = transition_elasticity(ok)
    assert set(trans.trajectory) == {"inflationary", "deflationary", "random"}
    assert set(trans.step) == {"1->2", "2->3", "3->4", "4->5", "5->6"}
    for persona, g in trans.groupby("persona"):
        assert abs(g.elasticity.median() - truth[persona]) < 0.2, g
    assert "Drift at constant price" in text


def test_previous_week_join_skips_a_missing_week():
    """A dropped (unparsed) week must leave a gap, not pair week 4 with week 2."""
    import pandas as pd

    from demand_sim.analysis.analyze import with_previous_week

    mt = pd.DataFrame({"session_id": ["s"] * 3, "turn": [1, 2, 4], "price": [3, 4, 6],
                       "quantity": [10, 9, 7], "prev_price": [None, 3, 5]})
    out = with_previous_week(mt).set_index("turn")
    assert out.loc[2, "prev_price"] == 3 and out.loc[2, "prev_quantity"] == 10
    assert pd.isna(out.loc[4, "prev_quantity"])


def test_unstated_quantity_drops_its_session_but_only_its_row_single_turn():
    import pandas as pd

    from demand_sim.analysis.analyze import drop_unstated

    # mt-a: cut off in week 2. mt-c: week 3 has no number. Both go whole; mt-b stays.
    # st-1 is cut off, st-2 salvaged from reasoning, st-3 unparsed: each loses only itself.
    df = pd.DataFrame({
        "session_id": ["mt-a"] * 3 + ["mt-b"] * 3 + ["mt-c"] * 3 + ["st-1", "st-2", "st-3", "st-4"],
        "setup": ["multi_turn"] * 9 + ["single_turn"] * 4,
        "truncated": [False, True] + [False] * 7 + [True, False, False, False],
        "quantity_from_reasoning": [False] * 10 + [True, False, False],
        "parse_ok": [True] * 8 + [False] + [True, True, False, True],
    })
    kept, note = drop_unstated(df)
    assert list(kept.session_id) == ["mt-b"] * 3 + ["st-4"]
    assert "2 multi-turn sessions" in note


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


def _rows(path):
    return sorted((json.loads(line) for line in (path / "responses.jsonl").open()),
                  key=lambda r: (r["session_id"], r["turn"]))


def test_interrupted_run_resumes_to_identical_results(tmp_path):
    full, cut = tmp_path / "full", tmp_path / "cut"
    run(_cfg(), full)
    run(_cfg(), cut)
    # Simulate a crash in turn 3: keep turn 1-2 rows plus part of turn 3, and a torn line.
    lines = (cut / "responses.jsonl").read_text().splitlines()
    keep = [ln for ln in lines if json.loads(ln)["turn"] <= 2]
    keep += [ln for ln in lines if json.loads(ln)["turn"] == 3][:5]
    (cut / "responses.jsonl").write_text("\n".join(keep) + "\n" + lines[-1][:40])

    assert run(_cfg(), cut) == 0
    assert _rows(cut) == _rows(full)
    assert (cut / "transcripts.jsonl").read_text() == (full / "transcripts.jsonl").read_text()


def test_extending_trials_reuses_existing_and_matches_fresh_run(tmp_path):
    small, fresh = tmp_path / "small", tmp_path / "fresh"
    run(_cfg(n_trials=2), small)
    before = _rows(small)
    run(_cfg(n_trials=5), small)
    run(_cfg(n_trials=5), fresh)
    after = _rows(small)
    assert all(r in after for r in before)  # old trials untouched
    assert after == _rows(fresh)  # and identical to having asked for 5 from the start
    # The random shuffle a trial gets does not depend on how many trials there are.
    a = {s.session_id: s.prices for s in build_sessions(_cfg(n_trials=2))}
    b = {s.session_id: s.prices for s in build_sessions(_cfg(n_trials=5))}
    assert all(b[k] == v for k, v in a.items())


def test_resume_refuses_a_different_experiment(tmp_path):
    import pytest
    run(_cfg(), tmp_path)
    changed = _cfg()
    changed.model.temperature = 0.5
    with pytest.raises(RuntimeError, match="temperature"):
        run(changed, tmp_path)
    more_trials = _cfg(n_trials=4)  # n_trials alone is allowed to change
    more_trials.model.max_concurrency = 4
    assert run(more_trials, tmp_path) == 0


def test_failed_calls_are_left_for_a_rerun(tmp_path):
    from demand_sim.experiment import backends

    class Flaky(backends.MockBackend):
        calls = 0

        def generate_stream(self, conversations, seeds):
            for i, reply in super().generate_stream(conversations, seeds):
                Flaky.calls += 1
                yield i, RuntimeError("429") if Flaky.calls % 7 == 0 else reply

    orig = backends.make_backend
    import demand_sim.experiment.run as run_mod
    run_mod.make_backend = lambda cfg: Flaky(cfg)
    try:
        missing = run(_cfg(), tmp_path / "flaky")
    finally:
        run_mod.make_backend = orig
    assert missing > 0
    assert run(_cfg(), tmp_path / "flaky") == 0
    run(_cfg(), tmp_path / "clean")
    assert _rows(tmp_path / "flaky") == _rows(tmp_path / "clean")


def test_resume_from_another_directory_like_c3(tmp_path):
    """C3: job 1 writes to its artifacts dir; job 2 starts from an uploaded copy of it."""
    from demand_sim.experiment.run import seed_from
    job1, staged, job2, fresh = (tmp_path / d for d in ("job1", "staged", "job2", "fresh"))
    run(_cfg(n_trials=2), job1)
    staged.mkdir()
    for name in ("responses.jsonl", "config.yaml"):
        (staged / name).write_bytes((job1 / name).read_bytes())

    assert not seed_from(tmp_path / "missing", job2)  # nothing staged: start fresh
    assert seed_from(staged, job2)
    run(_cfg(n_trials=4), job2)  # resume AND extend in one job
    run(_cfg(n_trials=4), fresh)
    assert _rows(job2) == _rows(fresh)
    assert not seed_from(staged, job2)  # never clobbers a run already in --out


def test_random_trajectories_are_paired_across_personas():
    def orders(cfg):
        return {(s.persona, s.trial): s.prices for s in build_sessions(cfg)
                if s.trajectory == "random"}
    paired = orders(_cfg(n_trials=5))
    assert all(paired[("low", k)] == paired[("high", k)] for k in range(5))
    assert len({tuple(paired[("low", k)]) for k in range(5)}) > 1  # still varies by trial
    unpaired = orders(_cfg(n_trials=5, paired_random=False))
    assert any(unpaired[("low", k)] != unpaired[("high", k)] for k in range(5))


def test_run_saved_before_pairing_resumes_unpaired(tmp_path):
    import yaml
    old, fresh = tmp_path / "old", tmp_path / "fresh"
    run(_cfg(n_trials=2, paired_random=False), old)
    saved = yaml.safe_load((old / "config.yaml").read_text())
    del saved["paired_random"]  # what a pre-pairing config.yaml looks like
    (old / "config.yaml").write_text(yaml.safe_dump(saved, sort_keys=False))

    assert run(_cfg(n_trials=4), old) == 0  # default config, yet extends cleanly
    run(_cfg(n_trials=4, paired_random=False), fresh)
    assert _rows(old) == _rows(fresh)


# --- reasoning models and elicited reasoning -------------------------------------------
from types import SimpleNamespace as NS


def _fake_openai_backend(cfg, monkeypatch, response_fn, chat_fn=None):
    """OpenAIBackend with its client replaced, recording each request's kwargs."""
    import openai
    from demand_sim.experiment import backends
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: NS(
        responses=NS(create=response_fn), chat=NS(completions=NS(create=chat_fn))))
    return backends.OpenAIBackend(cfg)


def test_elicit_reasoning_prompt_has_no_example_anchor():
    text = system_prompt("low income", "rice", UNITS, elicit_reasoning=True)
    assert "ANSWER: <integer number of ounces>" in text
    assert "e.g." not in text and "16" not in text


def test_reasoning_model_uses_responses_api_and_keeps_summary(monkeypatch):
    sent = []

    def create(**kw):
        sent.append(kw)
        return NS(output=[NS(type="reasoning", summary=[NS(text="Budget is $69, so 160 oz.")]),
                          NS(type="message")],
                  output_text="160", status="completed", incomplete_details=None,
                  usage=NS(input_tokens=124, output_tokens=189,
                           output_tokens_details=NS(reasoning_tokens=128)))

    cfg = _cfg(model=ModelConfig(backend="openai", name="gpt-5-mini", max_tokens=1000,
                                 reasoning_effort="low", reasoning_summary="auto"))
    reply = _fake_openai_backend(cfg, monkeypatch, create)._one(
        [{"role": "user", "content": "hi"}], seed=7)
    kw = sent[0]
    assert kw["reasoning"] == {"effort": "low", "summary": "auto"}
    assert kw["max_output_tokens"] == 1000
    assert not {"temperature", "top_p", "seed", "max_tokens"} & set(kw)
    assert (reply.text, reply.reasoning_summary) == ("160", "Budget is $69, so 160 oz.")
    assert (reply.input_tokens, reply.output_tokens, reply.reasoning_tokens) == (124, 189, 128)
    assert not reply.hit_token_limit


def test_reasoning_model_rejects_non_default_sampling(monkeypatch):
    import pytest
    cfg = _cfg(model=ModelConfig(backend="openai", name="gpt-5-mini", temperature=0.7,
                                 reasoning_effort="low"))
    with pytest.raises(ValueError, match="temperature"):
        _fake_openai_backend(cfg, monkeypatch, None)


def test_chat_api_reports_usage_and_cutoff(monkeypatch):
    def chat(**kw):
        assert kw["max_tokens"] == 16 and "reasoning" not in kw
        return NS(choices=[NS(message=NS(content="I think"), finish_reason="length")],
                  usage=NS(prompt_tokens=50, completion_tokens=16, completion_tokens_details=None))

    cfg = _cfg(model=ModelConfig(backend="openai", name="gpt-4o-mini"))
    reply = _fake_openai_backend(cfg, monkeypatch, None, chat)._one([], seed=1)
    assert reply.hit_token_limit and reply.input_tokens == 50 and reply.reasoning_tokens is None


def test_elicited_reply_cut_off_before_answer_has_no_quantity():
    from demand_sim.experiment.backends import Reply
    from demand_sim.experiment.run import _parse
    cfg = _cfg(elicit_reasoning=True)
    cut = _parse(cfg, Reply("My budget is $69 and rice is 8 cents, so maybe 12", hit_token_limit=True))
    assert cut.quantity is None and cut.truncated
    done = _parse(cfg, Reply("Budget is fine.\nANSWER: 200"))
    assert done.quantity == 200 and done.has_answer_line and not done.truncated
    # Not cut off, just no ANSWER line: kept, but flagged for the analyst.
    loose = _parse(cfg, Reply("I'll buy 200 ounces."))
    assert loose.quantity == 200 and not loose.has_answer_line


def test_run_saves_summary_and_token_counts(tmp_path, monkeypatch):
    from demand_sim.experiment import backends
    import demand_sim.experiment.run as run_mod

    class Summarising(backends.MockBackend):
        def generate(self, conversations, seeds):
            return [backends.Reply(text=t, reasoning_summary="thought about it",
                                   input_tokens=100, output_tokens=150, reasoning_tokens=128)
                    for t in super().generate(conversations, seeds)]

    monkeypatch.setattr(run_mod, "make_backend", lambda cfg: Summarising(cfg))
    run(_cfg(), tmp_path)
    rows = _rows(tmp_path)
    assert all(r["reasoning_summary"] == "thought about it" and r["reasoning_tokens"] == 128
               for r in rows)
    # The summary is recorded, never fed back to the model.
    transcript = json.loads((tmp_path / "transcripts.jsonl").open().readline())
    assert all("thought about it" not in m["content"] for m in transcript["messages"])
    assert transcript["turns"][0]["reasoning_summary"] == "thought about it"


# --- LLM-as-judge over the chain of thought -------------------------------------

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

    run(_cfg(elicit_reasoning=True), tmp_path)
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

    run(_cfg(), tmp_path)  # elicit_reasoning off -> no reasoning text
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

    run(_cfg(elicit_reasoning=True), tmp_path)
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


# --- Qwen3 thinking arm ----------------------------------------------------------------

def _fake_vllm(monkeypatch, log):
    """Install a stand-in `vllm`; the real package is linux-only (see c3env/)."""
    import sys
    import types
    mod = types.ModuleType("vllm")

    class SamplingParams:
        def __init__(self, **kw):
            log.append(("sampling", kw))

    class LLM:
        def __init__(self, model, **kw):
            log.append(("engine", {"model": model, **kw}))

        def chat(self, conversations, sampling_params, use_tqdm, chat_template_kwargs):
            log.append(("chat", {"chat_template_kwargs": chat_template_kwargs}))
            reply = NS(text="<think>$10 of rice at 4 c/oz</think>\nANSWER: 250",
                       token_ids=[0] * 12, finish_reason="stop")
            return [NS(prompt_token_ids=[0, 1], outputs=[reply]) for _ in conversations]

    mod.SamplingParams, mod.LLM = SamplingParams, LLM
    monkeypatch.setitem(sys.modules, "vllm", mod)


def test_thinking_sampling_and_switch_reach_vllm(monkeypatch):
    from demand_sim.experiment import backends
    log = []
    _fake_vllm(monkeypatch, log)
    cfg = _cfg(model=ModelConfig(name="Qwen/Qwen3-8B", temperature=0.6, top_p=0.95,
                                 top_k=20, min_p=0.0, max_tokens=2048,
                                 chat_template_kwargs={"enable_thinking": True}))
    replies = backends.VLLMBackend(cfg).generate([[{"role": "user", "content": "hi"}]], [7])

    sampling = dict(next(v for k, v in log if k == "sampling"))
    assert sampling == {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                        "max_tokens": 2048, "seed": 7}
    assert next(v for k, v in log if k == "chat")["chat_template_kwargs"] == {
        "enable_thinking": True}
    # The <think> block must land in `reasoning`, not in the answer the history sees.
    parsed = parse_response(replies[0].text, UNITS)
    assert parsed.quantity == 250 and "$10 of rice" in parsed.reasoning
    assert "<think>" not in parsed.answer_text


def test_unset_truncation_is_not_sent_to_vllm(monkeypatch):
    """A pre-Qwen3 config must produce the sampling call it always produced.

    vLLM's "disabled" value for top_k has been both 0 and -1 across versions, so
    passing None or a guessed sentinel would silently re-sample every older run.
    """
    from demand_sim.experiment import backends
    log = []
    _fake_vllm(monkeypatch, log)
    backends.VLLMBackend(_cfg(model=ModelConfig(name="Qwen/Qwen2.5-7B-Instruct"))).generate(
        [[{"role": "user", "content": "hi"}]], [7])

    sampling = next(v for k, v in log if k == "sampling")
    assert "top_k" not in sampling and "min_p" not in sampling


def test_config_saved_before_truncation_keys_still_resumes(tmp_path):
    import yaml
    from demand_sim.experiment.run import config_differences
    old = tmp_path / "old"
    run(_cfg(n_trials=2), old)
    saved = yaml.safe_load((old / "config.yaml").read_text())
    del saved["model"]["top_k"], saved["model"]["min_p"]  # a pre-2026-11-09 config.yaml

    assert config_differences(saved, dataclasses.asdict(_cfg(n_trials=2))) == []
    assert run(_cfg(n_trials=4), old) == 0


QWEN3_SIZES = ("4b", "8b", "14b")


def _config(name: str) -> ExperimentConfig:
    return ExperimentConfig.from_yaml(f"configs/{name}.yaml")


def _differing_keys(a: ExperimentConfig, b: ExperimentConfig) -> set[str]:
    from demand_sim.experiment.run import config_differences
    return {d.split(":")[0] for d in config_differences(dataclasses.asdict(a),
                                                        dataclasses.asdict(b))}


def test_every_arm_runs_the_same_grid():
    """Arms differ in the model and how it reasons, never in the experiment itself."""
    from pathlib import Path

    lead = _config("gpt-5-mini-think-low")
    for path in Path("configs").glob("*.yaml"):
        cfg = ExperimentConfig.from_yaml(path)
        for field in ("prices", "constant_price", "trajectories", "setups", "units",
                      "personas", "n_trials", "seed", "paired_random"):
            assert getattr(cfg, field) == getattr(lead, field), (path.name, field)


def test_qwen3_thinking_arm_mirrors_the_hosted_reasoning_run():
    """Qwen3 reasons unprompted like gpt-5-mini, so the prompt and history stay untouched;
    elicit_reasoning would swap the prompt, the one thing every arm holds fixed."""
    hosted = _config("gpt-5-mini-think-low")
    for size in QWEN3_SIZES:
        think = _config(f"qwen3-{size}-think")
        assert (think.elicit_reasoning, think.keep_reasoning_in_history) == (
            hosted.elicit_reasoning, hosted.keep_reasoning_in_history) == (False, False)
        assert think.model.chat_template_kwargs == {"enable_thinking": True}
        assert think.model.max_tokens >= 1024  # 16 would cut off every scratchpad


def test_qwen3_configs_differ_only_where_they_should():
    """Sizes differ only in weights; each control only in the thinking switch, which is
    what makes the thinking-vs-direct comparison a one-variable contrast."""
    base = _config("qwen3-4b-think")
    for size in QWEN3_SIZES:
        think, direct = _config(f"qwen3-{size}-think"), _config(f"qwen3-{size}-direct")
        assert _differing_keys(base, think) <= {"model.name"}
        assert _differing_keys(think, direct) == {"model.chat_template_kwargs.enable_thinking"}
        assert direct.model.chat_template_kwargs == {"enable_thinking": False}


def test_qwen3_smoke_measures_length_without_truncating():
    """A shakeout's cap must exceed the full run's, or it measures its own ceiling."""
    for size in QWEN3_SIZES:
        smoke, think = _config(f"smoke/qwen3-{size}-think"), _config(f"qwen3-{size}-think")
        assert smoke.model.name == think.model.name
        assert smoke.model.max_tokens > think.model.max_tokens
        for field in ("temperature", "top_p", "top_k", "min_p"):
            assert getattr(smoke.model, field) == getattr(think.model, field)
        assert smoke.model.chat_template_kwargs == {"enable_thinking": True}
        # Enough turns for a per-turn collapse in reasoning to be visible at all.
        assert smoke.T >= 5 and not smoke.keep_reasoning_in_history


def test_truncated_scratchpad_does_not_enter_the_history():
    """A reply cut off mid-<think> must not put its scratchpad into later weeks.

    Regression for job_1794239769015_2dtu5h: `answer_text or raw` fell back to the
    full ~3070-token scratchpad whenever a reply was truncated before producing an
    answer, so two sessions out of 2000 inflated their week-6 prompt past
    max_model_len and vLLM rejected the entire 800-call batch.
    """
    from demand_sim.experiment.run import _assistant_message
    cfg = _cfg(keep_reasoning_in_history=False)
    scratchpad = "x" * 11000
    raw = f"<think>{scratchpad}"          # opened, never closed: cut off by max_tokens
    parsed = parse_response(raw, UNITS)
    assert parsed.truncated and not parsed.answer_text.strip()

    msg = _assistant_message(cfg, parsed.raw, parsed.answer_text, parsed.reasoning)
    assert scratchpad not in msg["content"]
    assert len(msg["content"]) < 50

    # With the flag ON the scratchpad is kept, which is that flag's whole purpose.
    kept = _assistant_message(_cfg(keep_reasoning_in_history=True),
                              parsed.raw, parsed.answer_text, parsed.reasoning)
    assert scratchpad in kept["content"]


def test_reply_without_a_scratchpad_still_falls_back_to_raw():
    """The `raw` fallback must survive for its original case: a loose plain answer.

    A model that replies "160" with no scratchpad has empty answer_text for a
    completely different reason, and dropping that would blank its history.
    """
    from demand_sim.experiment.run import _assistant_message
    parsed = parse_response("160", UNITS)
    msg = _assistant_message(_cfg(keep_reasoning_in_history=False),
                             parsed.raw, parsed.answer_text, parsed.reasoning)
    assert msg["content"].strip() == "160"


def test_a_truncated_turn_keeps_later_prompts_small(tmp_path, monkeypatch):
    """End-to-end: a truncated week must not inflate the weeks after it.

    This is the shape that failed on C3 -- the leak is only visible once a session
    carries a truncated turn into the weeks that follow it.
    """
    from demand_sim.experiment import run as run_mod
    from demand_sim.experiment.backends import Backend, Reply

    class TruncatingBackend(Backend):
        """Answers normally except in week 2, where it is cut off mid-scratchpad."""

        def __init__(self):
            self.turn = 0

        def generate(self, conversations, seeds):
            self.turn += 1
            if self.turn == 2:
                return [Reply(text="<think>" + "y" * 9000, hit_token_limit=True)
                        for _ in conversations]
            return [Reply(text="<think>brief</think>\nANSWER: 100") for _ in conversations]

    monkeypatch.setattr(run_mod, "make_backend", lambda cfg: TruncatingBackend())
    out = tmp_path / "out"
    run(_cfg(n_trials=1, keep_reasoning_in_history=False), out)

    rows = [json.loads(l) for l in (out / "responses.jsonl").open()]
    assert any(r["truncated"] for r in rows), "the fixture never truncated"
    transcripts = [json.loads(l) for l in (out / "transcripts.jsonl").open()]
    worst = max(sum(len(m["content"]) for m in t["messages"]) for t in transcripts)
    assert worst < 4000, f"a truncated week leaked into the history: {worst} chars"


def test_c3_staging_folders_are_never_committed():
    """A tracked c3_resume/ makes the next C3 job of that config resume from stale rows;
    c3_judge/ is ~90 MB of staged copies. Both are uploaded to C3, so neither is ignored."""
    import shutil
    import subprocess
    from pathlib import Path

    import pytest

    root = Path(__file__).resolve().parents[1]
    if not shutil.which("git") or not (root / ".git").exists():
        pytest.skip("not a git checkout")
    tracked = subprocess.run(["git", "ls-files", "c3_resume", "c3_judge"], cwd=root,
                             capture_output=True, text=True, check=True).stdout
    assert not tracked, f"untrack it: git rm --cached -r c3_resume c3_judge\n{tracked}"


def test_every_run_matches_its_manifest_config():
    """Each run in results/runs.yaml was made by configs/<its name>.yaml, and the config
    it saved must agree with that file; every config has a run."""
    from pathlib import Path

    import yaml

    from demand_sim.experiment.run import config_differences
    from demand_sim.analysis.runs import REASONING, ROLES, load_runs

    root = Path(__file__).resolve().parents[1]
    runs = load_runs(root / "results")
    listed = {r.dir for r in runs}
    saved_runs = {p.parent.name for p in (root / "results").glob("*/config.yaml")}
    configs = {p.stem for p in (root / "configs").glob("*.yaml")}
    assert saved_runs == listed == configs, (saved_runs, listed, configs)

    for r in runs:
        assert r.reasoning in REASONING and r.role in ROLES, r.dir
        saved = yaml.safe_load((r.path / "config.yaml").read_text())
        cfg = ExperimentConfig.from_yaml(r.config)
        assert not config_differences(saved, dataclasses.asdict(cfg)), r.dir
        assert saved["model"]["name"] == r.model, r.dir
        assert saved["n_trials"] == cfg.n_trials, r.dir


def test_runs_yaml_lists_arms_in_figure_order():
    """Every figure lists arms in runs.yaml order, so the file must follow the rule:
    GPT before Qwen3, Qwen3 by size, and within one model native reasoning, then
    prompted, then none (so each thinking arm sits just above its control)."""
    from pathlib import Path

    from demand_sim.analysis.runs import load_runs

    runs = load_runs(Path(__file__).resolve().parents[1] / "results")
    rank = {"native": 0, "prompted": 1, "none": 2}
    assert [r.is_qwen for r in runs] == sorted(r.is_qwen for r in runs)
    qwen = [r for r in runs if r.is_qwen]
    assert [int(r.size[:-1]) for r in qwen] == sorted(int(r.size[:-1]) for r in qwen)
    models = list(dict.fromkeys(r.model for r in runs))
    assert [r.model for r in runs] == sorted((r.model for r in runs), key=models.index), \
        "a model's arms must be adjacent"
    for m in models:
        modes = [rank[r.reasoning] for r in runs if r.model == m]
        assert modes == sorted(modes), m


def test_config_extends_merges_mappings_and_replaces_lists(tmp_path):
    """A child config overrides only what it lists; nested blocks merge, lists replace."""
    from demand_sim.experiment.config import load_yaml

    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "b.yaml").write_text(
        "prices: [1, 2, 3]\nmodel: {name: a, temperature: 0.5}\n")
    (tmp_path / "child.yaml").write_text(
        "extends: base/b.yaml\nprices: [9]\nmodel: {name: b}\n")
    assert load_yaml(tmp_path / "child.yaml") == {
        "prices": [9], "model": {"name": "b", "temperature": 0.5}}


def test_decimal_answers_keep_their_fraction_and_round_half_up():
    """'ANSWER: 37.5' once parsed as 37; both decimal paths now agree and round half up."""
    assert parse_quantity("ANSWER: 37.5") == 38
    assert parse_quantity("ANSWER: 37.4") == 37
    assert parse_quantity("I'll buy 12.5 ounces") == 13  # Python's round() would give 12
    assert parse_quantity("ANSWER: 1,000") == 1000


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
