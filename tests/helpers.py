"""Shared by the test modules: a small mock experiment and a reader for its rows."""

import json

from demand_sim.experiment.config import ExperimentConfig, ModelConfig, Persona, Units


PRICES = [3, 4, 5, 6, 8, 10]


UNITS = Units()


def mock_config(**kw):
    kw.setdefault("n_trials", 3)
    kw.setdefault("model", ModelConfig(backend="mock"))
    return ExperimentConfig(
        product="rice", units=UNITS, prices=PRICES, constant_price=6,
        personas={"low": Persona("low income", 12000), "high": Persona("high income", 200000)},
        **kw)


def read_rows(path):
    return sorted((json.loads(line) for line in (path / "responses.jsonl").open()),
                  key=lambda r: (r["session_id"], r["turn"]))
