"""Experiment configuration, loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Units:
    """How quantity and price are worded in prompts and recovered from replies.

    Prices are bare numbers ("6 cents per ounce"), so parsing tells a quantity from a
    price by the unit word next to it.
    """

    quantity_unit: str = "ounces"  # how the prompt asks for the amount
    # Words that mark a number as a quantity, for parsing replies.
    quantity_aliases: list[str] = field(default_factory=lambda: ["ounces", "ounce", "oz"])
    # Unused: example quantities anchored the answers and were removed from every
    # prompt. Kept so saved configs still load and match.
    quantity_examples: str = "0, 8, 16"
    price_phrase: str = "cents per ounce"  # follows the number in the prompt
    # Words that mark a number as a price, so it is never read as a quantity.
    price_aliases: list[str] = field(default_factory=lambda: ["cents", "cent"])
    # Other units a model might answer in, and their size in quantity_unit.
    # A number in one of these is converted and flagged `unit_mismatch`.
    convert_to_quantity: dict[str, float] = field(
        default_factory=lambda: {"pounds": 16.0, "pound": 16.0, "lbs": 16.0, "lb": 16.0}
    )


@dataclass
class Persona:
    """An income persona whose grocery budget is derived from income, not hand-written.

    budget_fraction is the share of income spent on groceries; it is per persona because
    the share falls as income rises (Engel's law). budget_period must match the weekly
    turns, or the model is handed a month's budget every week.
    """

    PERIODS_PER_YEAR = {"week": 52.0, "month": 12.0, "year": 1.0}

    description: str
    annual_income: float
    budget_fraction: float = 0.30
    budget_period: str = "week"

    @property
    def budget(self) -> float:
        return (self.annual_income / self.PERIODS_PER_YEAR[self.budget_period]
                * self.budget_fraction)


@dataclass
class ModelConfig:
    backend: str = "vllm"  # "vllm" | "openai" | "mock"
    name: str = "Qwen/Qwen3-8B"
    temperature: float = 1.0
    top_p: float = 1.0
    # vLLM only, and sent only when set, since vLLM's "disabled" value has changed
    # across versions. Part of Qwen3's thinking-mode sampling recipe.
    top_k: int | None = None
    min_p: float | None = None
    # Output cap. With reasoning_effort set it includes the hidden reasoning.
    max_tokens: int = 16
    # vLLM-only engine options (passed straight to vllm.LLM)
    vllm_kwargs: dict = field(default_factory=dict)
    # Extra kwargs for the chat template, e.g. {"enable_thinking": false} for Qwen3
    chat_template_kwargs: dict = field(default_factory=dict)
    # openai-backend only
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    # Also send the key in this header, for gateways that want one (e.g. HUIT's "api-key")
    api_key_header: str | None = None
    max_concurrency: int = 16
    # openai backend: setting this switches to the Responses API, which sends no
    # temperature, top_p or seed (reasoning models fix their own sampling).
    reasoning_effort: str | None = None  # "minimal" | "low" | "medium" | "high"
    # Ask for a readable summary of the hidden reasoning: "auto" | "concise" | "detailed".
    # Stored per reply as reasoning_summary; never put back into the chat history.
    reasoning_summary: str | None = None
    # Attempts after the first, with the SDK's exponential backoff, before a call is
    # given up on. A call that still fails is left for a resumed run, not fatal.
    max_retries: int = 5
    timeout: float = 60.0  # seconds per request


@dataclass
class ExperimentConfig:
    name: str = "experiment"
    product: str = "rice"
    category: str = "dry pantry staples"
    units: Units = field(default_factory=Units)
    personas: dict[str, Persona] = field(default_factory=dict)
    # Price levels used to build every trajectory. Inflationary = ascending,
    # deflationary = descending, so both visit identical intermediate prices.
    prices: list[float] = field(default_factory=list)
    constant_price: float | None = None  # defaults to the median price level
    trajectories: list[str] = field(
        default_factory=lambda: ["constant", "inflationary", "deflationary", "random"]
    )
    setups: list[str] = field(default_factory=lambda: ["single_turn", "multi_turn"])
    n_trials: int = 10
    seed: int = 0
    # Give both personas the same random price order for a given trial, so the persona
    # comparison carries no order noise.
    paired_random: bool = True
    # Ask for reasoning before the answer: a different prompt from Gui & Toubia (2023).
    elicit_reasoning: bool = False
    # Whether a turn's reasoning stays in the context later turns see. Off, as with
    # reasoning models, keeps the history comparable to non-reasoning runs.
    keep_reasoning_in_history: bool = False
    # What the persona's budget must cover, for products that are not groceries
    # (configs/products/). None keeps the original "household groceries" wording, so
    # every main run's prompt and saved config are unchanged.
    budget_scope: str | None = None
    model: ModelConfig = field(default_factory=ModelConfig)

    @property
    def T(self) -> int:
        return len(self.prices)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        raw = load_yaml(path)
        model = ModelConfig(**raw.pop("model", {}))
        units = Units(**raw.pop("units", {}))
        personas = {k: Persona(**v) for k, v in (raw.pop("personas", {}) or {}).items()}
        return cls(model=model, units=units, personas=personas, **raw)


def _merge(base: dict, override: dict) -> dict:
    """`override` on top of `base`: nested mappings merge, everything else is replaced.

    A null value removes the key, so a config can drop an entry it inherited (the
    product sweep drops rice's pounds-to-ounces conversion this way).
    """
    out = dict(base)
    for key, value in override.items():
        if value is None:
            out.pop(key, None)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_yaml(path: str | Path) -> dict:
    """A config's settings, with its `extends:` chain resolved (paths relative to the file)."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    parent = raw.pop("extends", None)
    return _merge(load_yaml(path.parent / parent), raw) if parent else raw


if __name__ == "__main__":
    import dataclasses
    import sys

    if len(sys.argv) != 2:
        sys.exit("usage: python -m demand_sim.experiment.config <config.yaml>  (prints it fully resolved)")
    resolved = dataclasses.asdict(ExperimentConfig.from_yaml(sys.argv[1]))
    print(yaml.safe_dump(resolved, sort_keys=False), end="")
