"""Experiment configuration, loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Units:
    """How quantity and price are worded in prompts and recovered from replies.

    The pilot buys rice by weight: quantities are ounces, prices are cents per ounce.
    Because prices are now bare numbers ("6 cents per ounce") rather than "$6.00",
    reply parsing has to tell a quantity from a price by the unit word next to it.
    """

    quantity_unit: str = "ounces"  # how the prompt asks for the amount
    # Words that mark a number as a quantity, for parsing replies.
    quantity_aliases: list[str] = field(default_factory=lambda: ["ounces", "ounce", "oz"])
    # NOT USED BY ANY PROMPT since 2026-11-05: example quantities anchored answers in
    # both prompts and were removed. Kept only so existing configs still load.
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
    """A demographic cell. The monthly grocery budget is derived, not hand-written.

    budget_fraction is the share of monthly income allocated to groceries, and it is
    per-persona so it can differ between income brackets. 0.30 is the current default.
    Note Engel's law: the food share FALLS as income rises (~30% for low earners,
    ~10-15% for high earners), so holding 0.30 across both brackets overstates the
    high-income grocery budget. Set a lower fraction on the high persona to model that.


    budget_period must match the turn cadence. Each turn says "next week", so a
    MONTHLY budget hands the model a full month's money at every weekly visit --
    the 2026-10-30 run spent $120/week against a $300/month budget. Hence "week".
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
    name: str = "Qwen/Qwen2.5-7B-Instruct"
    temperature: float = 1.0
    top_p: float = 1.0
    # vLLM-only, and left unset (None) on every pre-2026-11-09 config so those runs
    # stay bit-identical and resumable: a key absent from a saved config.yaml reads
    # back as None, which config_differences() sees as unchanged. Qwen3's own model
    # card calls top_k=20, min_p=0 part of the thinking-mode recipe (with
    # temperature 0.6, top_p 0.95) and warns that greedy or under-truncated sampling
    # falls into endless repetition -- which here would burn max_tokens and truncate
    # the scratchpad, so these are correctness settings for that family, not tuning.
    top_k: int | None = None
    min_p: float | None = None
    # Output cap. For a reasoning model (reasoning_effort set) it is max_output_tokens
    # and INCLUDES the hidden reasoning, so it must be far above 16.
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
    # openai-backend reasoning models (gpt-5*, o-series). Setting reasoning_effort
    # switches to the Responses API: sends max_output_tokens and `reasoning`, and no
    # temperature/top_p/seed (reasoning models fix sampling). "minimal" did NO
    # reasoning on gpt-5-mini (probe, 2026-11-05); "low" is the cheapest that does.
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
    name: str = "pilot"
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
    # Random trajectories: give low and high income the SAME shuffle for a given trial
    # (mt-random-low-k and mt-random-high-k see one order), so persona comparisons in
    # the random condition are paired rather than carrying order noise. Runs saved
    # before this option existed were unpaired; resuming one keeps it unpaired.
    paired_random: bool = True
    # Ask for brief reasoning before the integer. Off by default to stay faithful to
    # Gui and Toubia (2023); needs a larger model.max_tokens when on.
    elicit_reasoning: bool = False
    # Whether a turn's reasoning stays in the context the later turns see. Off mirrors
    # standard reasoning-model practice (scratchpads are dropped between turns) and
    # keeps multi-turn history comparable to the non-reasoning runs.
    keep_reasoning_in_history: bool = False
    model: ModelConfig = field(default_factory=ModelConfig)

    @property
    def T(self) -> int:
        return len(self.prices)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text())
        model = ModelConfig(**raw.pop("model", {}))
        units = Units(**raw.pop("units", {}))
        personas = {k: Persona(**v) for k, v in (raw.pop("personas", {}) or {}).items()}
        return cls(model=model, units=units, personas=personas, **raw)
