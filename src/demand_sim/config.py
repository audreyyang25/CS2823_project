"""Experiment configuration, loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    backend: str = "vllm"  # "vllm" | "openai" | "mock"
    name: str = "Qwen/Qwen2.5-7B-Instruct"
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 16
    # vLLM-only engine options (passed straight to vllm.LLM)
    vllm_kwargs: dict = field(default_factory=dict)
    # Extra kwargs for the chat template, e.g. {"enable_thinking": false} for Qwen3
    chat_template_kwargs: dict = field(default_factory=dict)
    # openai-backend only
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    max_concurrency: int = 16


@dataclass
class ExperimentConfig:
    name: str = "pilot"
    product: str = "a Labubu"
    category: str = "collectible designer toys"
    personas: dict[str, str] = field(default_factory=dict)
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
        return cls(model=model, **raw)
