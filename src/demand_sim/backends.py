"""LLM backends. Each takes a batch of conversations and returns one reply per conversation.

- vllm:   offline batched inference on the local GPU (what runs inside a C3 job).
- openai: any OpenAI-compatible endpoint (a `vllm serve` box, or a frontier API for validation).
- mock:   a fake consumer with a known demand curve, for testing the pipeline without a GPU.
"""

from __future__ import annotations

import math
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor

from .config import ModelConfig

Message = dict[str, str]


class Backend:
    def generate(self, conversations: list[list[Message]], seeds: list[int]) -> list[str]:
        raise NotImplementedError


class VLLMBackend(Backend):
    def __init__(self, cfg: ModelConfig):
        from vllm import LLM

        self.cfg = cfg
        self.llm = LLM(model=cfg.name, **cfg.vllm_kwargs)

    def generate(self, conversations, seeds):
        from vllm import SamplingParams

        params = [
            SamplingParams(
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                max_tokens=self.cfg.max_tokens,
                seed=seed,
            )
            for seed in seeds
        ]
        outputs = self.llm.chat(
            conversations,
            sampling_params=params,
            use_tqdm=True,
            chat_template_kwargs=self.cfg.chat_template_kwargs or None,
        )
        return [out.outputs[0].text for out in outputs]


class OpenAIBackend(Backend):
    def __init__(self, cfg: ModelConfig):
        from openai import OpenAI

        self.cfg = cfg
        self.client = OpenAI(
            base_url=cfg.base_url,
            api_key=os.environ.get(cfg.api_key_env, "EMPTY"),
        )

    def _one(self, messages, seed):
        extra = {}
        if self.cfg.chat_template_kwargs:
            extra["extra_body"] = {"chat_template_kwargs": self.cfg.chat_template_kwargs}
        resp = self.client.chat.completions.create(
            model=self.cfg.name,
            messages=messages,
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p,
            max_tokens=self.cfg.max_tokens,
            seed=seed,
            **extra,
        )
        return resp.choices[0].message.content or ""

    def generate(self, conversations, seeds):
        with ThreadPoolExecutor(self.cfg.max_concurrency) as pool:
            return list(pool.map(self._one, conversations, seeds))


class MockBackend(Backend):
    """Constant-elasticity consumer: E[q] = A * P^eps, eps = -2 (low income) or -0.5 (high)."""

    _price_re = re.compile(r"\$(\d+(?:\.\d+)?)")

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    def generate(self, conversations, seeds):
        replies = []
        for messages, seed in zip(conversations, seeds):
            rng = random.Random(seed)
            system = messages[0]["content"].lower()
            low = "low income" in system
            price = float(self._price_re.findall(messages[-1]["content"])[-1])
            eps, scale = (-2.0, 2.0 * 20**2) if low else (-0.5, 3.0 * 20**0.5)
            q = _poisson(rng, scale * price**eps)
            if "answer:" in system:  # mimic a reasoning model, to exercise the CoT split
                replies.append(f"<think>At ${price:.2f} with elasticity {eps}, "
                               f"{q} units feels right.</think>\nANSWER: {q}")
            else:
                replies.append(str(q))
        return replies


def _poisson(rng: random.Random, lam: float) -> int:
    threshold, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= threshold:
            return k
        k += 1


def make_backend(cfg: ModelConfig) -> Backend:
    backends = {"vllm": VLLMBackend, "openai": OpenAIBackend, "mock": MockBackend}
    if cfg.backend not in backends:
        raise ValueError(f"unknown backend {cfg.backend!r}; choose from {sorted(backends)}")
    return backends[cfg.backend](cfg)
