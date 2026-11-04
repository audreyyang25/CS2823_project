"""LLM backends. Each takes a batch of conversations and returns one reply per conversation.

- vllm:   offline batched inference on the local GPU (what runs inside a C3 job).
- openai: any OpenAI-compatible endpoint (a `vllm serve` box, or a frontier API for validation).
- mock:   a fake consumer with a known demand curve, for testing the pipeline without a GPU.
"""

from __future__ import annotations

import math
import os
import random
import statistics
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import ExperimentConfig
from .prompts import _unit_re

Message = dict[str, str]

# Synthetic consumer used by MockBackend: quantity bought at the reference price,
# and the constant elasticity each persona responds with. Deliberately far apart so
# analyze.py recovering them is a real test, not realistic rice demand.
MOCK_REF_QUANTITY = {"low": 32.0, "high": 80.0}
MOCK_ELASTICITY = {"low": -2.0, "high": -0.5}


class Backend:
    def generate(self, conversations: list[list[Message]], seeds: list[int]) -> list[str]:
        raise NotImplementedError

    def generate_stream(
        self, conversations: list[list[Message]], seeds: list[int]
    ) -> Iterator[tuple[int, str | Exception]]:
        """Yield (index, reply) as each reply is ready, so run.py can save it at once.

        A reply may be an Exception for a call that failed on its own; the caller
        records the rest and leaves that call for a resumed run. The default
        yields only after the whole batch, which is right for vLLM (one GPU batch)
        and the mock.
        """
        yield from enumerate(self.generate(conversations, seeds))


class VLLMBackend(Backend):
    def __init__(self, cfg: ExperimentConfig):
        from vllm import LLM

        self.cfg = cfg.model
        self.llm = LLM(model=self.cfg.name, **self.cfg.vllm_kwargs)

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
    def __init__(self, cfg: ExperimentConfig):
        from openai import OpenAI

        self.cfg = cfg.model
        api_key = os.environ.get(self.cfg.api_key_env, "EMPTY")
        headers = {self.cfg.api_key_header: api_key} if self.cfg.api_key_header else None
        self.client = OpenAI(
            base_url=self.cfg.base_url,
            api_key=api_key,
            default_headers=headers,
            # The SDK backs off exponentially on 429 / 5xx / timeouts between attempts.
            max_retries=self.cfg.max_retries,
            timeout=self.cfg.timeout,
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
        replies = [""] * len(conversations)
        for i, reply in self.generate_stream(conversations, seeds):
            if isinstance(reply, Exception):
                raise reply
            replies[i] = reply
        return replies

    def generate_stream(self, conversations, seeds):
        pool = ThreadPoolExecutor(self.cfg.max_concurrency)
        futures = {pool.submit(self._one, c, s): i
                   for i, (c, s) in enumerate(zip(conversations, seeds))}
        try:
            for fut in as_completed(futures):
                try:
                    yield futures[fut], fut.result()
                except Exception as exc:  # retries exhausted: report, don't abort the batch
                    yield futures[fut], exc
        finally:
            # On Ctrl-C, drop queued calls instead of waiting for all of them to finish.
            pool.shutdown(wait=False, cancel_futures=True)


class MockBackend(Backend):
    """Constant-elasticity consumer: E[q] = q_ref * (P / P_ref) ** eps.

    The reference price is the median configured price level, so the mock recalibrates
    itself when the price grid changes units (dollars per toy -> cents per ounce).
    """

    def __init__(self, cfg: ExperimentConfig):
        self.units = cfg.units
        self.elicit_reasoning = cfg.elicit_reasoning
        self.ref_price = statistics.median(cfg.prices) if cfg.prices else 1.0
        self.price_re = _unit_re(cfg.units.price_aliases)

    def generate(self, conversations, seeds):
        replies = []
        for messages, seed in zip(conversations, seeds):
            rng = random.Random(seed)
            persona = "low" if "low income" in messages[0]["content"].lower() else "high"
            price = float(self.price_re.findall(messages[-1]["content"])[-1])
            eps = MOCK_ELASTICITY[persona]
            mean = MOCK_REF_QUANTITY[persona] * (price / self.ref_price) ** eps
            q = _poisson(rng, mean)

            if self.elicit_reasoning:  # exercise the chain-of-thought split
                replies.append(
                    f"<think>At {price:g} {self.units.price_phrase} and elasticity {eps}, "
                    f"{q} {self.units.quantity_unit} feels right.</think>\nANSWER: {q}"
                )
            else:
                replies.append(str(q))
        return replies


def _poisson(rng: random.Random, lam: float) -> int:
    """Knuth's algorithm, chunked so large means do not underflow exp(-lam).

    Valid because Poisson is infinitely divisible: summing draws over chunks of the
    mean gives a draw from the whole mean.
    """
    if lam <= 0:
        return 0
    k, left = 0, lam
    while True:
        step = min(left, 500.0)
        threshold, p = math.exp(-step), 1.0
        while p > threshold:
            p *= rng.random()
            k += 1
        k -= 1
        left -= step
        if left <= 0:
            return k


def make_backend(cfg: ExperimentConfig) -> Backend:
    backends = {"vllm": VLLMBackend, "openai": OpenAIBackend, "mock": MockBackend}
    if cfg.model.backend not in backends:
        raise ValueError(
            f"unknown backend {cfg.model.backend!r}; choose from {sorted(backends)}"
        )
    return backends[cfg.model.backend](cfg)
