"""Price trajectory patterns P = (P_1, ..., P_T)."""

from __future__ import annotations

import random
import statistics


def make_trajectory(
    pattern: str,
    prices: list[float],
    constant_price: float | None = None,
    rng: random.Random | None = None,
) -> list[float]:
    levels = sorted(prices)
    if pattern == "constant":
        p = constant_price if constant_price is not None else statistics.median(levels)
        return [p] * len(levels)
    if pattern == "inflationary":
        return levels
    if pattern == "deflationary":
        return levels[::-1]
    if pattern == "random":
        # Same price levels in shuffled order: decouples price from turn index,
        # which helps separate a "budget depletion over weeks" effect from price.
        shuffled = levels[:]
        (rng or random.Random()).shuffle(shuffled)
        return shuffled
    raise ValueError(f"unknown trajectory pattern: {pattern!r}")
