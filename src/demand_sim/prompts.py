"""Prompt templates, adapted from prompt 2 of Gui and Toubia (2023)."""

from __future__ import annotations

import re

SYSTEM_TEMPLATE = (
    "You, AI, are a consumer with persona: {persona}. "
    "Your task is to act as a customer buying product {product}. "
    "Return only your decision as a single integer quantity to buy (e.g., 0, 1, 2, ...)."
)

FIRST_TURN_TEMPLATE = (
    "Please consider the product category: {category}. "
    "Suppose you see product {product} priced at ${price}. "
    "Given your income level, how many units would you like to purchase?"
)

LATER_TURN_TEMPLATE = (
    "Next week, you visit the store again. "
    "Product {product} is now priced at ${price}. "
    "Given your income level, how many units would you like to purchase now?"
)


def format_price(price: float) -> str:
    return f"{price:.2f}"


def system_prompt(persona: str, product: str) -> str:
    return SYSTEM_TEMPLATE.format(persona=persona, product=product)


def user_prompt(turn: int, price: float, product: str, category: str) -> str:
    """`turn` is 1-indexed. Single-turn sessions always use turn=1."""
    template = FIRST_TURN_TEMPLATE if turn == 1 else LATER_TURN_TEMPLATE
    return template.format(product=product, category=category, price=format_price(price))


_INT_RE = re.compile(r"-?\d+")


def parse_quantity(text: str) -> int | None:
    """Pull the first integer out of a model reply; None if there isn't a valid one."""
    # Strip any reasoning block that some open models emit before the answer.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = _INT_RE.search(text.replace(",", ""))
    if match is None:
        return None
    q = int(match.group())
    return q if q >= 0 else None
