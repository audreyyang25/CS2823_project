"""Prompt templates, adapted from prompt 2 of Gui and Toubia (2023)."""

from __future__ import annotations

import re
from dataclasses import dataclass

SYSTEM_TEMPLATE = (
    "You, AI, are a consumer with persona: {persona}. "
    "Your task is to act as a customer buying product {product}. "
    "Return only your decision as a single integer quantity to buy (e.g., 0, 1, 2, ...)."
)

# Opt-in replacement for the last sentence of SYSTEM_TEMPLATE (cfg.elicit_reasoning).
# Deviates from Gui and Toubia (2023), so it is a separate treatment, not the default.
SYSTEM_TEMPLATE_REASONING = (
    "You, AI, are a consumer with persona: {persona}. "
    "Your task is to act as a customer buying product {product}. "
    "First think through your decision briefly, then give your decision on its own "
    "final line as 'ANSWER: <integer>' (e.g., ANSWER: 2)."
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


def system_prompt(persona: str, product: str, elicit_reasoning: bool = False) -> str:
    template = SYSTEM_TEMPLATE_REASONING if elicit_reasoning else SYSTEM_TEMPLATE
    return template.format(persona=persona, product=product)


def user_prompt(turn: int, price: float, product: str, category: str) -> str:
    """`turn` is 1-indexed. Single-turn sessions always use turn=1."""
    template = FIRST_TURN_TEMPLATE if turn == 1 else LATER_TURN_TEMPLATE
    return template.format(product=product, category=category, price=format_price(price))


# A standalone integer: not part of a decimal and not preceded by '$', so a price
# quoted back to us ("$27.50") is not mistaken for a quantity.
_INT_RE = re.compile(r"(?<![\d.$])(-?\d+)(?!\.?\d)")
_ANSWER_RE = re.compile(r"ANSWER\s*:?\s*(-?\d+)", re.IGNORECASE)
# Reasoning-model scratchpads. DeepSeek-R1 style replies can omit the opening tag,
# so an unmatched </think> counts as "everything before it was thinking".
_THINK_RE = re.compile(r"<(think|thinking|reasoning)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<(think|thinking|reasoning)>(.*)\Z", re.DOTALL | re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"\A(.*?)</(think|thinking|reasoning)>", re.DOTALL | re.IGNORECASE)


@dataclass
class ParsedResponse:
    """One model reply, split into the number and the words around it."""

    quantity: int | None  # the decision, or None if no usable integer was found
    reasoning: str  # scratchpad text: <think> blocks, plus prose before 'ANSWER:'
    answer_text: str  # the reply with scratchpad removed; what goes back into history
    raw: str  # the untouched reply
    truncated: bool  # a scratchpad was opened but never closed (hit max_tokens)
    quantity_from_reasoning: bool  # no number outside the scratchpad; treat as low quality

    @property
    def parse_ok(self) -> bool:
        return self.quantity is not None


def split_reasoning(text: str) -> tuple[str, str, bool]:
    """Return (reasoning, remainder, truncated) for explicit scratchpad tags."""
    parts, truncated = [], False

    def take(match: re.Match) -> str:
        parts.append(match.group(2).strip())
        return ""

    remainder = _THINK_RE.sub(take, text)
    if match := _THINK_OPEN_RE.search(remainder):  # opened, never closed
        parts.append(match.group(2).strip())
        remainder = remainder[: match.start()]
        truncated = True
    elif match := _THINK_CLOSE_RE.search(remainder):  # closed, never opened
        parts.append(match.group(1).strip())
        remainder = remainder[match.end() :]
    return "\n".join(p for p in parts if p), remainder.strip(), truncated


def parse_response(text: str) -> ParsedResponse:
    """Split a reply into quantity, reasoning, and the answer text.

    Precedence for the quantity: an explicit 'ANSWER: n', else the last integer in the
    post-scratchpad text, else (only if nothing survives the scratchpad) the last
    integer inside the reasoning. 'Last' rather than 'first' because a model that
    reasons in prose states the price before its decision.
    """
    reasoning, remainder, truncated = split_reasoning(text)

    answer_text, prose = remainder, ""
    if match := _ANSWER_RE.search(remainder):
        # Prose before an explicit ANSWER: line is reasoning, not the answer.
        answer_text = remainder[match.start() :].strip()
        prose = remainder[: match.start()].strip()
    if prose:
        reasoning = f"{reasoning}\n{prose}".strip()

    quantity = _last_int(answer_text)
    from_reasoning = False
    if quantity is None and reasoning:
        quantity, from_reasoning = _last_int(reasoning), True

    return ParsedResponse(
        quantity=quantity if quantity is not None and quantity >= 0 else None,
        reasoning=reasoning,
        answer_text=answer_text,
        raw=text,
        truncated=truncated,
        quantity_from_reasoning=from_reasoning and quantity is not None,
    )


def _last_int(text: str) -> int | None:
    """The decision integer in `text`: an explicit 'ANSWER: n' wins, else the last one."""
    text = text.replace(",", "")
    if match := _ANSWER_RE.search(text):
        return int(match.group(1))
    matches = _INT_RE.findall(text)
    return int(matches[-1]) if matches else None


def parse_quantity(text: str) -> int | None:
    """Convenience wrapper: just the integer."""
    return parse_response(text).quantity
