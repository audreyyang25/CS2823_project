"""Prompt templates, adapted from prompt 2 of Gui and Toubia (2023)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .config import Persona, Units

SYSTEM_TEMPLATE = (
    "You, AI, are a consumer with persona: {persona}. "
    "Your task is to act as a customer buying product {product}. "
    "Return only your decision as a single integer number of {quantity_unit} to buy."
)

# Opt-in replacement (cfg.elicit_reasoning). It departs from Gui and Toubia (2023), so
# it is a separate treatment. Neither prompt gives an example answer: one anchored the
# answers on it.
SYSTEM_TEMPLATE_REASONING = (
    "You, AI, are a consumer with persona: {persona}. "
    "Your task is to act as a customer buying product {product}. "
    "First think through your decision briefly, then give your decision on its own "
    "final line as 'ANSWER: <integer number of {quantity_unit}>'."
)

FIRST_TURN_TEMPLATE = (
    "Please consider the product category: {category}. "
    "Suppose you see product {product} priced at {price} {price_phrase}. "
    "Given your income level, how many {quantity_unit} would you like to purchase?"
)

LATER_TURN_TEMPLATE = (
    "Next week, you visit the store again. "
    "Product {product} is now priced at {price} {price_phrase}. "
    "Given your income level, how many {quantity_unit} would you like to purchase now?"
)


def persona_text(persona: Persona, budget_scope: str | None = None) -> str:
    """Persona description plus its derived budget.

    The budget is stated as covering ALL household groceries on purpose. Saying it is
    available for the product under test would make the budget constraint binding on a
    single good, which forces unit elasticity by arithmetic and would measure the
    prompt rather than the model. `budget_scope` replaces "household groceries" for a
    product that is not a grocery (gasoline, say); None keeps the original wording.
    """
    return (
        f"{persona.description}. Your annual income is ${persona.annual_income:,.0f}, "
        f"giving you about ${persona.budget:,.0f} per {persona.budget_period} that must "
        f"cover ALL of your {budget_scope or 'household groceries'}, not just this one product"
    )


def format_price(price: float) -> str:
    """6.0 -> '6', 4.5 -> '4.5'. Cents read oddly with forced decimals."""
    return f"{price:g}"


def system_prompt(
    persona: str, product: str, units: Units, elicit_reasoning: bool = False
) -> str:
    if elicit_reasoning:
        return SYSTEM_TEMPLATE_REASONING.format(
            persona=persona, product=product, quantity_unit=units.quantity_unit,
        )
    return SYSTEM_TEMPLATE.format(
        persona=persona, product=product, quantity_unit=units.quantity_unit,
    )


def user_prompt(turn: int, price: float, product: str, category: str, units: Units) -> str:
    """`turn` is 1-indexed. Single-turn sessions always use turn=1."""
    template = FIRST_TURN_TEMPLATE if turn == 1 else LATER_TURN_TEMPLATE
    return template.format(
        product=product, category=category, price=format_price(price),
        price_phrase=units.price_phrase, quantity_unit=units.quantity_unit,
    )


_ANSWER_RE = re.compile(r"ANSWER\s*:?\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)
# A standalone integer: not part of a decimal and not preceded by '$'.
_INT_RE = re.compile(r"(?<![\d.$])(-?\d+)(?!\.?\d)")
# A reply that is nothing but one number, decimals included ("1.5", "3.5."). Products
# sold by the pound or gallon draw bare decimal replies, which _INT_RE skips by design.
_BARE_NUMBER_RE = re.compile(r"\A\s*(-?\d+(?:\.\d+)?)\s*\.?\s*\Z")
# Reasoning-model scratchpads. DeepSeek-R1 style replies can omit the opening tag,
# so an unmatched </think> counts as "everything before it was thinking".
_THINK_RE = re.compile(r"<(think|thinking|reasoning)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<(think|thinking|reasoning)>(.*)\Z", re.DOTALL | re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"\A(.*?)</(think|thinking|reasoning)>", re.DOTALL | re.IGNORECASE)


def _unit_re(words: list[str] | dict[str, float]) -> re.Pattern:
    """Matches a number followed by one of `words`, e.g. '32 oz' or '2 pounds'."""
    alts = "|".join(sorted(map(re.escape, words), key=len, reverse=True))
    return re.compile(rf"(\d+(?:\.\d+)?)\s*(?:{alts})\b", re.IGNORECASE)


@dataclass
class ParsedResponse:
    """One model reply, split into the number and the words around it."""

    quantity: int | None  # the decision in units.quantity_unit, or None if unusable
    reasoning: str  # scratchpad text: <think> blocks, plus prose before 'ANSWER:'
    answer_text: str  # the reply with scratchpad removed; what goes back into history
    raw: str  # the untouched reply
    truncated: bool  # a scratchpad was opened but never closed (hit max_tokens)
    quantity_from_reasoning: bool  # no number outside the scratchpad; low quality
    unit_mismatch: bool  # answered in another unit (e.g. pounds) and was converted
    has_answer_line: bool = False  # an explicit 'ANSWER: n' line was found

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


def _extract(text: str, units: Units) -> tuple[float | None, bool]:
    """Pull the decision out of `text`. Returns (quantity, unit_mismatch).

    Precedence matters here, because with prices as bare cents a naive "last integer"
    would read "I'll buy 32 ounces at 6 cents" as 6. So:
      1. an explicit 'ANSWER: n'
      2. a number attached to the quantity unit ('32 ounces', '32 oz')
      3. a number attached to a convertible unit ('2 pounds' -> 32), flagged
      4. a reply that is only a number, decimal or not ('1.5')
      5. the last integer that is not attached to a price word
    """
    text = text.replace(",", "")
    if match := _ANSWER_RE.search(text):
        return float(match.group(1)), False

    if found := _unit_re(units.quantity_aliases).findall(text):
        return float(found[-1]), False

    if units.convert_to_quantity:
        for alias, factor in sorted(units.convert_to_quantity.items(),
                                    key=lambda kv: -len(kv[0])):
            if found := _unit_re([alias]).findall(text):
                return float(found[-1]) * factor, True

    if match := _BARE_NUMBER_RE.match(text):
        return float(match.group(1)), False

    # Drop numbers that a price word follows, then take the last survivor.
    priced = {m.start(1) for m in _unit_re(units.price_aliases).finditer(text)}
    candidates = [m for m in _INT_RE.finditer(text) if m.start(1) not in priced]
    return (float(candidates[-1].group(1)), False) if candidates else (None, False)


def parse_response(text: str, units: Units | None = None) -> ParsedResponse:
    """Split a reply into quantity, reasoning, and the answer text."""
    units = units or Units()
    reasoning, remainder, truncated = split_reasoning(text)

    answer_text, prose = remainder, ""
    if match := _ANSWER_RE.search(remainder):
        # Prose before an explicit ANSWER: line is reasoning, not the answer.
        answer_text = remainder[match.start() :].strip()
        prose = remainder[: match.start()].strip()
    if prose:
        reasoning = f"{reasoning}\n{prose}".strip()

    quantity, mismatch = _extract(answer_text, units)
    from_reasoning = False
    if quantity is None and reasoning:
        quantity, mismatch = _extract(reasoning, units)
        from_reasoning = quantity is not None

    usable = quantity is not None and quantity >= 0
    return ParsedResponse(
        quantity=math.floor(quantity + 0.5) if usable else None,  # half up: 37.5 -> 38
        reasoning=reasoning,
        answer_text=answer_text,
        raw=text,
        truncated=truncated,
        quantity_from_reasoning=from_reasoning,
        unit_mismatch=mismatch and usable,
        has_answer_line=bool(_ANSWER_RE.search(answer_text)),
    )


def parse_quantity(text: str, units: Units | None = None) -> int | None:
    """Convenience wrapper: just the integer."""
    return parse_response(text, units).quantity
