"""The runs listed in results/runs.yaml, for code that compares them."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

REASONING = ("none", "prompted", "native")
ROLES = ("lead", "robustness", "control", "pilot")


@dataclass(frozen=True)
class Run:
    dir: str
    config: str
    model: str
    label: str
    reasoning: str
    role: str
    path: Path

    @property
    def is_qwen(self) -> bool:
        return self.model.startswith("Qwen/")

    @property
    def size(self) -> str | None:
        """Parameter count as written in the model name ('8B'), if it has one."""
        m = re.search(r"(\d+B)", self.model)
        return m.group(1) if m else None


def load_runs(results: Path) -> list[Run]:
    """Every run in `results`/runs.yaml, in file order."""
    entries = yaml.safe_load((results / "runs.yaml").read_text())["runs"]
    return [Run(dir=e["dir"], config=e["config"], model=e["model"], label=e["label"],
                reasoning=e["reasoning"], role=e["role"], path=results / e["dir"])
            for e in entries]


def compared_runs(results: Path) -> list[Run]:
    """The model arms the paper compares: everything but the early pilot."""
    return [r for r in load_runs(results) if r.role != "pilot"]
