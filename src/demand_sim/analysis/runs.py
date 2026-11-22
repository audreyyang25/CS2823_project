"""The runs listed in results/runs.yaml, for code that compares them."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

REASONING = ("none", "prompted", "native")
ROLES = ("lead", "robustness", "control")


@dataclass(frozen=True)
class Run:
    dir: str
    model: str
    label: str
    reasoning: str
    role: str
    path: Path

    @property
    def config(self) -> Path:
        """The config that produced this run: configs/ shares the run's name."""
        return self.path.parents[1] / "configs" / f"{self.dir}.yaml"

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
    return [Run(dir=e["dir"], model=e["model"], label=e["label"], reasoning=e["reasoning"],
                role=e["role"], path=results / e["dir"])
            for e in entries]
