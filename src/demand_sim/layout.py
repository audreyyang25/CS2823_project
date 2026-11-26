"""Where each output of a run lives inside results/<run>/.

The run itself (config.yaml, responses.jsonl, transcripts.jsonl) stays at the top,
where resuming, judge staging and the manifest test read it. Everything derived from
it is grouped by topic; code asks `output()` for a path rather than spelling it out.
"""
from __future__ import annotations

from pathlib import Path

FOLDERS = {
    "demand": ["summary.csv"],  # plus every demand_curves*.png
    "elasticity": ["elasticities.csv", "arc_elasticities.csv", "tests.txt",
                   "first_exposure.txt", "weekly_elasticity.csv", "weekly_elasticity.png",
                   "transition_elasticity.csv", "transition_elasticity.png",
                   "elasticity_dynamics.txt", "spend_anchor.csv", "spend_anchor.txt"],
    "reasoning": ["reasoning.csv", "reasoning_quality.csv"],
    "judge": ["judgements.jsonl", "judgements.csv", "judge_report.txt"],
}
_FOLDER_OF = {name: folder for folder, names in FOLDERS.items() for name in names}


def folder_of(name: str) -> str:
    if name.startswith("demand_curves"):
        return "demand"
    try:
        return _FOLDER_OF[name]
    except KeyError:
        raise KeyError(f"{name!r} is not a known run output; add it to layout.FOLDERS") from None


def output(run_dir: Path, name: str, make: bool = False) -> Path:
    """The path of output `name` in `run_dir`; with make=True, its folder is created."""
    path = Path(run_dir) / folder_of(name) / name
    if make:
        path.parent.mkdir(parents=True, exist_ok=True)
    return path
