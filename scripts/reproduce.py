"""Reproduce the repo's results from committed data, without calling any model.

    python scripts/reproduce.py check      # tests + a mock run end to end (~1 min)
    python scripts/reproduce.py analysis   # rebuild every run's outputs and every figure

`analysis` rewrites files under results/ in place, then prints `git status results/`,
so anything that no longer matches the committed version shows up there. A run whose
replies are not committed is skipped with a note. Rerunning the models themselves
costs money; README.md, "Rerunning the experiments", has those commands.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from demand_sim.analysis.runs import load_runs  # noqa: E402
from demand_sim.layout import output  # noqa: E402


def step(title: str, *args: str) -> bool:
    print(f"\n=== {title}", flush=True)
    return subprocess.run([sys.executable, *args], cwd=ROOT).returncode == 0


def check() -> bool:
    ok = step("tests", "-m", "pytest", "-q")
    with tempfile.TemporaryDirectory() as tmp:
        out = str(Path(tmp) / "mock")
        ok &= step("mock run (synthetic consumer, eps = -2 low / -0.5 high income)",
                   "-m", "demand_sim.experiment.run", "--config", "configs/gpt-4o-mini-direct.yaml",
                   "--out", out, "--backend", "mock", "--n-trials", "10")
        ok &= step("analyze the mock run", "-m", "demand_sim.analysis.analyze", out)
    return ok


def analysis() -> bool:
    ok, skipped = True, []
    for run in load_runs(ROOT / "results"):
        if not ((run.path / "responses.jsonl").exists()
                or output(run.path, "reasoning.csv").exists()):
            skipped.append(run.dir)
            continue
        ok &= step(f"analyze {run.dir}", "-m", "demand_sim.analysis.analyze", str(run.path))
        if output(run.path, "judgements.jsonl").exists():
            ok &= step(f"judge report {run.dir}", "-m", "demand_sim.judging.judge_report",
                       str(run.path))
    # The product sweep (appendix): not in runs.yaml, and its replies are committed.
    for path in sorted((ROOT / "results" / "products").glob("*/config.yaml")):
        ok &= step(f"analyze products/{path.parent.name}", "-m",
                   "demand_sim.analysis.analyze", str(path.parent))
    ok &= step("figures", "-m", "demand_sim.analysis.figures")
    if skipped:
        print(f"\nskipped (replies not committed; outputs kept as they are): "
              f"{', '.join(skipped)}\n  python scripts/raw_replies.py fetch  gets them from Zenodo")
    print("\n=== files that differ from the committed versions")
    subprocess.run(["git", "status", "--short", "results"], cwd=ROOT)
    return ok


if __name__ == "__main__":
    tasks = {"check": check, "analysis": analysis}
    if len(sys.argv) != 2 or sys.argv[1] not in tasks:
        sys.exit(__doc__)
    sys.exit(0 if tasks[sys.argv[1]]() else 1)
