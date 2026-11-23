"""Stage runs for a C3 judge job: write c3_judge/<run>/responses.jsonl and config.yaml.

    python scripts/stage_judge.py gpt-5-mini-think-low qwen3-8b-think ...

.c3ignore keeps results/ out of the upload, so judge.sh reads its input from c3_judge/.
A run whose raw replies are not committed (the Qwen3 thinking arms) is rebuilt from its
reasoning.csv, which holds every reply; last week's price comes from the same chat's
previous turn. No judgements.jsonl is staged, so every reply is judged afresh.
c3_judge/ is never committed: delete it once the pass is pulled.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from demand_sim.analysis.analyze import load  # noqa: E402

FIELDS = ["session_id", "turn", "setup", "trajectory", "persona", "trial", "price",
          "prev_price", "quantity", "reasoning", "reasoning_summary", "reasoning_chars"]


def stage(name: str) -> Path:
    src, dst = ROOT / "results" / name, ROOT / "c3_judge" / name
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "config.yaml", dst / "config.yaml")
    if (src / "responses.jsonl").exists():
        shutil.copyfile(src / "responses.jsonl", dst / "responses.jsonl")
        return dst
    df = load(src)  # rebuilt from reasoning.csv, after checking it holds every reply
    prev = df[["session_id", "turn", "price"]].assign(turn=df.turn + 1)
    df = df.drop(columns=["prev_price"], errors="ignore").merge(
        prev.rename(columns={"price": "prev_price"}), on=["session_id", "turn"], how="left")
    df["trial"] = df.session_id.str.rsplit("-", n=1).str[1].astype(int)
    df["reasoning_summary"] = ""
    df = df.astype(object).where(df.notna(), None)
    # The merge leaves week 1 without a previous price, which makes the column float;
    # restore whole prices so the judge reads "10 cents", as it does for the other runs.
    df["prev_price"] = pd.Series([p if p is None or p % 1 else int(p) for p in df.prev_price],
                                 index=df.index, dtype=object)
    df[FIELDS].to_json(dst / "responses.jsonl", orient="records", lines=True)
    return dst


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for run in sys.argv[1:]:
        out = stage(run)
        n = sum(1 for _ in (out / "responses.jsonl").open(encoding="utf-8"))
        print(f"staged {out.relative_to(ROOT)} ({n} replies)")
