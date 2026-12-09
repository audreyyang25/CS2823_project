"""Write judge_report.txt and judgements.csv from a run's judgements.jsonl (no GPU needed).

    python -m demand_sim.judging.judge_report results/gpt-4o-mini-cot
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..layout import output
from .judge import _excluded, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--in", dest="in_name", default="judgements.jsonl")
    args = parser.parse_args()

    import pandas as pd

    path = output(args.run_dir, "judgements.jsonl").with_name(args.in_name)
    report = summarize(path, _excluded(args.run_dir))
    output(args.run_dir, "judge_report.txt").write_text(report, encoding="utf-8")
    pd.read_json(path, lines=True).to_csv(output(args.run_dir, "judgements.csv"), index=False)
    print(report)
    print(f"\nwrote judgements.csv and judge_report.txt in {args.run_dir}")


if __name__ == "__main__":
    main()
