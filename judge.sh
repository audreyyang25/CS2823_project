#!/usr/bin/env bash
# C3 entry point for the LLM-as-judge pass over finished runs' reasoning.
# Deploy with `script: judge.sh` in .c3:  c3 deploy -f --storage=legacy
# A separate entry point from run.sh, so a judge job can never overwrite an experiment run.
set -euo pipefail
cd "$(dirname "$0")"

# What to judge. C3 cannot pass environment variables into a job, so these live here;
# the RUN/JUDGE/LIMIT/MAX_TOKENS overrides below are for local runs.
#
# Runs to judge, as staged under c3_judge/<run>/. Only runs with reasoning can be judged.
ACTIVE_RUN="gpt-5-mini-think-low gpt-4o-mini-cot qwen3-4b-think qwen3-8b-think qwen3-14b-think"
# An ungated mirror of meta-llama/Llama-3.1-8B-Instruct (identical shards).
ACTIVE_JUDGE="NousResearch/Meta-Llama-3.1-8B-Instruct"
# Rows per run, or empty for all. Start at 200 to check the judge's parse rate first.
ACTIVE_LIMIT=""
# The judge's output cap; at 400 tokens long judgements are truncated and fail to parse.
ACTIVE_MAX_TOKENS="900"

# The input travels up with the repo, because .c3ignore excludes results/:
#   python scripts/stage_judge.py <run> ...
# Only responses.jsonl and config.yaml are read; a staged judgements.jsonl resumes a pass.
RUNS="${RUN:-$ACTIVE_RUN}"
JUDGE="${JUDGE:-$ACTIVE_JUDGE}"
LIMIT="${LIMIT:-$ACTIVE_LIMIT}"
MAX_TOKENS="${MAX_TOKENS:-$ACTIVE_MAX_TOKENS}"
OUT_ROOT="${C3_ARTIFACTS_DIR:-results}"

echo "runs to judge: $RUNS"
echo "judge model:   $JUDGE"
echo "rows:          ${LIMIT:-all}"
echo "judge max_tokens: ${MAX_TOKENS:-400 (judge.py default)}"

# Check every staged input before paying for GPU time.
for RUN in $RUNS; do
  if [[ ! -f "c3_judge/$RUN/responses.jsonl" ]]; then
    echo "ERROR: no c3_judge/$RUN/responses.jsonl in the upload." >&2
    echo "       Stage it first:  python scripts/stage_judge.py $RUN" >&2
    exit 1
  fi
done

# C3 uploads .env but does not load it (HF_TOKEN, if the gated judge is used).
if [[ -f .env ]]; then set -a; source .env; set +a; fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# The Python that has vLLM: a stock image lacks it, so install the locked c3env in-job
# (same block as run.sh). Skipped when python3 already imports vllm.
PY=python3
if ! python3 -c "import vllm" 2>/dev/null; then
  echo "--- installing c3env (uv.lock) in-job ---"
  python3 -m pip install --quiet uv
  export UV_PROJECT_ENVIRONMENT="$HOME/c3env-venv"
  python3 -m uv sync --project c3env --frozen --python 3.12
  PY="$UV_PROJECT_ENVIRONMENT/bin/python"
  "$PY" -c "import vllm, pandas, statsmodels; print('vllm', vllm.__version__)"
fi
nvidia-smi || true

# judge.py writes next to the run it judges, so each staged run is copied into the
# artifacts dir, the only directory C3 collects.
ARM=0
for RUN in $RUNS; do
  # vLLM's engine is a subprocess whose GPU memory may not be freed immediately on
  # shutdown; wait before loading the next judge.
  if (( ARM++ )); then
    echo "--- draining GPU before the next run ---"
    sleep 45
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv || true
  fi
  INPUT="c3_judge/$RUN"
  OUT="$OUT_ROOT/$RUN"
  mkdir -p "$OUT"
  cp "$INPUT/responses.jsonl" "$OUT/"
  [[ -f "$INPUT/config.yaml" ]] && cp "$INPUT/config.yaml" "$OUT/"
  if [[ -f "$INPUT/judgements.jsonl" ]]; then  # resume a pass: judge.py skips these rows
    mkdir -p "$OUT/judge" && cp "$INPUT/judgements.jsonl" "$OUT/judge/"
  fi

  echo "=================== judging $RUN with $JUDGE ==================="
  # Labels are flushed per row, so a failed run keeps what it judged; carry on and
  # report at the end rather than let set -e end the job.
  if "$PY" -m demand_sim.judging.judge "$OUT" --model "$JUDGE" --backend vllm \
       ${MAX_TOKENS:+--max-tokens "$MAX_TOKENS"} ${LIMIT:+--limit "$LIMIT"}; then
    echo "=== $RUN JUDGED ==="
  else
    echo "=== $RUN FAILED (continuing; labels written so far are kept) ===" >&2
    FAILED="${FAILED:-} $RUN"
  fi

  echo
  echo "results under $OUT:"
  ls -1 "$OUT"
  echo
done

if [[ -n "${FAILED:-}" ]]; then
  echo "SOME RUNS FAILED:${FAILED}" >&2
  exit 1
fi
