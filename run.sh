#!/usr/bin/env bash
# Entry point for the C3 job (also runs locally on any CUDA box with vLLM installed).
# Each config writes results/<name>/, where <name> is its path under configs/ without
# .yaml (so smoke runs land in results/smoke/, apart from the real runs).
set -euo pipefail
cd "$(dirname "$0")"

# The configs this job runs, in order. C3 cannot pass an environment variable into a
# job (`CONFIGS=... c3 deploy` sets it only in the local CLI), so the choice lives here;
# the CONFIGS override below is for local runs.
#
# A thinking arm runs ONE config per job: the smoke scaled to ~2.0 h (4B), 4.3 h (8B)
# and 5.3 h (14B) against the 08:00:00 limit in .c3, and whether C3 collects the
# artifacts of a job killed at its limit is unverified. The direct (no-thinking) arms
# take minutes, so all three fit one job.
#   ACTIVE_CONFIGS="configs/smoke/qwen3-4b-think.yaml configs/smoke/qwen3-8b-think.yaml configs/smoke/qwen3-14b-think.yaml"
#   ACTIVE_CONFIGS="configs/qwen3-4b-think.yaml"
#   ACTIVE_CONFIGS="configs/qwen3-8b-think.yaml"
#   ACTIVE_CONFIGS="configs/qwen3-14b-think.yaml"
#   ACTIVE_CONFIGS="configs/qwen3-4b-direct.yaml configs/qwen3-8b-direct.yaml configs/qwen3-14b-direct.yaml"
#
# The product sweep (paper appendix): Qwen3-8B, thinking off, single-turn, one config
# per product, all in one job (the weights download once; see below). Smoke first:
#   ACTIVE_CONFIGS="configs/smoke/products/labubu.yaml configs/smoke/products/gasoline.yaml configs/smoke/products/eggs.yaml"
#   ACTIVE_CONFIGS="$(ls configs/products/*.yaml)"
ACTIVE_CONFIGS="configs/smoke/products/labubu.yaml configs/smoke/products/gasoline.yaml configs/smoke/products/eggs.yaml"

CONFIGS="${CONFIGS:-$ACTIVE_CONFIGS}"
OUT_ROOT="${C3_ARTIFACTS_DIR:-results}"
echo "configs: $CONFIGS"

# C3 uploads .env but does not load it; source it if present (e.g. HF_TOKEN for gated models).
if [[ -f .env ]]; then set -a; source .env; set +a; fi

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# The Python that has vLLM. C3 disabled `python:` environments on 2026-11-24 (409
# PYTHON_DISABLED), so a `docker:` job starts from a stock image and installs the locked
# c3env here (same block as judge.sh); nextgen jobs reach PyPI and GitHub. When an
# environment already provides vLLM, python3 imports it and this is skipped.
PY=python3
if ! python3 -c "import vllm" 2>/dev/null; then
  echo "--- installing c3env (uv.lock) in-job ---"
  python3 -m pip install --quiet uv
  export UV_PROJECT_ENVIRONMENT="$HOME/c3env-venv"
  python3 -m uv sync --project c3env --frozen --python 3.12
  PY="$UV_PROJECT_ENVIRONMENT/bin/python"
  "$PY" -c "import vllm; print('vllm', vllm.__version__)"
fi
nvidia-smi || true

# Outbound network is provider-specific (probed 2026-10-30): nextgen reaches
# huggingface.co, so weights download in-job; crusoe has no DNS at all. .c3 pins
# nextgen. nextgen requires --storage=legacy, which keeps nothing between jobs, so
# weights download on every run into the default HF cache under the temporary $HOME.

# Resuming on C3: a job starts with no storage from earlier jobs, so the previous
# job's rows travel up with the repo. After `c3 pull`, copy that run's folder to
# c3_resume/<name>/ (e.g. c3_resume/qwen3-8b-think/responses.jsonl) and deploy again;
# the job makes only the missing calls. Raise n_trials to extend a finished run.
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"

# The model a config loads, so weights are freed only when the next config needs a
# different one (the product sweep runs a dozen configs on one model).
model_of() {
  "$PY" -c 'import sys; from demand_sim.experiment.config import ExperimentConfig as C
print(C.from_yaml(sys.argv[1]).model.name)' "$1"
}

# Configs run in order and one failure does not stop the rest, so an out-of-memory
# 14B still leaves complete smaller runs. run.py exits 1 if any call is still
# missing; rows are flushed as they arrive, so partial results survive either way.
incomplete=""
config_list=($CONFIGS)  # split on spaces and newlines alike
for i in "${!config_list[@]}"; do
  config="${config_list[$i]}"
  name="${config#configs/}"
  name="${name%.yaml}"
  OUT="$OUT_ROOT/$name"
  RESUME="c3_resume/$name"
  echo "=================== $name ==================="
  if [[ -f "$RESUME/responses.jsonl" ]]; then
    echo "resuming from $RESUME ($(wc -l < "$RESUME/responses.jsonl") saved replies)"
  fi
  if "$PY" -m demand_sim.experiment.run --config "$config" --out "$OUT" --resume-from "$RESUME"; then
    echo "=== $name COMPLETE ==="
  else
    echo "=== $name INCOMPLETE (see above) ==="
    incomplete="$incomplete $name"
  fi
  # Legacy storage caches nothing between jobs, so free each model's weights before
  # the next, larger one, but keep them when the next config loads the same model.
  # Only on C3: locally this would delete a useful HF cache.
  next="${config_list[$((i + 1))]:-}"
  if [[ -n "${C3_ARTIFACTS_DIR:-}" && -n "$next" ]]       && [[ "$(model_of "$config")" != "$(model_of "$next")" ]]; then
    rm -rf "$HF_CACHE/hub" 2>/dev/null || true
  fi
done

echo
echo "results under $OUT_ROOT:"
ls -1 "$OUT_ROOT" 2>/dev/null || echo "  (none written)"
if [[ -n "$incomplete" ]]; then
  echo "INCOMPLETE:$incomplete"
  exit 1
fi
