#!/usr/bin/env bash
# Entry point for the C3 job (also runs locally on any CUDA box with vLLM installed).
# Override with env vars, e.g. CONFIG=configs/pilot.yaml MODEL=meta-llama/Llama-3.1-8B-Instruct
set -euo pipefail
cd "$(dirname "$0")"

CONFIG="${CONFIG:-configs/pilot.yaml}"
OUT_ROOT="${C3_ARTIFACTS_DIR:-results}"

# C3 uploads .env but does not load it; source it if present (e.g. HF_TOKEN for gated models).
if [[ -f .env ]]; then set -a; source .env; set +a; fi

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi || true

# The vLLM image does not guarantee pyyaml; install it only if missing.
python3 -c "import yaml" 2>/dev/null || pip install --no-cache-dir pyyaml

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$OUT_ROOT/$(basename "$CONFIG" .yaml)-$STAMP"
python3 -m demand_sim.run --config "$CONFIG" --out "$OUT" ${MODEL:+--model "$MODEL"}
