#!/usr/bin/env bash
# Entry point for the C3 job (also runs locally on any CUDA box with vLLM installed).
# Override with env vars, e.g. CONFIG=configs/pilot.yaml MODEL=meta-llama/Llama-3.1-8B-Instruct
set -euo pipefail
cd "$(dirname "$0")"

# Which config the C3 job runs. This MUST be set here, in the file, because C3 has
# no way to pass an environment variable into a job: `CONFIG=... c3 deploy` only sets
# it in the local CLI process, and the job would silently fall back to the default.
# The CONFIG override below applies to local runs only.
ACTIVE_CONFIG="configs/smoke.yaml"   # <-- change to configs/pilot.yaml for the full run

CONFIG="${CONFIG:-$ACTIVE_CONFIG}"
OUT_ROOT="${C3_ARTIFACTS_DIR:-results}"
echo "config: $CONFIG"

# C3 uploads .env but does not load it; source it if present (e.g. HF_TOKEN for gated models).
if [[ -f .env ]]; then set -a; source .env; set +a; fi

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi || true

# Outbound network is PROVIDER-SPECIFIC, verified by probe on 2026-10-30:
#   nextgen: DNS, TCP and HTTPS to huggingface.co all work -> weights download in-job
#   crusoe:  DNS resolution fails entirely -> nothing can be fetched
# So .c3 pins provider: nextgen. If you ever switch provider, re-test egress first:
# on crusoe the model download will fail and the job will burn its time limit retrying.
# nextgen requires --storage=legacy, which gives no persistence between jobs, so the
# weights are re-downloaded every run (~6 GB for 3B) and the HF cache is left at its
# default under the temporary $HOME. Don't point it at /workspace expecting a cache:
# under legacy the workspace is a per-job upload, not a persistent filesystem.

# RESUMING / EXTENDING ON C3. A job starts with no storage from earlier jobs (legacy
# storage), so the previous job's results must travel up with the repo: after
# `c3 pull`, copy that job's run folder to c3_resume/<config name>/ (e.g.
# c3_resume/pilot/responses.jsonl) and deploy again. The job copies it into its
# artifacts dir and makes only the missing calls; raise n_trials in the config to
# extend. With no c3_resume/<config name>/ the job starts from scratch. The output
# folder name carries no timestamp, so every job of one config pulls to the same name.
NAME="$(basename "$CONFIG" .yaml)"
OUT="$OUT_ROOT/$NAME"
RESUME="c3_resume/$NAME"
if [[ -f "$RESUME/responses.jsonl" ]]; then
  echo "resuming from $RESUME ($(wc -l < "$RESUME/responses.jsonl") saved replies)"
fi
# run.py exits 1 if any call is still missing; the artifacts dir is written as it goes.
python3 -m demand_sim.run --config "$CONFIG" --out "$OUT" --resume-from "$RESUME"   ${MODEL:+--model "$MODEL"}
