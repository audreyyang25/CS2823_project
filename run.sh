#!/usr/bin/env bash
# Entry point for the C3 job (also runs locally on any CUDA box with vLLM installed).
# Override with env vars, e.g. CONFIG=configs/pilot.yaml MODEL=meta-llama/Llama-3.1-8B-Instruct
set -euo pipefail
cd "$(dirname "$0")"

# Which config the C3 job runs. This MUST be set here, in the file, because C3 has
# no way to pass an environment variable into a job: `CONFIG=... c3 deploy` only sets
# it in the local CLI process, and the job would silently fall back to the default.
# The CONFIG override below applies to local runs only.
# Pick ONE, and pick ACTIVE_MODELS below to match it -- a config and a ladder from
# different families is the one mistake this file cannot catch for you (run.py would
# happily run Qwen3 weights under the Qwen2.5 pilot's max_tokens: 16 and truncate
# every scratchpad). The Qwen3 configs need the Qwen3 ladder; pilot/smoke need Qwen2.5.
#   configs/smoke.yaml              8 calls, Qwen2.5, the original shakeout
#   configs/pilot.yaml              6000 calls x 3 sizes, Qwen2.5, no reasoning (DONE)
#   configs/smoke-qwen3.yaml        100 calls x 3 sizes, shakeout for the Qwen3 arm
#   configs/pilot-qwen3.yaml        6000 calls x 3 sizes, Qwen3 reasoning arm
#   configs/pilot-qwen3-nothink.yaml  ditto, thinking OFF -- its within-model control
ACTIVE_CONFIG="configs/pilot-qwen3-nothink.yaml"

# Model-size ladder, smallest first, all in one job so the container and environment
# overhead is paid once. Each size runs in its OWN python process (vLLM does not
# reliably free VRAM in-process) and gets its OWN output and resume directory --
# run.py refuses to combine rows from two different models in one directory, which is
# the right behaviour but means the per-model path below is load-bearing, not cosmetic.
# 48 GB L40 ceiling in bf16: 3B (6 GB), 7B (15 GB), 14B (30 GB) fit; 32B (66 GB) does not.
#
# Qwen2.5 ladder (no reasoning), for configs/pilot.yaml and configs/smoke.yaml:
#   ACTIVE_MODELS="Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct"
#
# Qwen3 ladder, for the smoke-qwen3 and pilot-qwen3 configs. These
# are the closest reasoning-capable Qwen sizes to the 3B/7B/14B ladder above --
# 4.02B / 8.19B / 14.77B, i.e. 8.0 / 16.4 / 29.5 GB in bf16, all still single-card.
# Qwen3 is also the newest Qwen generation that still ships all three: Qwen3.5 has
# 4B and 9B but no 14B, and Qwen3.8 dropped the lot. The sizes line up; the BASE
# MODEL does not: against the Qwen2.5 pilot this arm moves reasoning AND the base
# model, so report that confound rather than reading a difference as reasoning alone.
# Thinking is switched in the CONFIG (chat_template_kwargs), never here, so the ladder
# stays the same whether you are running the smoke or the full arm.
# THE THINKING ARM RUNS ONE SIZE PER JOB. Scaled from the smoke
# (job_1794236366413_9l3dx8), the full thinking ladder is ~11.7 h -- 4B 2.0 h, 8B
# 4.3 h, 14B 5.3 h -- against the 08:00:00 limit in .c3, and whether
# $C3_ARTIFACTS_DIR is collected when a job is KILLED at that limit is unverified,
# so a limit that bites could cost the whole run rather than just its tail. Deploy
# three times, moving the uncommented line down each time:
#ACTIVE_MODELS="Qwen/Qwen3-4B"
#ACTIVE_MODELS="Qwen/Qwen3-8B"
#ACTIVE_MODELS="Qwen/Qwen3-14B"
# Each job writes results/pilot-qwen3/Qwen-Qwen3-<size>/, so the three assemble into
# one run directory. The NO-THINKING control does NOT need splitting: ~16-token
# replies make it ~5 min of decode, so run all three sizes in one job with
# ACTIVE_CONFIG=configs/pilot-qwen3-nothink.yaml and the full ladder restored:
ACTIVE_MODELS="Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B"

CONFIG="${CONFIG:-$ACTIVE_CONFIG}"
MODELS="${MODEL:-$ACTIVE_MODELS}"   # MODEL=... runs a single size locally
OUT_ROOT="${C3_ARTIFACTS_DIR:-results}"
echo "config: $CONFIG"
echo "models: $MODELS"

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
# `c3 pull`, copy that job's run folder to c3_resume/<config name>/ and deploy again,
# keeping the per-model subfolders, e.g.
#   c3_resume/pilot/Qwen-Qwen2.5-3B-Instruct/responses.jsonl
# The job copies each into its artifacts dir and makes only the missing calls; raise
# n_trials in the config to extend (n_trials is a plumbing key, so existing rows are
# reused rather than resampled). With no c3_resume/<config name>/<model>/ that size
# starts from scratch. The output folder carries no timestamp, so every job of one
# config pulls to the same name.
NAME="$(basename "$CONFIG" .yaml)"
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"

# Sizes are attempted in order and one failure does NOT abort the ladder, so an
# out-of-memory 14B still leaves complete 3B and 7B runs. run.py exits 1 if any call
# is still missing, so `incomplete` below covers both a crash and a partial run; the
# artifacts dir is flushed per reply either way, so partial results survive.
incomplete=""
for model in $MODELS; do
  slug="${model//\//-}"
  OUT="$OUT_ROOT/$NAME/$slug"
  RESUME="c3_resume/$NAME/$slug"
  echo "=================== $model ==================="
  if [[ -f "$RESUME/responses.jsonl" ]]; then
    echo "resuming from $RESUME ($(wc -l < "$RESUME/responses.jsonl") saved replies)"
  fi
  if python3 -m demand_sim.run --config "$CONFIG" --out "$OUT" \
       --resume-from "$RESUME" --model "$model"; then
    echo "=== $model COMPLETE ==="
  else
    echo "=== $model INCOMPLETE (see above) ==="
    incomplete="$incomplete $model"
  fi
  # The ladder is ~51 GB of weights and legacy storage caches nothing between jobs,
  # so free each download before the next, larger, size. Guarded to the C3 job: on a
  # local machine this would delete a real, useful HuggingFace cache.
  if [[ -n "${C3_ARTIFACTS_DIR:-}" ]]; then
    rm -rf "$HF_CACHE/hub" 2>/dev/null || true
  fi
done

echo
echo "results under $OUT_ROOT/$NAME:"
ls -1 "$OUT_ROOT/$NAME" 2>/dev/null || echo "  (none written)"
if [[ -n "$incomplete" ]]; then
  echo "INCOMPLETE models:$incomplete"
  exit 1
fi
