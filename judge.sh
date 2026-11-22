#!/usr/bin/env bash
# C3 entry point for the LLM-as-judge pass over a finished run's chain of thought.
# Deploy with:  (set script: judge.sh in .c3)  c3 deploy -f --storage=legacy
#
# This is a SECOND entry point rather than a mode of run.sh, because C3 has no way to
# pass an environment variable into a job: the choice has to live in a file either way,
# and keeping the experiment's entry point untouched means a judge pass can never be
# mistaken for, or accidentally overwrite, an experiment run.
set -euo pipefail
cd "$(dirname "$0")"

# The run(s) to judge, as staged under c3_judge/ (see INPUT below), and the judge model.
# Space-separated, and a name may be a NESTED path: the Qwen3 arms are one directory per
# model size, so they are judged as a ladder in ONE job the way run.sh runs a model
# ladder. That is not just convenience -- each entry reloads the judge (~100 s), but a
# separate deploy would re-upload the staged responses.jsonl files (143 MB for the three
# thinking arms) and re-queue for each one.
#
# Only the THINKING arms can be judged. pilot-qwen3-nothink has no chain of thought by
# construction (its template pre-closes <think>, and the run logged 0/6000 replies
# carrying reasoning text), so judge_run would skip every row and label nothing.
ACTIVE_RUN="pilot-qwen3/Qwen-Qwen3-4B pilot-qwen3/Qwen-Qwen3-8B pilot-qwen3/Qwen-Qwen3-14B"
#ACTIVE_RUN="pilot-qwen3/Qwen-Qwen3-14B"
#ACTIVE_RUN="pilot-huit-gpt5mini-low/gpt-5-mini"
# Ungated mirror: all four shard sizes match meta-llama/Llama-3.1-8B-Instruct exactly,
# and it needs no HF_TOKEN, so the job cannot fail on a 401 and no secret has to be
# uploaded to C3. Switch to the gated original only if the paper needs that provenance:
#   ACTIVE_JUDGE="meta-llama/Llama-3.1-8B-Instruct"   # needs HF_TOKEN in .env
# Llama-3.3-70B-Instruct (141 GB) cannot run: 80 GB ceiling, no multi-GPU profiles.
ACTIVE_JUDGE="NousResearch/Meta-Llama-3.1-8B-Instruct"

# Rows to judge, or empty for all of them. THIS MUST BE SET HERE, in the file: C3 has
# no way to pass an environment variable into a job, so `LIMIT=200 c3 deploy` sets it
# only in the local CLI and the job would silently judge all 6000 rows instead. Start
# at 200 to measure the judge's JSON parse rate before paying for the full pass.
ACTIVE_LIMIT=""

# The judge's OWN output cap. Raised from judge.py's 400 default because a judgement cut
# off mid-JSON is exactly an unparseable one: across the three Qwen3 thinking arms every
# single truncated judgement also failed to parse, and truncation accounted for ALL of
# 8B's 146 and 14B's 83 failures (4B had 8 truncated of 16 failures, the other 8 being
# genuine format drift). So the 97.6% parse rate was a cap, not a judge that cannot read
# scratchpads -- raise it rather than rewriting the prompt, as judge_report.txt says.
# Re-judging is cheap and surgical: judge.py skips rows already in judgements.jsonl, so
# deleting just the unparsed rows from the staged file re-runs only those.
ACTIVE_MAX_TOKENS="900"

# JUDGING INPUT TRAVELS UP WITH THE REPO. `.c3ignore` excludes results/, so a judge job
# that read straight from results/ would upload with NO input and cheerfully judge zero
# rows. Stage the run instead, keeping the directory name:
#   mkdir -p c3_judge && cp -r results/<run-name> c3_judge/
# Only responses.jsonl and config.yaml are read. c3_judge/ is deliberately absent from
# .c3ignore and .gitignore for the same reason c3_resume/ is: ignoring it would silently
# feed the job nothing.
RUNS="${RUN:-$ACTIVE_RUN}"
JUDGE="${JUDGE:-$ACTIVE_JUDGE}"
LIMIT="${LIMIT:-$ACTIVE_LIMIT}"    # local override only; on C3 see ACTIVE_LIMIT above
MAX_TOKENS="${MAX_TOKENS:-$ACTIVE_MAX_TOKENS}"
OUT_ROOT="${C3_ARTIFACTS_DIR:-results}"

echo "runs to judge: $RUNS"
echo "judge model:   $JUDGE"
echo "rows:          ${LIMIT:-all}"
echo "judge max_tokens: ${MAX_TOKENS:-400 (judge.py default)}"

# Check EVERY staged input before loading the judge or paying for any GPU time: a typo
# in the third name should not surface an hour into the job, after two arms are done.
for RUN in $RUNS; do
  if [[ ! -f "c3_judge/$RUN/responses.jsonl" ]]; then
    echo "ERROR: no c3_judge/$RUN/responses.jsonl in the upload." >&2
    echo "       Stage it first:  mkdir -p c3_judge/$(dirname "$RUN") &&" \
         "cp -r results/$RUN c3_judge/$(dirname "$RUN")/" >&2
    exit 1
  fi
done

# C3 uploads .env but does not load it; source it for HF_TOKEN (Llama 3 is gated).
if [[ -f .env ]]; then set -a; source .env; set +a; fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi || true

# judge.py writes its output alongside the run it judged, so the staged copy goes into
# the artifacts dir first -- that is the only directory C3 collects on exit. Copying
# rather than symlinking also means a pulled judgements.jsonl can be staged straight
# back into c3_judge/<run>/ to continue an interrupted pass: judge.py skips rows it has
# already labelled.
ARM=0
for RUN in $RUNS; do
  # Let the GPU drain between arms. job_1794319890788_1meoxe judged 4B and 8B, then was
  # killed ~15 s into the THIRD engine init with no traceback -- a silent kill, not a
  # Python error, right after the 8B engine logged "Shutdown complete". Cause unproven;
  # the plausible one is that vLLM's EngineCore is a SUBPROCESS, so the parent exiting
  # does not guarantee its 90%-of-the-card allocation is already returned when the next
  # arm grabs 90% again. This is timing-sensitive rather than deterministic (arm 1 -> 2
  # survived), so a wait plus a visible nvidia-smi is the cheap mitigation; if it still
  # dies at arm 3, the reading is wrong and the next move is one job per arm, which
  # costs only the extra model loads.
  if (( ARM++ )); then
    echo "--- draining GPU before the next arm ---"
    sleep 45
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv || true
  fi
  INPUT="c3_judge/$RUN"
  OUT="$OUT_ROOT/$RUN"
  mkdir -p "$OUT"
  cp "$INPUT/responses.jsonl" "$OUT/"
  [[ -f "$INPUT/config.yaml" ]] && cp "$INPUT/config.yaml" "$OUT/"
  [[ -f "$INPUT/judgements.jsonl" ]] && cp "$INPUT/judgements.jsonl" "$OUT/"

  echo "=================== judging $RUN with $JUDGE ==================="
  # One arm failing must not cost the arms already judged: labels are flushed per row
  # into $OUT, which C3 collects on exit either way, so carry on to the next name and
  # report at the end rather than letting set -e kill the job.
  if python3 -m demand_sim.judge "$OUT" --model "$JUDGE" --backend vllm \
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
  echo "SOME ARMS FAILED:${FAILED}" >&2
  exit 1
fi
