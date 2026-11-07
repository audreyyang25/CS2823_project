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

# The run to judge, as staged under c3_judge/ (see INPUT below), and the judge model.
ACTIVE_RUN="pilot-huit-paired-cot-4omini"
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
ACTIVE_LIMIT="200"

# JUDGING INPUT TRAVELS UP WITH THE REPO. `.c3ignore` excludes results/, so a judge job
# that read straight from results/ would upload with NO input and cheerfully judge zero
# rows. Stage the run instead, keeping the directory name:
#   mkdir -p c3_judge && cp -r results/<run-name> c3_judge/
# Only responses.jsonl and config.yaml are read. c3_judge/ is deliberately absent from
# .c3ignore and .gitignore for the same reason c3_resume/ is: ignoring it would silently
# feed the job nothing.
RUN="${RUN:-$ACTIVE_RUN}"
JUDGE="${JUDGE:-$ACTIVE_JUDGE}"
LIMIT="${LIMIT:-$ACTIVE_LIMIT}"    # local override only; on C3 see ACTIVE_LIMIT above
INPUT="c3_judge/$RUN"
OUT_ROOT="${C3_ARTIFACTS_DIR:-results}"
OUT="$OUT_ROOT/$RUN"

echo "run to judge: $RUN"
echo "judge model:  $JUDGE"
echo "rows:         ${LIMIT:-all}"

if [[ ! -f "$INPUT/responses.jsonl" ]]; then
  echo "ERROR: no $INPUT/responses.jsonl in the upload." >&2
  echo "       Stage it first:  mkdir -p c3_judge && cp -r results/$RUN c3_judge/" >&2
  exit 1
fi

# C3 uploads .env but does not load it; source it for HF_TOKEN (Llama 3 is gated).
if [[ -f .env ]]; then set -a; source .env; set +a; fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi || true

# judge.py writes its output alongside the run it judged, so the staged copy goes into
# the artifacts dir first -- that is the only directory C3 collects on exit. Copying
# rather than symlinking also means a pulled judgements.jsonl can be staged straight
# back into c3_judge/<run>/ to continue an interrupted pass: judge.py skips rows it has
# already labelled.
mkdir -p "$OUT"
cp "$INPUT/responses.jsonl" "$OUT/"
[[ -f "$INPUT/config.yaml" ]] && cp "$INPUT/config.yaml" "$OUT/"
[[ -f "$INPUT/judgements.jsonl" ]] && cp "$INPUT/judgements.jsonl" "$OUT/"

echo "=================== judging $RUN with $JUDGE ==================="
python3 -m demand_sim.judge "$OUT" --model "$JUDGE" --backend vllm \
  ${LIMIT:+--limit "$LIMIT"}

echo
echo "results under $OUT:"
ls -1 "$OUT"
