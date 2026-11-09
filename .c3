# C3 batch job: runs the experiment grid with offline-batched vLLM on one GPU.
#   c3 deploy -f --storage=legacy     # submit and stream logs (legacy is REQUIRED, see below)
#   c3 pull <job-id>                  # download results from $C3_ARTIFACTS_DIR
#
# No docker: block. python: mode builds c3env/uv.lock (vLLM 0.19.1 + torch 2.10.0,
# the newest pair built for CUDA 12 -- see c3env/pyproject.toml) on a
# C3 CPU worker and caches it, so nothing is built or downloaded locally. A custom
# image is also impossible here: vLLM's official image is 10.3 GB and C3 refuses
# images over ~8 GB with API error 409 (IMAGE_UNAVAILABLE).
#
# provider: nextgen is load-bearing, not a price optimisation. Probed 2026-10-30:
# nextgen jobs reach huggingface.co (so weights download in-job); crusoe jobs have
# no DNS at all. nextgen also happens to be cheaper: £0.95/hr vs £1.42 on crusoe.
# Trade-off: nextgen supports only legacy storage, so every deploy needs
# --storage=legacy and there is no persistent workspace to cache weights between jobs.
project: llm-demand-curves
script: judge.sh
# l40 is the ONLY profile that is both available and on a provider that can reach
# huggingface.co, so it is effectively forced, not chosen. `c3 list -al` on
# 2026-11-09 14:44Z:
#   nextgen l40              HIGH          £0.95   <- this one
#   nextgen a100-80gb-pcie   UNAVAILABLE   £1.28   GPU_OUT_OF_STOCK
#   nextgen h100-80gb        UNAVAILABLE   £2.37
#   crusoe  a100-80gb-pcie   MEDIUM        £1.90   no DNS: weights cannot download
#   crusoe  l40s             MEDIUM        £1.42   no DNS
#   nebius  h100-80gb        HIGH          £4.28   egress UNPROBED; 4.5x the price
#   nebius  l40s (8 shapes)  UNAVAILABLE
# Capacity here is transient in BOTH directions: l40 503'd on 2026-11-07 and a100
# was fine, then a100 went out of stock and l40 came back. Re-run `c3 list -al`
# before blaming a deploy failure on anything subtler, and do not hard-code a
# provider switch around one 503. nebius h100 is the only untried fallback if
# nextgen empties out entirely -- probing its egress costs a job, so it stays
# untried until it is actually needed.
#
# The cost of l40 over an 80 GB card is throughput, not feasibility. A thinking run
# is decode-bound; Qwen3-14B's 29.5 GB of weights leave ~14 GB for KV cache on a
# 48 GB card against ~42 GB on an 80 GB one, so vLLM keeps a narrower batch in
# flight. The configs answer that by not over-reserving context: max_model_len is
# 5120, measured rather than guessed (worst-case week-6 history is ~370 tokens, so
# even the smoke's 3072-token cap peaks near 3440), where the 8192 it replaced was
# more than 2x what the experiment can use. L40 is also the cheapest profile on the
# board, so a slower run on it is not necessarily a dearer one.
hardware: l40
# Raised from 04:00:00 for the thinking arms: 3 sizes x 6000 calls x ~hundreds of
# output tokens each is a far longer decode than the 7m47s the non-reasoning pilot
# took. Raising this is FREE -- C3 bills the time actually used, and the job exits
# when the ladder finishes. It is also insurance: whether $C3_ARTIFACTS_DIR is
# collected when a job is KILLED at its time limit is unverified (see the c3 skill),
# so a limit that bites could cost the whole run rather than just the tail.
time: "08:00:00"
provider: nextgen

python:
  project: ./c3env
