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
script: run.sh
# a100-80gb-pcie, not l40, for the thinking arms. Two reasons, in order:
#  1. l40 returned `API error 503 (PROVIDER_UNAVAILABLE)` on nextgen (2026-11-07);
#     a100-80gb-pcie was the profile that was actually schedulable.
#  2. A thinking run is decode-bound, not weight-bound. Qwen3-14B is 29.5 GB, so on
#     a 48 GB L40 at gpu_memory_utilization 0.90 only ~13 GB is left for KV cache --
#     roughly 85K tokens, which at an 8192-token context throttles the batch vLLM can
#     keep in flight and so throttles the whole run. 80 GB leaves ~42 GB of KV cache
#     and keeps the batch wide. For the non-reasoning pilot (16 output tokens) l40
#     was the right call; for 2048 it is not.
hardware: a100-80gb-pcie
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
