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
hardware: a100-80gb-pcie   # l40 and h100 both UNAVAILABLE on nextgen 2026-11-06; nextgen is the only provider with verified HF egress
time: "04:00:00"
provider: nextgen

python:
  project: ./c3env
