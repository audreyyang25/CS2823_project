---
name: c3
description: C3 GPU batch-job facts (probe-verified, not in C3's docs). Load before deploying or debugging a C3 job, or editing run.sh, c3env/, .c3, or the vLLM pin.
---

# C3

C3 (https://docs.cthree.cloud/) runs **batch GPU jobs, not a hosted inference API**, so real
inference means submitting a job that loads the model with vLLM in-process. `run.sh` is the
entry point and writes to `$C3_ARTIFACTS_DIR`, the only directory collected on exit.

Everything below was established by probe on 2026-10-30, costs real money to re-derive, and
is not in C3's docs. Do not "simplify" any of it without re-probing first.

**`python:` mode is gone; a stock image installs `c3env` in-job (2026-11-24).** Since that
day C3 refuses a `.c3` with a `python:` block: `409 (PYTHON_DISABLED)`, documented on
docs.cthree.cloud/errors as unsupported, with no word on whether it returns. `.c3` now runs
`docker: image: pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel` (the devel variant of C3's
documented example: bash, pip, and **gcc, which vLLM needs** — on the `-runtime` variant
the engine died compiling kernels with "Failed to find C compiler"), and the entry script installs the locked environment itself with
`uv sync --project c3env --frozen` into `$HOME/c3env-venv`, then runs that venv's Python.
`judge.sh` and `run.sh` both do this (`run.sh` untested on C3 so far; run a smoke config before a
full arm). `c3env/` (a `pyproject.toml` + `uv.lock` pair) stays separate from the repo's
own `pyproject.toml` because vLLM is linux-only and would break `pip install -e .` on macOS.
Probed the same day: nextgen jobs reach PyPI, GitHub and huggingface.co, which is what makes
the in-job install work. The image size limit has also changed: in 2026-10 **C3 refused
images over ~8 GB** with `409 (IMAGE_UNAVAILABLE)` (7.0 GB submitted, 10.3 and 14.7 GB did
not), but on 2026-11-24 the 10.3 GB `vllm/vllm-openai:v0.19.1` pulled fine. That image is
still unusable as is: C3 runs the script through the image's entrypoint, so `vllm` received
`/workspace/judge.sh` as an argument and exited. A derived image with `ENTRYPOINT []` and the
analysis packages would work, at the cost of building and publishing it.

**`provider: nextgen` is load-bearing.** nextgen jobs reach huggingface.co (DNS, TCP and HTTPS
all verified), so weights download in-job and nothing is uploaded. **crusoe jobs have no DNS
at all** — egress is provider-specific, so never generalise one provider's behaviour. The cost:
nextgen supports only legacy storage, so **every deploy needs `--storage=legacy`** and there is
no persistent workspace, meaning weights re-download each run. nextgen is also cheaper
(£0.95/hr vs £1.42). Pinning crusoe would require staging weights as a data resource and
running with `HF_HUB_OFFLINE=1`.

**vLLM is pinned to 0.19.1 by the host driver.** nextgen hosts have a CUDA 12.2 driver
(`found version 12020`). vLLM 0.20.0+ ships torch built for CUDA 13 and dies on load; 0.19.1
is the newest release whose torch (2.10.0) targets CUDA 12. Check `nvidia-*-cu12` vs `-cu13`
in `uv.lock` after any bump. vLLM 0.19.1 is API-compatible with `backends.py` (verified by
introspecting `LLM.chat` and `SamplingParams`).

**Hardware ceiling:** 80 GB is the largest profile and there are **no multi-GPU profiles**, so
`tensor_parallel_size > 1` is unavailable and Qwen2.5-72B (~145 GB in bf16) cannot run at all.
32B (65.5 GB) fits an 80 GB card.

**Resuming on C3 goes through the upload.** Legacy storage keeps nothing between jobs, so
`run.sh` passes `--resume-from c3_resume/<name>`, a folder the user stages from the last
`c3 pull`, and writes to `$C3_ARTIFACTS_DIR/<name>` (no timestamp), where `<name>` is the
config's path under `configs/` (e.g. `qwen3-8b-think`, `smoke/qwen3-8b-think`). A judge job
reads `c3_judge/<run>/` the same way (`scripts/stage_judge.py` writes it). Neither folder is
in `.gitignore` or `.c3ignore`: whether C3's upload honours `.gitignore` is unverified, and
ignoring them would silently send the job no input. A test fails instead if either is ever
committed. `.c3ignore` does exclude `job_*/`, so a pulled job is never uploaded again. Also
unverified: whether `$C3_ARTIFACTS_DIR` is collected when a job is killed at its `time:`
limit (rows are flushed as written, so a partial run survives if it is).

C3 cannot pass an environment variable into a job, so `run.sh` selects its configs from the
`ACTIVE_CONFIGS` variable in the file (and `judge.sh` its runs from `ACTIVE_RUN`).
`CONFIGS=... c3 deploy` sets it only in the local CLI and the job silently falls back to the
default.

`configs/smoke/` holds the shakeouts; run one on C3 before paying for a full arm.
