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

**No Docker image. Use `python:` mode.** `.c3` points at `c3env/` (a `pyproject.toml` +
`uv.lock` pair, no virtualenv on disk); C3 builds that environment on a CPU worker that has
network and caches it across jobs. `c3env/` is deliberately separate from the repo's own
`pyproject.toml` because vLLM is linux-only and would break `pip install -e .` on macOS.
A custom image is not just unnecessary but impossible: **C3 refuses images over ~8 GB** with
`API error 409 (IMAGE_UNAVAILABLE)` (verified: 7.0 GB submits, 10.3 GB and 14.7 GB do not),
and vLLM's smallest official image is 10.3 GB. That error code is undocumented and names
neither size nor image.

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
