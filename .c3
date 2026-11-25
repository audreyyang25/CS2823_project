# C3 batch job: runs the configs listed in run.sh with offline-batched vLLM on one GPU.
#   c3 deploy -f --storage=legacy     # legacy storage is required on nextgen
#   c3 pull <job-id>                  # downloads $C3_ARTIFACTS_DIR
# Why each setting is what it is: .claude/skills/c3/SKILL.md (established by probe).
project: llm-demand-curves
script: run.sh            # judge.sh for an LLM-as-judge pass
# The only profile both in stock and on a provider that reaches huggingface.co.
# Capacity changes day to day: run `c3 list -al` before blaming a failed deploy on code.
hardware: l40
# Billed by time used; set high because a killed job may lose its artifacts.
time: "08:00:00"
# nextgen jobs can download weights; crusoe jobs have no DNS.
provider: nextgen

# C3 refused `python:` environments from 2026-11-24 (409 PYTHON_DISABLED). The job now
# starts from the devel variant of C3's documented PyTorch image and run.sh / judge.sh install the locked c3env
# (vLLM 0.19.1) itself, which works because nextgen jobs reach PyPI and huggingface.co.
# The vLLM image itself is accepted but unusable: its entrypoint swallows the script.
# python:
#   project: ./c3env        # vLLM 0.19.1, the newest built for the hosts' CUDA 12 driver
docker:
  image: pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel   # devel: vLLM compiles kernels with gcc; the runtime image has none
  requires_accelerator: cuda
