# C3 batch job: runs the configs listed in run.sh with offline-batched vLLM on one GPU.
#   c3 deploy -f --storage=legacy     # legacy storage is required on nextgen
#   c3 pull <job-id>                  # downloads $C3_ARTIFACTS_DIR
project: llm-demand-curves
script: run.sh            # judge.sh for an LLM-as-judge pass
# The only profile both in stock and on a provider that reaches huggingface.co.
# Capacity changes day to day: run `c3 list -al` before blaming a failed deploy on code.
hardware: l40
# Billed by time used; set high because a killed job may lose its artifacts.
time: "08:00:00"
# nextgen jobs can download weights; crusoe jobs have no DNS.
provider: nextgen

# C3 does not accept `python:` environments, so the job starts from a stock PyTorch image
# and run.sh / judge.sh install the locked c3env (vLLM 0.19.1, the newest built for the
# hosts' CUDA 12 driver). The vLLM image is unusable: its entrypoint swallows the script.
docker:
  image: pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel   # devel: vLLM compiles kernels with gcc; the runtime image has none
  requires_accelerator: cuda
