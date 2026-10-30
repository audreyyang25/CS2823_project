# C3 batch job: runs the experiment grid with offline vLLM on one GPU.
#   c3 deploy -f        # submit and stream logs
#   c3 pull <job-id>    # download results (everything written to $C3_ARTIFACTS_DIR)
project: llm-demand-curves
script: run.sh
hardware: l40           # 48 GB: fine for 7-14B models in bf16; use a100/h100 for ~30B+
time: "02:00:00"        # first run also downloads ~15 GB of weights

docker:
  image: vllm/vllm-openai:v0.10.1.1
  requires_accelerator: cuda
