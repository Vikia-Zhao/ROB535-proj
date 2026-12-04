#!/usr/bin/env bash
# Exact command of the Code-as-World-VL-4B server used by this project (OpenAI API on :8000).
# Start:  bash scripts/vllm_serve.sh        Stop: pkill -f "vllm serve weights/4b"
# CARLA and this server cannot share the 16 GB GPU: stop one before starting the other.
cd /home/haashim/Code-as-World || exit 1
LOG=${LOG:-/tmp/vllm-caw.log}
setsid nohup .venv/bin/vllm serve weights/4b --served-model-name code-as-world-4b \
  --chat-template code_as_world/templates/qwen3_5_no_think.jinja \
  --chat-template-content-format openai \
  --default-chat-template-kwargs '{"enable_thinking":false}' \
  --max-model-len 8192 --max-num-seqs ${MAX_SEQS:-4} --max-num-batched-tokens ${MAX_BATCHED:-6144} \
  --limit-mm-per-prompt '{"image":0,"video":1}' --enforce-eager \
  --gpu-memory-utilization 0.90 \
  --media-io-kwargs '{"video":{"num_frames":16,"fps":-1,"video_backend":"openpangu"}}' \
  --mm-processor-kwargs '{"do_sample_frames":false}' --mm-processor-cache-gb 0 \
  --generation-config vllm --allowed-local-media-path /home/haashim --port 8000 \
  >"$LOG" 2>&1 </dev/null &
echo "vLLM starting (log $LOG); waiting for /v1/models"
for _ in $(seq 1 120); do curl -sf localhost:8000/v1/models >/dev/null && { echo up; exit 0; }; sleep 3; done
echo "vLLM did not come up; see $LOG"; exit 1
