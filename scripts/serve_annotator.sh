#!/usr/bin/env bash
# Local annotator for the hybrid plan: an OpenAI-compatible vLLM server that
# scripts/build_v2.py talks to when SCA_BACKEND=local.
#
#   GPU=3 scripts/serve_annotator.sh            # serves on 127.0.0.1:${PORT:-8200}
#   SCA_BACKEND=local envs/fraudgen/bin/python scripts/build_v2.py --lang ko \
#       --out out/v2_ko --workers 24
#
# Same prompt as the Codex annotation; Qwen3 thinking is on and its reasoning is
# discarded before parsing (build_v2.ask_local). 32k context: the prompt is ~5-7k tokens
# and a thinking reply can run past 10k.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh >/dev/null 2>&1
exec env CUDA_VISIBLE_DEVICES="${GPU:?set GPU to a free card}" \
  "$SCA_ENV/bin/vllm" serve "${SCA_LOCAL_MODEL:-Qwen/Qwen3-32B-AWQ}" \
  --host 127.0.0.1 --port "${PORT:-8200}" --quantization awq \
  --max-model-len 32768 --gpu-memory-utilization "${GEN_GPU_UTIL:-0.88}" \
  --served-model-name "${SCA_LOCAL_MODEL:-Qwen/Qwen3-32B-AWQ}"
