#!/usr/bin/env bash
# Test the final ETPA model end to end, then (optionally) start the live demo.
#
#   GPUS="4 5 6 7" scripts/run_final.sh          # evaluate on both splits + check
#   DEMO_GPU=4 scripts/run_final.sh demo          # start the live demo only
#
# Each eval shard holds TWO copies of the 3B backbone (decisions and words are kept
# exactly as trained), ~20 GB per GPU: pick cards with that much free. The box is
# shared - check nvidia-smi first and never take a card someone else is filling.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh >/dev/null 2>&1 || true
export HF_HOME=/home/girish/hf_cache
PY=envs/fraudgen/bin/python
BUNDLE=checkpoints/etpa_final_v1

if [ "${1:-}" = "demo" ]; then
  CUDA_VISIBLE_DEVICES="${DEMO_GPU:?set DEMO_GPU to a free card}" \
    exec $PY webapp/live_demo.py --bundle "$BUNDLE" --port "${PORT:-8095}"
fi

[ -d "$BUNDLE" ] || $PY scripts/freeze_final.py
for sp in test test_unseen; do
  FINAL=1 GPUS="${GPUS:?set GPUS to free cards, e.g. \"4 5 6 7\"}" \
    scripts/eval_pipeline.sh "$BUNDLE" "ETPA final" "$sp" advice
  $PY scripts/check_final.py --split "$sp"
done
echo "[final] done. Results: results/RESULTS.md. The demo now shows these numbers."
