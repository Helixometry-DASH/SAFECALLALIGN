#!/usr/bin/env bash
# User request 2026-11-24: train the hi+hi-en model (all 3 stages + freeze) but do NOT
# evaluate it now; stop it when it reaches evaluation, then keep GPUs 0-3 reserved with
# scripts/gpu_hold.py until the en/ko/zh release is written (gpu_queue.sh stops the
# holder and starts the 4-lang / 5-lang models).
set -u
cd "$(dirname "$0")/.."
source scripts/gpu_lib.sh
LOG=runs/hindi_handoff.log
say() { echo "[handoff $(date -u "+%m-%d %H:%M:%S")] $*" | tee -a "$LOG"; }
TP=$(pgrep -u "$USER" -f "train_lang.sh hindi" | head -1)
say "watching train_lang.sh hindi (pid $TP)"
until grep -q "^\[train-hindi .*\] evaluating" runs/train_hindi.log || ! kill -0 "$TP" 2>/dev/null; do sleep 5; done
# stop the run and anything its evaluation already started
kill "$TP" 2>/dev/null
sleep 2
for p in $(pgrep -u "$USER" -f "eval_pipeline.sh checkpoints/etpa_final_hindi") \
         $(pgrep -u "$USER" -f "etpa_final.py --bundle checkpoints/etpa_final_hindi"); do kill "$p" 2>/dev/null; done
sleep 10
say "hindi run stopped before evaluation; $(grep '^\[train-hindi' runs/train_hindi.log | tail -2 | tr '\n' ' ')"
ls -d checkpoints/etpa_final_hindi >/dev/null 2>&1 && say "frozen model: checkpoints/etpa_final_hindi" \
  || say "WARNING: checkpoints/etpa_final_hindi missing"
release_gpus 0 1 2 3
if [ -f out/v3_reannot/RELEASE_WRITTEN ]; then
  say "en/ko/zh release already written - not holding, the queue takes the GPUs"; exit 0
fi
CUDA_VISIBLE_DEVICES=0,1,2,3 setsid nohup envs/fraudgen/bin/python -u scripts/gpu_hold.py --gb 20 \
  >> runs/gpu_hold.log 2>&1 < /dev/null &
HP=$!
echo "$HP" > runs/gpu_hold.pid
claim_gpus "$HP" 0 1 2 3
say "holding GPUs 0-3 (gpu_hold.py pid $HP) until the release is written"
