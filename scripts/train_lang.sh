#!/usr/bin/env bash
# Train one ETPA model end to end with the English final model's recipe, on any language
# or language mix, then freeze and evaluate it.
#
#   scripts/train_lang.sh ko  ko        0,1 29511     # Korean-only model on GPUs 0,1
#   scripts/train_lang.sh zh  zh        2,3 29512     # Chinese-only model
#   scripts/train_lang.sh all en,ko,zh  0,1,2,3 29513 # combined model
#
# Recipe = checkpoints/etpa_final_v1 (English): stage 1 SFT (effective batch 32), stage 2
# trajectory/event/contrast DPO from a cached reference (effective batch 64 units/step,
# step 50 kept, saves every 50), stage 1b advice SFT on the merged stage-1 base
# (effective batch 48). Batch sizes are scaled by the number of GPUs so every model sees
# the same updates as English regardless of how many cards it runs on.
# Resumable: each stage is skipped if its output already exists.
set -u
NAME="$1"; LANGS="$2"; GPUS="$3"; PORT="${4:-29510}"
cd "$(dirname "$0")/.."
source env.sh >/dev/null 2>&1
N=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
TR="$SCA_ENV/bin/torchrun --nproc_per_node=$N --master_port=$PORT"
PY="$SCA_ENV/bin/python"
LOG="runs/train_$NAME.log"
say() { echo "[train-$NAME $(date -u "+%m-%d %H:%M")] $*" | tee -a "$LOG"; }
run() { say "RUN $*"; CUDA_VISIBLE_DEVICES="$GPUS" "$@" >> "$LOG" 2>&1 || { say "FAILED: $*"; exit 1; }; }

S1=runs/etpa_sft_$NAME; S2=runs/etpa_dpo_$NAME; S1B=runs/etpa_advice_$NAME
FINAL=checkpoints/etpa_final_$NAME
mkdir -p "$S1" "$S2" "$S1B"

# ---- stage 1 (may already be running from a separate launch: wait for it)
while pgrep -f "etpa_sft.py --lang $LANGS --split train" >/dev/null; do
  say "stage 1 still training, waiting"; sleep 600
done
if [ ! -f "$S1/heads.pt" ]; then
  run $TR scripts/etpa_sft.py --lang "$LANGS" --split train --grad-accum $((32 / N)) --out "$S1"
fi
say "stage 1 done: $S1"

# ---- stage 2: reference cache, then DPO with saves every 50 steps
if [ ! -s "$S2/ref_train.jsonl" ] && [ ! -s "$S2/ref_train.jsonl.rank0" ]; then
  run $TR scripts/etpa_dpo.py --lang "$LANGS" --sft-run "$S1" --cache-ref "$S2/ref_train.jsonl" \
      --grad-accum $((64 / N)) --out "$S2"
fi
if [ ! -d "$S2/step50" ]; then
  run $TR scripts/etpa_dpo.py --lang "$LANGS" --sft-run "$S1" --ref-cache "$S2/ref_train.jsonl" \
      --save-every 50 --steps 50 --grad-accum $((64 / N)) --out "$S2"
fi
say "stage 2 done: $S2/step50"

# ---- stage 1b: advice
if [ ! -d "$S1B/adapter" ]; then
  run $TR scripts/etpa_advice_sft.py --lang "$LANGS" --sft-run "$S1" --grad-accum $((48 / N)) --out "$S1B"
fi
say "stage 1b done: $S1B"

# ---- freeze (same layout as etpa_final_v1) and evaluate on every language it covers
[ -d "$FINAL" ] || run $PY scripts/freeze_final.py --action-run "$S2/step50" --stage1 "$S1" \
    --advice-run "$S1B" --out "$FINAL"
for L in $(echo "$LANGS" | tr ',' ' '); do
  for SP in test test_unseen; do
    say "evaluating $FINAL on $L/$SP"
    FINAL=1 EVAL_LANG="$L" GPUS="$(echo "$GPUS" | tr ',' ' ')" \
      scripts/eval_pipeline.sh "$FINAL" "ETPA final $NAME [$L]" "$SP" advice >> "$LOG" 2>&1 \
      || say "evaluation FAILED for $L/$SP"
  done
done
say "FINISHED $NAME"
