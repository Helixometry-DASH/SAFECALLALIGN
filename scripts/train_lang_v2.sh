#!/usr/bin/env bash
# train_lang.sh with (a) a SEED, (b) GPU locks, and (c) evaluation spread over every free
# card at that moment, not only the training cards. Same recipe and batch sizes.
#
#   scripts/train_lang_v2.sh all4 en,ko,zh,hi 0,1,2,3 29531 1
#   -> runs/etpa_{sft,dpo,advice}_all4_s1, checkpoints/etpa_final_all4_s1,
#      eval label "ETPA final all4_s1 [<lang>]" on test + test_unseen of EVAL_LANGS
#      (default: all five languages)
set -u
BASE="$1"; LANGS="$2"; GPUS="$3"; PORT="${4:-29530}"; SEED="${5:-0}"
EVAL_LANGS="${EVAL_LANGS:-en,ko,zh,hi,hi-en}"
cd "$(dirname "$0")/.."
source env.sh >/dev/null 2>&1
source scripts/gpu_lib.sh
NAME="${BASE}_s${SEED}"
N=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
TR="$SCA_ENV/bin/torchrun --nproc_per_node=$N --master_port=$PORT"
PY="$SCA_ENV/bin/python"
LOG="runs/train_$NAME.log"
say() { echo "[train-$NAME $(date -u "+%m-%d %H:%M")] $*" | tee -a "$LOG"; }
OWN=$(echo "$GPUS" | tr ',' ' ')
# the queue may already have claimed our cards for us (lock pid = queue); take them over
for g in $OWN; do mkdir -p "$LOCKDIR/$g"; echo $$ > "$LOCKDIR/$g/pid"; done
EXTRA=""
cleanup() { release_gpus $OWN $EXTRA; }
trap cleanup EXIT
run() { say "RUN $*"; CUDA_VISIBLE_DEVICES="$GPUS" "$@" >> "$LOG" 2>&1 || { say "FAILED: $*"; exit 1; }; }

S1=runs/etpa_sft_$NAME; S2=runs/etpa_dpo_$NAME; S1B=runs/etpa_advice_$NAME
FINAL=checkpoints/etpa_final_$NAME
mkdir -p "$S1" "$S2" "$S1B"
say "start: langs $LANGS, gpus $GPUS, seed $SEED"

[ -f "$S1/heads.pt" ] || run $TR scripts/etpa_sft.py --lang "$LANGS" --split train \
    --grad-accum $((32 / N)) --seed "$SEED" --out "$S1"
say "stage 1 done: $S1"
if [ ! -s "$S2/ref_train.jsonl" ] && [ ! -s "$S2/ref_train.jsonl.rank0" ]; then
  run $TR scripts/etpa_dpo.py --lang "$LANGS" --sft-run "$S1" --cache-ref "$S2/ref_train.jsonl" \
      --grad-accum $((64 / N)) --seed "$SEED" --out "$S2"
fi
[ -d "$S2/step50" ] || run $TR scripts/etpa_dpo.py --lang "$LANGS" --sft-run "$S1" \
    --ref-cache "$S2/ref_train.jsonl" --save-every 50 --steps 50 --grad-accum $((64 / N)) \
    --seed "$SEED" --out "$S2"
say "stage 2 done: $S2/step50"
[ -d "$S1B/adapter" ] || run $TR scripts/etpa_advice_sft.py --lang "$LANGS" --sft-run "$S1" \
    --grad-accum $((48 / N)) --seed "$SEED" --out "$S1B"
say "stage 1b done: $S1B"
[ -d "$FINAL" ] || run $PY scripts/freeze_final.py --action-run "$S2/step50" --stage1 "$S1" \
    --advice-run "$S1B" --out "$FINAL"

for L in $(echo "$EVAL_LANGS" | tr ',' ' '); do
  for SP in test test_unseen; do
    # borrow whatever else is free right now (released again after this split)
    EXTRA=""
    for g in $(free_gpus); do claim_gpus $$ "$g" && EXTRA="$EXTRA $g"; done
    CARDS="$OWN $EXTRA"
    say "evaluating $FINAL on $L/$SP over cards: $CARDS"
    FINAL=1 EVAL_LANG="$L" GPUS="$(echo $CARDS)" \
      scripts/eval_pipeline.sh "$FINAL" "ETPA final $NAME [$L]" "$SP" advice >> "$LOG" 2>&1 \
      || say "evaluation FAILED for $L/$SP"
    release_gpus $EXTRA; EXTRA=""
  done
done
say "FINISHED $NAME"
