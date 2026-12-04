#!/usr/bin/env bash
# User request 2026-11-25. After both main models finish (all5_s0 = STEPIN, the all-language
# model), on GPUs 0-3 only:
#  1. annotation-vs-model tables from the evaluation output (own action + advice per turn)
#  2. message-quality generation: every protective turn of the seen test split, 5 languages,
#     STEPIN writes the message for the reference action
#  3. the human-review subset (~10%, balanced over languages and actions) -> review page items
# Then writes runs/MSGQ_DONE; the Hindi resume waits for it. Upload to the Space is by hand.
cd "$(dirname "$0")/.."
source scripts/gpu_lib.sh
PY=envs/fraudgen/bin/python; LABEL=all5_s0; BUNDLE=checkpoints/etpa_final_$LABEL; G=runs/msgq_$LABEL
LOG=runs/after_main_models.log
say() { echo "[after $(date -u "+%m-%d %H:%M:%S")] $*" | tee -a "$LOG"; }
say "waiting for FINISHED all4_s0 + all5_s0"
until grep -q "FINISHED all4_s0" runs/train_all4_s0.log 2>/dev/null && grep -q "FINISHED all5_s0" runs/train_all5_s0.log 2>/dev/null; do sleep 600; done
until ! pgrep -u "$USER" -f "^bash scripts/train_lang_v2.sh" >/dev/null; do sleep 60; done
say "1. annotation-vs-model tables"
$PY scripts/build_review_vs_model.py --label $LABEL \
  --items-out results/model_vs_annotation/$LABEL/own_action_review_items.json >> "$LOG" 2>&1 || say "tables FAILED"
say "2. message generation on GPUs 0-3 ($BUNDLE)"
rm -rf runs/gpu_locks/0 runs/gpu_locks/1 runs/gpu_locks/2 runs/gpu_locks/3
claim_gpus $$ 0 1 2 3 || say "WARNING: could not lock GPUs 0-3"
for i in 0 1 2 3; do
  ( for L in en ko zh hi hi-en; do
      mkdir -p $G/$L
      CUDA_VISIBLE_DEVICES=$i $PY -u scripts/msg_quality_gen.py --bundle $BUNDLE --lang $L \
        --shard $i --shards 4 --out $G/$L/s$i.jsonl --resume >> $G/gpu$i.log 2>&1 || echo "FAIL $L s$i" >> $G/gpu$i.log
    done ) &
done
wait
grep -h "^FAIL" $G/gpu*.log && say "some generation shards FAILED - see $G/gpu*.log"
release_gpus 0 1 2 3
say "generated $(cat $G/*/s*.jsonl | wc -l) messages"
say "3. human-review subset -> webapp/review_static/items.json"
[ -f webapp/review_static/items.json.bak_annot_pairs ] || cp webapp/review_static/items.json webapp/review_static/items.json.bak_annot_pairs
$PY scripts/build_msg_review.py --gen $G --items-out webapp/review_static/items.json >> "$LOG" 2>&1 || say "subset FAILED"
touch runs/MSGQ_DONE
say "DONE (page items built, not uploaded)"
