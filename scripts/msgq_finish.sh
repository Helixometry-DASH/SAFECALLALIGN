#!/usr/bin/env bash
# Finish message generation after GPUs 0/1 were taken by another user (shards 0/1 OOM'd on
# 28 Nov). Waits for the GPU-2/3 loops of after_main_models.sh, then runs shards 0 and 1 on
# GPUs 2 and 3 with --resume, then builds the review subset (step 3 of after_main_models.sh).
# Does NOT start the Hindi run: GPUs 0/1 are occupied, so that waits for the user.
cd "$(dirname "$0")/.."
source scripts/gpu_lib.sh
PY=envs/fraudgen/bin/python; LABEL=all5_s0; BUNDLE=checkpoints/etpa_final_$LABEL; G=runs/msgq_$LABEL
LOG=runs/after_main_models.log
say() { echo "[finish $(date -u "+%m-%d %H:%M:%S")] $*" | tee -a "$LOG"; }
say "waiting for shards 2/3 (GPUs 2,3) to finish all languages"
while pgrep -u "$USER" -f "msg_quality_gen.py --bundle $BUNDLE" >/dev/null; do sleep 60; done
say "running shards 0,1 on GPUs 2,3 (GPUs 0,1 are used by another user)"
claim_gpus $$ 2 3 || say "WARNING: could not lock GPUs 2,3"
for pair in "0 2" "1 3"; do
  set -- $pair; sh=$1; gpu=$2
  ( for L in en ko zh hi hi-en; do
      mkdir -p $G/$L
      CUDA_VISIBLE_DEVICES=$gpu $PY -u scripts/msg_quality_gen.py --bundle $BUNDLE --lang $L \
        --shard $sh --shards 4 --out $G/$L/s$sh.jsonl --resume >> $G/redo_s$sh.log 2>&1 || echo "FAIL $L s$sh" >> $G/redo_s$sh.log
    done ) &
done
wait
release_gpus 2 3
grep -h "^FAIL" $G/redo_s*.log $G/gpu2.log $G/gpu3.log && say "some shards FAILED - check logs"
say "generated $(cat $G/*/s*.jsonl | wc -l) messages"
say "3. human-review subset -> webapp/review_static/items.json"
[ -f webapp/review_static/items.json.bak_annot_pairs ] || cp webapp/review_static/items.json webapp/review_static/items.json.bak_annot_pairs
$PY scripts/build_msg_review.py --gen $G --items-out webapp/review_static/items.json >> "$LOG" 2>&1 || say "subset FAILED"
touch runs/MSGQ_DONE
say "DONE (page items built, not uploaded). Hindi run NOT started - waiting for the user."
