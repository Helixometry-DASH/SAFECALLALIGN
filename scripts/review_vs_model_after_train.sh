#!/usr/bin/env bash
# After all5_s0 finishes (training + evaluation), build annotation-vs-model review items
# and the private comparison tables. Upload to the Space is done by hand after a check.
cd "$(dirname "$0")/.."
LOG=runs/review_vs_model.log
say() { echo "[rvm $(date -u "+%m-%d %H:%M:%S")] $*" | tee -a "$LOG"; }
say "waiting for FINISHED all5_s0"
until grep -q "FINISHED all5_s0" runs/train_all5_s0.log 2>/dev/null; do sleep 600; done
[ -f webapp/review_static/items.json.bak_annot_pairs ] || cp webapp/review_static/items.json webapp/review_static/items.json.bak_annot_pairs
envs/fraudgen/bin/python scripts/build_review_vs_model.py --label all5_s0 \
  --items-out webapp/review_static/items.json >> "$LOG" 2>&1 && say "BUILT (not uploaded yet)" || say "FAILED"
