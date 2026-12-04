#!/usr/bin/env bash
# Unseen test, run ONCE after all seen-test Phase B work is finished (nothing is tuned on it):
# GPU 0: ETPA features (resumes from the calls already saved), GPU 1: streaming features;
# then every head is re-scored with its own Dev-chosen thresholds and epoch.
cd "$(dirname "$0")/.."; source env.sh
LOG=runs/stepin_v2/phase_b.log
say() { echo "[unseen $(date -u "+%m-%d %H:%M:%S")] $*" | tee -a "$LOG"; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ev() {
  local d=runs/stepin_v2/$1
  local fl=$(python -c "
import json;x=json.load(open('$d/eval.json'))['args']
f=['--feat',x['feat']]+(['--mlp',str(x['mlp'])] if x.get('mlp') else [])+(['--no-aux'] if x.get('no_aux') else [])+(['--no-tb'] if x.get('no_tb') else [])
print(' '.join(f))")
  python stepin_v2/train_head.py --eval-only --eval-split test_unseen $fl --out $d > $d.unseen.log 2>&1 && say "unseen done $1" || say "unseen FAILED $1"
}
say "queued: waits for the seen-test Phase B runs"
until grep -q "Phase B runs finished" $LOG; do sleep 120; done
BEST=$(python -c "import json;print(json.load(open('runs/stepin_v2/distill/best.json'))['best_epoch'])")
CUDA_VISIBLE_DEVICES=0 python stepin_v2/extract_etpa.py --splits test_unseen > runs/stepin_v2/extract_unseen.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python stepin_v2/extract_stream.py --ckpt runs/stepin_v2/distill/ep$BEST --splits test_unseen > runs/stepin_v2/extract_stream_unseen.log 2>&1 &
wait; say "unseen features ready"
for r in etpa_head tipo cgrpo_G8 b0_tipo b0_cgrpo_G8 b0_tipo_mlp b0_cgrpo_G8_mlp bs_head bs_tipo bs_cgrpo_G8 bs_tipo_mlp bs_cgrpo_G8_mlp; do
  ev $r & [ $(jobs -r | wc -l) -ge 6 ] && wait -n; done; wait
say "unseen evaluation finished"
