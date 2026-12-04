#!/usr/bin/env bash
# Unseen test for every STEP-IN v2 head (no retraining: saved head + Dev-chosen thresholds).
#  1) ETPA-feature runs (Phase A, B0) once runs/stepin_v2/feat/test_unseen is extracted
#  2) streaming runs (bs_*) after Phase B: extract streaming test_unseen features on GPU 0 first
cd "$(dirname "$0")/.."; source env.sh
LOG=runs/stepin_v2/phase_b.log
say() { echo "[unseen $(date -u "+%m-%d %H:%M:%S")] $*" | tee -a "$LOG"; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ev() {   # run dir
  local d=runs/stepin_v2/$1
  local fl=$(python -c "
import json;x=json.load(open('$d/eval.json'))['args']
f=['--feat',x['feat']]+(['--mlp',str(x['mlp'])] if x.get('mlp') else [])+(['--no-aux'] if x.get('no_aux') else [])+(['--no-tb'] if x.get('no_tb') else [])
print(' '.join(f))")
  python stepin_v2/train_head.py --eval-only --eval-split test_unseen $fl --out $d > $d.unseen.log 2>&1 && say "unseen done $1" || say "unseen FAILED $1"
}
until grep -q "all done" runs/stepin_v2/extract_unseen.log 2>/dev/null; do sleep 120; done
say "ETPA unseen features ready"
until grep -q "B0 finished" $LOG; do sleep 60; done
for r in etpa_head tipo cgrpo_G4 cgrpo_G8 cgrpo_G16 cgrpo_G32 tipo_no_aux tipo_no_tb b0_tipo b0_cgrpo_G8 b0_tipo_mlp b0_cgrpo_G8_mlp; do ev $r & 
  [ $(jobs -r | wc -l) -ge 6 ] && wait -n; done; wait
until grep -q "streaming features extracted" $LOG; do sleep 120; done
BEST=$(python -c "import json;print(json.load(open('runs/stepin_v2/distill/best.json'))['best_epoch'])")
CUDA_VISIBLE_DEVICES=0 python stepin_v2/extract_stream.py --ckpt runs/stepin_v2/distill/ep$BEST --splits test_unseen > runs/stepin_v2/extract_stream_unseen.log 2>&1
say "streaming unseen features ready"
until grep -q "Phase B runs finished" $LOG; do sleep 60; done
for r in bs_head bs_tipo bs_cgrpo_G8 bs_tipo_mlp bs_cgrpo_G8_mlp; do ev $r & done; wait
say "unseen evaluation finished"
