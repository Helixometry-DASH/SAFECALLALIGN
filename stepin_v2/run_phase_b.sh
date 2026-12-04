#!/usr/bin/env bash
# Phase B: after the streaming distillation (GPUs 0,1) finishes -> extract streaming features
# (GPU 0: train+devsel, GPU 1: calib+test), speed benchmark (GPU 1), then decision heads on CPU
# with the same grid for TIPO and constrained GRPO G=8.
cd "$(dirname "$0")/.."; source env.sh
LOG=runs/stepin_v2/phase_b.log
say() { echo "[phaseB $(date -u "+%m-%d %H:%M:%S")] $*" | tee -a "$LOG"; }
say "waiting for distillation"
until grep -q '"done": true' runs/stepin_v2/distill/log.jsonl 2>/dev/null; do sleep 120; done
BEST=$(python -c "import json;print(json.load(open('runs/stepin_v2/distill/best.json'))['best_epoch'])")
CK=runs/stepin_v2/distill/ep$BEST; say "distill done, best epoch $BEST"
CUDA_VISIBLE_DEVICES=0 python stepin_v2/extract_stream.py --ckpt $CK --splits train,devsel > runs/stepin_v2/extract_stream0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python stepin_v2/extract_stream.py --ckpt $CK --splits calib,test > runs/stepin_v2/extract_stream1.log 2>&1 &
wait; say "streaming features extracted"
CUDA_VISIBLE_DEVICES=1 python stepin_v2/bench_speed.py --ckpt $CK --n 40 > runs/stepin_v2/bench_speed.log 2>&1 && say "speed benchmark done" || say "speed benchmark FAILED" &
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
run() { say "start $1"; python stepin_v2/train_head.py $2 --out runs/stepin_v2/$1 > runs/stepin_v2/$1.log 2>&1 && say "done $1" || say "FAILED $1"; }
F="--feat runs/stepin_v2/feat_stream --tune-s0 --epochs 12"
run bs_head "--method none $F" &
run bs_tipo "--method tipo $F" &
run bs_cgrpo_G8 "--method cgrpo --G 8 $F" &
run bs_tipo_mlp "--method tipo --mlp 64 $F" &
run bs_cgrpo_G8_mlp "--method cgrpo --G 8 --mlp 64 $F" &
wait; say "Phase B runs finished"
