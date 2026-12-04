#!/usr/bin/env bash
# Phase B0 (CPU, ETPA features): calibration fix (tau_s0 tuned on Dev-select above the
# conformal bound) and a residual MLP adapter; TIPO and constrained GRPO G=8 get the same grid.
cd "$(dirname "$0")/.."; source env.sh
LOG=runs/stepin_v2/phase_b.log
say() { echo "[phaseB $(date -u "+%m-%d %H:%M:%S")] $*" | tee -a "$LOG"; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
run() { say "start $1"; python stepin_v2/train_head.py $2 --out runs/stepin_v2/$1 > runs/stepin_v2/$1.log 2>&1 && say "done $1" || say "FAILED $1"; }
F="--tune-s0 --epochs 12"
run b0_tipo "--method tipo $F" &
run b0_cgrpo_G8 "--method cgrpo --G 8 $F" &
run b0_tipo_mlp "--method tipo --mlp 64 $F" &
run b0_cgrpo_G8_mlp "--method cgrpo --G 8 --mlp 64 $F" &
wait; say "B0 finished"
