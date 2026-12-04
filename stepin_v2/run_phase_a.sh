#!/usr/bin/env bash
# STEP-IN v2 Phase A: wait for the ETPA feature extraction (GPU 5), then train/evaluate the
# decision head variants on CPU (small, 4 at a time).
cd "$(dirname "$0")/.."
source env.sh
LOG=runs/stepin_v2/phase_a.log
say() { echo "[phaseA $(date -u "+%m-%d %H:%M:%S")] $*" | tee -a "$LOG"; }
say "waiting for feature extraction (runs/stepin_v2/extract.log: 'all done')"
until grep -q "all done" runs/stepin_v2/extract.log 2>/dev/null; do sleep 120; done
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
run() { say "start $1"; python stepin_v2/train_head.py $2 --out runs/stepin_v2/$1 > runs/stepin_v2/$1.log 2>&1 && say "done $1" || say "FAILED $1"; }
run etpa_head "--method none" &
run tipo "--method tipo" &
run cgrpo_G8 "--method cgrpo --G 8" &
run cgrpo_G32 "--method cgrpo --G 32" &
wait
run cgrpo_G4 "--method cgrpo --G 4" &
run cgrpo_G16 "--method cgrpo --G 16" &
run tipo_no_aux "--method tipo --no-aux" &
run tipo_no_tb "--method tipo --no-tb" &
wait
say "Phase A runs finished"
