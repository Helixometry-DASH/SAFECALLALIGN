#!/usr/bin/env bash
# Calibration runs for the main ETPA models on GPUs 2,3 (GPUs 0,1 are used by another user).
# Waits for message generation (runs/MSGQ_DONE), then: 5-language model on the 100 calibration
# calls of each language + 4-language model on Hinglish's; then offline calibration + rescoring.
cd "$(dirname "$0")/.."
source scripts/gpu_lib.sh
PY=envs/fraudgen/bin/python; LOG=runs/calib_etpa/calib.log; mkdir -p runs/calib_etpa
say() { echo "[calib $(date -u "+%m-%d %H:%M:%S")] $*" | tee -a "$LOG"; }
say "waiting for message generation to finish (runs/MSGQ_DONE)"
until [ -f runs/MSGQ_DONE ]; do sleep 120; done
claim_gpus $$ 2 3 || say "WARNING: could not lock GPUs 2,3"
( for L in en zh hi; do CUDA_VISIBLE_DEVICES=2 $PY -u scripts/calib_etpa.py --bundle checkpoints/etpa_final_all5_s0 --lang $L \
      --out runs/calib_etpa/all5_s0/$L.jsonl >> $LOG 2>&1 || say "FAIL all5 $L"; done ) &
( for L in ko hi-en; do CUDA_VISIBLE_DEVICES=3 $PY -u scripts/calib_etpa.py --bundle checkpoints/etpa_final_all5_s0 --lang $L \
      --out runs/calib_etpa/all5_s0/$L.jsonl >> $LOG 2>&1 || say "FAIL all5 $L"; done
  CUDA_VISIBLE_DEVICES=3 $PY -u scripts/calib_etpa.py --bundle checkpoints/etpa_final_all4_s0 --lang hi-en \
      --out runs/calib_etpa/all4_s0/hi-en.jsonl >> $LOG 2>&1 || say "FAIL all4 hi-en" ) &
wait
release_gpus 2 3
say "calibration outputs done -> offline calibration + v2 rescoring"
$PY scripts/calibrate_v2.py >> $LOG 2>&1 || say "calibrate_v2 FAILED"
say "DONE"
