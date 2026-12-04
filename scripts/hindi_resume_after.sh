#!/usr/bin/env bash
# Replaces the waiting half of hindi_pause_resume.sh (the pause already happened 11-24 14:41):
# resume the hi+hi-en run on GPUs 0-3 once the main models AND the message-quality job
# (after_main_models.sh -> runs/MSGQ_DONE) are done; stop it before evaluation.
set -u
cd "$(dirname "$0")/.."
LOG=runs/hindi_pause_resume.log
say() { echo "[hindi-pr $(date -u "+%m-%d %H:%M:%S")] $*" | tee -a "$LOG"; }
FINAL=checkpoints/etpa_final_hindi
say "now waiting for the main models and runs/MSGQ_DONE (message-quality job goes first)"
until [ -f runs/MSGQ_DONE ]; do sleep 600; done
until ! pgrep -u "$USER" -f "^bash scripts/train_lang_v2.sh" >/dev/null; do sleep 60; done
say "main models + message quality done; resuming hindi on GPUs 0-3"
if [ -d "$FINAL" ]; then say "hindi model already frozen: $FINAL - nothing to resume"; exit 0; fi
rm -rf runs/gpu_locks/0 runs/gpu_locks/1 runs/gpu_locks/2 runs/gpu_locks/3
setsid nohup scripts/train_lang.sh hindi hi,hi-en 0,1,2,3 29521 >> runs/train_hindi.nohup 2>&1 < /dev/null &
sleep 30
until grep -q "^\[train-hindi .*\] evaluating" runs/train_hindi.log || \
      ! pgrep -u "$USER" -f "^bash scripts/train_lang.sh hindi|^/bin/bash scripts/train_lang.sh hindi|train_lang.sh hindi hi" >/dev/null; do sleep 10; done
source <(sed -n '/^stop_hindi()/,/^}/p' scripts/hindi_pause_resume.sh)
stop_hindi
say "hindi resumed run finished training; stopped before evaluation. model: $FINAL"
