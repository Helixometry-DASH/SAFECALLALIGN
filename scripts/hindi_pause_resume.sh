#!/usr/bin/env bash
# User request 2026-11-24: the main 4-lang / 5-lang models go first. When the en/ko/zh
# release is written, PAUSE the hi+hi-en run (keep every finished stage), let
# gpu_queue.sh start the two main models on GPUs 0,1 and 2,3, and when both are finished
# RESUME the hi+hi-en run (train_lang.sh skips finished stages) - stopping it again before
# evaluation, as asked earlier. A stage that was cut mid-way is moved aside (never deleted)
# so it restarts cleanly: a partial DPO reference cache would otherwise be reused.
set -u
cd "$(dirname "$0")/.."
LOG=runs/hindi_pause_resume.log
say() { echo "[hindi-pr $(date -u "+%m-%d %H:%M:%S")] $*" | tee -a "$LOG"; }
S1=runs/etpa_sft_hindi; S2=runs/etpa_dpo_hindi; S1B=runs/etpa_advice_hindi
FINAL=checkpoints/etpa_final_hindi

stop_hindi() {
  for p in $(pgrep -u "$USER" -f "train_lang.sh hindi"); do kill "$p" 2>/dev/null; done
  for p in $(pgrep -u "$USER" -f "scripts/etpa_.*--lang hi,hi-en") \
           $(pgrep -u "$USER" -f "torchrun.*--lang hi,hi-en") \
           $(pgrep -u "$USER" -f "freeze_final.py.*etpa_dpo_hindi") \
           $(pgrep -u "$USER" -f "etpa_final.py --bundle $FINAL") \
           $(pgrep -u "$USER" -f "eval_pipeline.sh $FINAL"); do kill "$p" 2>/dev/null; done
  for i in $(seq 1 60); do pgrep -u "$USER" -f -- "--lang hi,hi-en" >/dev/null || break; sleep 5; done
  for p in $(pgrep -u "$USER" -f -- "--lang hi,hi-en"); do kill -9 "$p" 2>/dev/null; done
  sleep 5
}
set_aside_partial() {
  local ts; ts=$(date -u +%m%d_%H%M)
  if [ ! -f "$S1/heads.pt" ]; then
    say "stage 1 was cut mid-way: moving $S1 contents to $S1/partial_$ts"
    mkdir -p "$S1/partial_$ts"; find "$S1" -maxdepth 1 -mindepth 1 ! -name 'partial_*' -exec mv {} "$S1/partial_$ts/" \;
  elif [ ! -d "$S2/step50" ]; then
    say "stage 2 was cut mid-way: moving $S2 contents to $S2/partial_$ts"
    mkdir -p "$S2/partial_$ts"; find "$S2" -maxdepth 1 -mindepth 1 ! -name 'partial_*' -exec mv {} "$S2/partial_$ts/" \;
  elif [ ! -d "$S1B/adapter" ]; then
    say "stage 1b was cut mid-way: moving $S1B contents to $S1B/partial_$ts"
    mkdir -p "$S1B/partial_$ts"; find "$S1B" -maxdepth 1 -mindepth 1 ! -name 'partial_*' -exec mv {} "$S1B/partial_$ts/" \;
  elif [ -d "$FINAL" ] && [ ! -f "$FINAL/.complete" ] && ! ls "$FINAL"/* >/dev/null 2>&1; then
    mv "$FINAL" "${FINAL}_partial_$ts"
  fi
}

# ---- 1. pause when the release is written (or stop before evaluation if it ends first)
say "waiting for out/v3_reannot/RELEASE_WRITTEN"
until [ -f out/v3_reannot/RELEASE_WRITTEN ]; do
  if grep -q "^\[train-hindi .*\] evaluating" runs/train_hindi.log 2>/dev/null; then
    say "hindi run reached evaluation before the data was ready: stopping it there"; break
  fi
  sleep 20
done
if pgrep -u "$USER" -f "train_lang.sh hindi" >/dev/null; then
  say "pausing hindi run; stage log: $(grep '^\[train-hindi' runs/train_hindi.log | tail -1)"
  stop_hindi; set_aside_partial
fi
rm -rf runs/gpu_locks/0 runs/gpu_locks/1 runs/gpu_locks/2 runs/gpu_locks/3
say "hindi paused; GPUs 0-3 free for the main models"

# ---- 2. wait for both main models
until grep -q "FINISHED all4_s0" runs/train_all4_s0.log 2>/dev/null && \
      grep -q "FINISHED all5_s0" runs/train_all5_s0.log 2>/dev/null; do sleep 900; done
until ! pgrep -u "$USER" -f "train_lang_v2.sh" >/dev/null; do sleep 60; done
say "both main models finished; resuming hindi on GPUs 0-3"

# ---- 3. resume (finished stages are skipped), stop before evaluation
if [ -d "$FINAL" ]; then say "hindi model already frozen: $FINAL - nothing to resume"; exit 0; fi
setsid nohup scripts/train_lang.sh hindi hi,hi-en 0,1,2,3 29521 >> runs/train_hindi.nohup 2>&1 < /dev/null &
sleep 30
until grep -q "^\[train-hindi .*\] evaluating" runs/train_hindi.log || \
      ! pgrep -u "$USER" -f "train_lang.sh hindi" >/dev/null; do sleep 10; done
stop_hindi
say "hindi resumed run finished training; stopped before evaluation. model: $FINAL"
