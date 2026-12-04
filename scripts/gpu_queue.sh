#!/usr/bin/env bash
# Final-model queue: waits until the en/ko/zh v3 re-annotation is finished and written
# into the release, then starts each job on 2 free GPUs (two jobs side by side on 0-3) (any card nobody else
# is using), so several seeds train side by side whenever the box has room.
# Jobs: the 4-lang and the 5-lang model, seed 0 each.
#   setsid nohup scripts/gpu_queue.sh > runs/gpu_queue.nohup 2>&1 &
set -u
cd "$(dirname "$0")/.."
source scripts/gpu_lib.sh
PY=envs/fraudgen/bin/python
LOG=runs/gpu_queue.log
say() { echo "[queue $(date -u "+%m-%d %H:%M")] $*" | tee -a "$LOG"; }
# user 2026-11-24: one run each, seed 0 = the seed every earlier model used
JOBS=("all4 en,ko,zh,hi 0" "all5 en,ko,zh,hi,hi-en 0")

# ---- 1. re-annotation finished -> release
MARK=out/v3_reannot/RELEASE_WRITTEN
if [ ! -f "$MARK" ]; then
  while pgrep -u "$USER" -f "reannotate_v3.sh" >/dev/null; do sleep 600; done
  say "re-annotation runners finished: $(tail -qn1 out/v2_full/reannot_v3.log out/v2_ko/reannot_v3.log out/v2_zh/reannot_v3.log | tr '\n' ' ')"
  for x in "en out/v2_full" "ko out/v2_ko" "zh out/v2_zh"; do
    set -- $x
    $PY scripts/finalize_v3_release.py --lang $1 --src $2 --apply 2>&1 | tee -a "$LOG"
    $PY scripts/build_trajectories.py --lang $1 >> "$LOG" 2>&1 || { say "trajectories FAILED for $1"; exit 1; }
  done
  date -u > "$MARK"; say "release written"
fi

# ---- 2. launch jobs as GPUs free up
port=29531
for j in "${JOBS[@]}"; do
  set -- $j
  name="${1}_s${3}"
  if grep -q "FINISHED $name" "runs/train_$name.log" 2>/dev/null; then say "$name already finished"; continue; fi
  while true; do
    # the release is written: stop the GPU holder (scripts/hindi_handoff.sh) if it runs
    if [ -f runs/gpu_hold.pid ] && kill -0 "$(cat runs/gpu_hold.pid)" 2>/dev/null; then
      hp=$(cat runs/gpu_hold.pid); kill "$hp"
      while kill -0 "$hp" 2>/dev/null; do sleep 5; done
      sleep 20; say "GPU holder $hp stopped"
    fi
    read -r -a F <<< "$(free_gpus)"
    # user 2026-11-24: the two models side by side, 2 cards each (0,1 and 2,3); same
    # effective batch - grad-accum scales with the card count
    if [ "${#F[@]}" -ge 2 ]; then G="${F[0]} ${F[1]}"; else G=""; fi
    if [ -n "$G" ] && claim_gpus $$ $G; then break; fi
    sleep 300
  done
  gl=$(echo $G | tr ' ' ',')
  say "launch $name ($2) on GPUs $gl"
  setsid nohup scripts/train_lang_v2.sh "$1" "$2" "$gl" "$port" "$3" > "runs/train_$name.nohup" 2>&1 < /dev/null &
  port=$((port + 1))
  sleep 120      # let it take over the locks and load before looking for the next 4 cards
done
say "all jobs launched; waiting for them"
while pgrep -u "$USER" -f "train_lang_v2.sh" >/dev/null; do sleep 900; done
say "ALL FINISHED"
