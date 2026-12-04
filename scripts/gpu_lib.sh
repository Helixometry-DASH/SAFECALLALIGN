#!/usr/bin/env bash
# GPU claiming shared by train_lang_v2.sh and gpu_queue.sh.
# A card is FREE when no lock of ours holds it (runs/gpu_locks/<i>, pid inside, stale if
# the pid is dead) AND nobody else uses it (< 1 GB used, no compute process). We never
# use a card another user's process is on.
LOCKDIR="${LOCKDIR:-runs/gpu_locks}"
ALLOWED_GPUS="0 1 2 3"            # user 2026-11-24: only GPUs 0-3, nothing else
mkdir -p "$LOCKDIR"

gpu_locked() {   # $1 = index; true if a live lock holds it
  local d="$LOCKDIR/$1"
  [ -d "$d" ] || return 1
  local p; p=$(cat "$d/pid" 2>/dev/null)
  if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then return 0; fi
  rm -rf "$d"; return 1                       # stale lock of ours
}
gpu_idle() {     # $1 = index; true if nobody uses it
  local used; used=$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)
  local apps; apps=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | grep -c .)
  [ "$used" -lt 1000 ] && [ "$apps" -eq 0 ]
}
free_gpus() {    # prints free indices, space separated
  local out=""
  for g in $ALLOWED_GPUS; do gpu_locked "$g" || { gpu_idle "$g" && out="$out $g"; }; done
  echo $out
}
claim_gpus() {   # $1 = pid, rest = indices; all-or-nothing, returns 1 if any is taken
  local pid="$1"; shift; local got=()
  for g in "$@"; do
    if mkdir "$LOCKDIR/$g" 2>/dev/null; then echo "$pid" > "$LOCKDIR/$g/pid"; got+=("$g")
    else for x in "${got[@]}"; do rm -rf "$LOCKDIR/$x"; done; return 1; fi
  done
}
release_gpus() { for g in "$@"; do rm -rf "$LOCKDIR/$g"; done; }
