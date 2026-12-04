#!/usr/bin/env bash
# Annotate one non-English language to completion with Codex, the English recipe:
# gpt-6-luna (effort low) first, gpt-6.1-sol (effort medium) for the pairs luna exhausts,
# then the restraint top-up, validation and the anchor recompute. Evaluation splits
# go FIRST so the numbers the paper reports rest on Codex labels even if the quota
# never stretches to all of train.
#
#   scripts/finish_lang.sh ko        # log: out/v2_ko/finish.log
#
# Resumable and idempotent (build_v2 skips annotated pairs; the top-up only asks for
# missing records), and waits out quota resets. Pairs Codex never manages to annotate
# are left for the local-Qwen fallback (SCA_BACKEND=local), which is a separate,
# deliberate step - never automatic.
set -u
# v3 re-annotation (corrected text): copy of finish_lang.sh with the out dir and --src out/fix_v3 given.
L="${1:?lang}"; OUT_ARG="${2:?out dir}"
cd "$(dirname "$0")/.."
PY=envs/fraudgen/bin/python
OUT="$OUT_ARG"; SRC="out/v3_reannot/${L}_src.jsonl"
LOG="$OUT/reannot_v3.log"
mkdir -p "$OUT"
say() { echo "[finish-$L $(date -u "+%m-%d %H:%M:%S")] $*" | tee -a "$LOG"; }

quota_open() {
  out=$(timeout 180 "$HOME/.local/bin/codex" exec --skip-git-repo-check \
        -c sandbox_mode=read-only -c model_reasoning_effort=low \
        -m gpt-6-luna - <<< "reply with exactly: OK" 2>&1)
  ! grep -qiE "hit your usage limit|usage limit reached|usage limit\.|too many requests" <<< "$out"
}
wait_quota() {
  until quota_open; do say "quota spent, waiting 15m"; sleep 900; done
}
missing() {   # pairs of the given splits not yet annotated
  $PY - "$L" "$1" "$OUT" <<'PY'
import json, os, sys
L, splits = sys.argv[1], set(sys.argv[2].split(","))
sp = {}
for s in ("train", "val", "test", "test_unseen"):
    p = f"release/SAFECALLALIGN/{L}/{s}/index.jsonl"
    for l in open(p, encoding="utf-8"):
        sp[json.loads(l)["pair_id"]] = s
done = set()
cp = sys.argv[3] + "/calls.jsonl"
if os.path.exists(cp):
    done = {json.loads(l)["pair_id"] for l in open(cp, encoding="utf-8") if l.strip()}
print(sum(1 for p, s in sp.items() if s in splits and p not in done))
PY
}
annotate() {  # $1 = splits, $2 = rounds
  for round in $(seq 1 "$2"); do
    m=$(missing "$1"); [ "$m" -eq 0 ] && return
    wait_quota
    say "$1: $m pairs left (round $round) on gpt-6-luna/low"
    SCA_RAW_DIR="$OUT/raw_failed" $PY -u scripts/build_v2.py --lang "$L" --src "$SRC" --out "$OUT" \
      --splits "$1" --workers 4 --tries 3 >> "$OUT/run.log" 2>&1
  done
}
retry_sol() {
  wait_quota
  say "retrying exhausted pairs on gpt-6-luna/medium "
  SCA_RAW_DIR="$OUT/raw_failed_sol" $PY -u scripts/build_v2.py --lang "$L" --src "$SRC" --out "$OUT" \
    --retry-failed --model gpt-6-luna --effort medium  --workers 4 --tries 3 \
    >> "$OUT/run.log" 2>&1
}

# never two writers on the same files: let a run started by hand finish first
while pgrep -f "build_v2.py --lang $L " >/dev/null; do
  say "a build_v2 run for $L is active, waiting"; sleep 300
done

annotate test,test_unseen 6
retry_sol
annotate val,train 30
retry_sol
for r in 1 2 3; do
  wait_quota
  say "restraint top-up, pass $r"
  $PY -u scripts/topup_restraint.py --lang "$L" --src "$SRC" --out "$OUT" --workers 4 \
    --model gpt-6-luna --effort low >> "$OUT/run.log" 2>&1
done
say "validating"
$PY -u scripts/revalidate_v2.py --lang "$L" --src "$SRC" --out "$OUT" 2>&1 | tail -3 | tee -a "$LOG"
$PY -u scripts/recompute_anchors_v2.py --calls "$OUT/calls.jsonl" 2>&1 | tail -3 | tee -a "$LOG"
say "FINISHED: eval missing $(missing test,test_unseen), train/val missing $(missing val,train)"
