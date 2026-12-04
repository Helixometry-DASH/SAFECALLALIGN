#!/usr/bin/env bash
# Carry the v2 pipeline to completion across however many quota windows it takes.
#
# Every stage here is resumable and idempotent: build_v2 skips pairs already in
# calls.jsonl, topup_restraint only asks for records that are missing, and the anchor
# recompute derives from the event ledger. So the loop can be interrupted at any point
# and simply restarted. It exists because the remaining work spans a quota reset, and
# waiting out a reset by hand costs a window's worth of idle time.
set -u
cd "$(dirname "$0")/.."
SP="${SCA_SCRATCH:-/tmp}"
LOG="$SP/finish_v2.log"
MODEL="${SCA_MODEL:-gpt-6.1-sol}"
EFFORT="${SCA_EFFORT:-medium}"

say() { echo "[finish $(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

missing() {
  python3 - <<'PY'
import json
p = {json.loads(l)["pair_id"]
     for l in open("out/v2_full/calls.jsonl", encoding="utf-8") if l.strip()}
print(2046 - len(p))
PY
}

short_restraint() {
  python3 - <<'PY'
import collections, json
pr = [json.loads(l) for l in open("out/v2_full/preferences.jsonl", encoding="utf-8")
      if l.strip()]
by = collections.defaultdict(lambda: [set(), set()])
for p in pr:
    if "restraint" in (p.get("decision_points") or []):
        by[p["pair_id"]][1].add(p["turn"])
    elif p.get("variant") == "fraud":
        by[p["pair_id"]][0].add(p["turn"])
print(sum(len(f - r) for f, r in by.values()))
PY
}

quota_open() {
  out=$(timeout 180 "$HOME/.local/bin/codex" exec --skip-git-repo-check \
        -c sandbox_mode=read-only -c model_reasoning_effort=low \
        -m gpt-6-luna - <<< "reply with exactly: OK" 2>&1)
  ! grep -qiE "hit your usage limit|usage limit reached|usage limit\.|too many requests" <<< "$out"
}

for round in $(seq 1 40); do
  if ! quota_open; then
    say "round $round: quota still spent, waiting 15m"
    sleep 900
    continue
  fi
  m=$(missing); r=$(short_restraint)
  say "round $round: $m pairs missing, $r restraint records short"
  if [ "$m" -eq 0 ] && [ "$r" -eq 0 ]; then
    say "nothing left to annotate"
    break
  fi
  if [ "$m" -gt 0 ]; then
    say "annotating $m remaining pairs on $MODEL/$EFFORT"
    SCA_RAW_DIR="$SP/raw_finish" python3 -u scripts/build_v2.py --out out/v2_full \
      --workers 4 --tries 3 --model "$MODEL" --effort "$EFFORT" >> "$LOG" 2>&1
  fi
  if [ "$(missing)" -eq 0 ] && [ "$(short_restraint)" -gt 0 ]; then
    say "topping up $(short_restraint) restraint records"
    python3 -u scripts/topup_restraint.py --out out/v2_full --workers 4 \
      --model gpt-6-luna --effort low >> "$LOG" 2>&1
  fi
done

say "validating"
python3 -u scripts/revalidate_v2.py --out out/v2_full >> "$LOG" 2>&1
python3 -u scripts/recompute_anchors_v2.py --calls out/v2_full/calls.jsonl >> "$LOG" 2>&1
say "FINISHED: $(missing) pairs missing, $(short_restraint) restraint short"
tail -24 "$LOG"
