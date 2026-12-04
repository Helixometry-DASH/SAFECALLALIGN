#!/usr/bin/env bash
# One command from a trained run to a recorded row in results/RESULTS.md.
#
# The reason this is a script and not a paragraph of instructions: every row in the
# results table has to be produced by the SAME protocol, or a difference between two
# rows is a difference in how they were measured rather than in the policies. Stage 1
# was evaluated by hand across several commands; doing that twice invites drift in the
# prompt, the shard count or the scorer flags. Here the protocol is the file.
#
#   scripts/eval_pipeline.sh <run_dir> <label> <split> [advice]
#
# Environment overrides:
#   GPUS="2 3 4 5 6 7"   which cards to shard over (default all 8); the box is shared
#   ADVICE_RUN=<dir>     a stage-1b advice adapter; <run_dir> is then the stage-1 base
#                        it was trained on, and advice is decoded with that adapter
#   RESUME=1             (FINAL only) keep finished calls in existing shard files
#   (each shard only SEES its own card: CUDA_VISIBLE_DEVICES, so no other GPU is touched)
#   FINAL=1              <run_dir> is a frozen final bundle (scripts/freeze_final.py);
#                        evaluated with scripts/etpa_final.py, the same code the live
#                        demo runs, so the recorded row is the demo's model
#
# Pass a 4th argument to also decode the advice channel (stage 2 onward). Leave it off
# to reproduce a stage-1 row: the action metrics are identical either way, because the
# action is read from the head on the forward pass that happens before any decoding.
set -euo pipefail

RUN="${1:?run dir, e.g. runs/etpa_dpo_v1}"
LABEL="${2:?label, e.g. ETPA stage-2 (DPO)}"
SPLIT="${3:-test}"
ADVICE="${4:-}"

cd "$(dirname "$0")/.."
export HF_HOME=/home/girish/hf_cache          # the system cache points at a dead NAS
PY=envs/fraudgen/bin/python
SLUG=$(echo "$LABEL" | tr -c 'A-Za-z0-9' '_' | sed 's/__*/_/g;s/^_//;s/_$//')
OUT="runs/eval_${SLUG}_${SPLIT}"
GEN=""
[ -n "$ADVICE" ] && GEN="--generate-advice"
ADVICE_RUN="${ADVICE_RUN:-}"
if [ -n "$ADVICE_RUN" ]; then GEN="--advice-run $ADVICE_RUN"; ADVICE=1; fi
FINAL="${FINAL:-}"
EVAL_LANG="${EVAL_LANG:-en}"                  # which language's release to evaluate on
[ -n "$FINAL" ] && { GEN="(final bundle, advice on)"; ADVICE=1; }
read -r -a CARDS <<< "${GPUS:-0 1 2 3 4 5 6 7}"
N=${#CARDS[@]}

echo "[pipeline] $LABEL / $SPLIT -> $OUT  ${GEN:-(action only)}"
mkdir -p "$OUT"

# one shard per GPU, round-robin so no worker draws all the long calls
for i in $(seq 0 $((N-1))); do
  if [ -n "$FINAL" ]; then
    CUDA_VISIBLE_DEVICES="${CARDS[$i]}" $PY scripts/etpa_final.py --bundle "$RUN" \
        --lang "$EVAL_LANG" --split "$SPLIT" --shard "$i" --shards "$N" --device cuda:0 ${RESUME:+--resume} \
        --out "$OUT/s$i.jsonl" >> "$OUT/s$i.log" 2>&1 &
  else
    CUDA_VISIBLE_DEVICES="${CARDS[$i]}" $PY scripts/eval_etpa.py --run "$RUN" \
        --lang "$EVAL_LANG" --split "$SPLIT" --shard "$i" --shards "$N" --device cuda:0 $GEN \
        --out "$OUT/s$i.jsonl" > "$OUT/s$i.log" 2>&1 &
  fi
done
wait
echo "[pipeline] eval done: $(cat "$OUT"/s*.jsonl | wc -l) calls"

$PY scripts/score_decisions.py --lang "$EVAL_LANG" --split "$SPLIT" --preds "$OUT/*.jsonl" \
    --label "$LABEL" --json-out "$OUT/metrics.json"
$PY scripts/sweep_operating_point.py --lang "$EVAL_LANG" --split "$SPLIT" --preds "$OUT/*.jsonl" \
    --label "$LABEL" --json-out "$OUT/sweep.json"
$PY scripts/record_result.py --metrics "$OUT/metrics.json" \
    --sweep "$OUT/sweep.json" --checkpoint "${ADVICE_RUN:-$RUN}"

if [ -n "$ADVICE" ]; then
  $PY scripts/advice_metrics.py --lang "$EVAL_LANG" --split "$SPLIT" --preds "$OUT/*.jsonl" \
      --label "$LABEL" --json-out "results/advice/${SLUG}_${SPLIT}.json"
fi

$PY scripts/make_results_doc.py
echo "[pipeline] recorded. see results/RESULTS.md"
