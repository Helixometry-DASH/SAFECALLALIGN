#!/bin/bash
# STEP-IN v4, English: everything after Stage-1 runs A and C. GPUs 0-3 only.
#   GPUs 0,1 : Stage-1 C2 (= C with head lr 1e-3 and fraud-type/scenario weights 0.5)
#   GPUs 2,3 : features of A, C, untrained backbone                       -> CPU: Stages 2-3 for A, C
#   GPUs 0-3 : features of C2, previous model on the unseen test           -> CPU: Stages 2-3 for C2
#   variant chosen on Dev (TIPO Dev objective); ablations, budget, calibration sweeps on it  [CPU]
#   GPUs 0-3 : response SFT -> message DPO -> generation; single-task Stage-1 runs; perception analysis
set -euo pipefail
cd /home/girish/Girish/SAFECALLALIGN; source env.sh; export HF_HUB_OFFLINE=1
O=runs/stepin_v4_en; PY=envs/fraudgen/bin/python; TR=envs/fraudgen/bin/torchrun
log() { echo "[v4 $(date +%m-%d\ %H:%M)] $*"; }
best() { $PY -c "import json;print(json.load(open('$O/$1/best.json'))['best_epoch'])"; }
extract() {   # $1 ckpt dir | base, $2 out dir, $3 comma GPU list, [$4 splits]; waits only for its own shards
  local G=(${3//,/ }) n=0 pids=(); mkdir -p $2
  for g in "${G[@]}"; do
    CUDA_VISIBLE_DEVICES=$g $PY stepin_v4/extract4.py --ckpt $1 --out $2 --shard $n --nshard ${#G[@]} \
      ${4:+--splits $4} > $2.s$n.log 2>&1 &
    pids+=($!); n=$((n+1))
  done
  wait "${pids[@]}" || true
  for ((k=0; k<${#G[@]}; k++)); do grep -q "all done" $2.s$k.log || { log "extraction failed: $2.s$k.log"; exit 1; }; done
  log "features ready: $2"
}
policy() {    # $1 variant
  local AUX=F,E,H,K WI=zero
  [ $1 != A ] && AUX=F,E,H,K,S,R && WI=act
  $PY stepin_v4/run_policy4.py --feat $O/feat_$1 --out $O/pol_$1 --aux $AUX --w-init $WI --jobs 8 > $O/pol_$1.log 2>&1
  log "Stages 2-3 done: $1"
}

while pgrep -f "train_perc.py --out $O/perc_[AC] " > /dev/null; do sleep 60; done
for V in A C; do [ -f $O/perc_$V/best.json ] || { log "perc_$V did not finish"; exit 1; }; done
log "Stage-1 A best epoch $(best perc_A), C best epoch $(best perc_C)"

CUDA_VISIBLE_DEVICES=0,1 $TR --nproc_per_node=2 --master_port=29569 stepin_v4/train_perc.py --out $O/perc_C2 --extra 1 \
  --aux-act 0.5 --epochs 3 --head-lr 1e-3 --w F=0.5,E=0.5,H=0.5,K=0.5,S=0.5,R=0.25 > $O/perc_C2.log 2>&1 &
PC2=$!
extract $O/perc_A/ep$(best perc_A) $O/feat_A 2,3
policy A & PPA=$!
extract $O/perc_C/ep$(best perc_C) $O/feat_C 2,3
policy C & PPC=$!
extract base $O/feat_base 2,3
wait $PC2 || true; [ -f $O/perc_C2/best.json ] || { log "perc_C2 failed"; exit 1; }
log "Stage-1 C2 best epoch $(best perc_C2)"
extract $O/perc_C2/ep$(best perc_C2) $O/feat_C2 0,1,2,3
policy C2 & PPC2=$!
# previous English model (runs/stepin_new_en) on the unseen test, for the comparison
PP=()
for g in 0 1 2 3; do
  SHARD=$g NSHARD=4 CUDA_VISIBLE_DEVICES=$g $PY stepin_v3/splits_new_en.py stepin_v2/extract_etpa.py \
    --bundle runs/stepin_new_en/bundle --splits test_unseen --out runs/stepin_new_en/feat > $O/prev_unseen.s$g.log 2>&1 &
  PP+=($!)
done
wait "${PP[@]}" || log "previous-model extraction had errors: see $O/prev_unseen.s*.log"
log "previous model unseen features done"
wait $PPA $PPC $PPC2
log "all policies done"

V=$($PY - <<'EOF'
import json, sys
o = "runs/stepin_v4_en"
def dev(v):
    t = json.load(open(f"{o}/pol_{v}/chosen.json"))["tipo"]
    E = json.load(open(f"{o}/pol_{v}/{t}/eval.json"))["best_epoch"]
    r = [json.loads(l) for l in open(f"{o}/pol_{v}/{t}/log.jsonl") if json.loads(l).get("eval") == f"epoch {E}"][-1]
    print(v, r["dev_obj"], r["dev"], file=sys.stderr, flush=True); return r["dev_obj"]
print(max(("A", "C", "C2"), key=dev))
EOF
)
log "variant chosen on Dev: $V"; echo $V > $O/variant.txt
AUX=$([ $V = A ] && echo F,E,H,K || echo F,E,H,K,S,R); WI=$([ $V = A ] && echo zero || echo act)
$PY stepin_v4/run_ablation4.py --pol $O/pol_$V --feat $O/feat_$V --feat-base $O/feat_base --out $O/abl_$V \
  --aux $AUX --w-init $WI --jobs 10 > $O/abl_$V.log 2>&1 &
PAB=$!
(
  for r in $(ls -d $O/pol_$V/*/ | xargs -n1 basename); do
    M=$($PY -c "import json;print(json.load(open('$O/pol_$V/$r/eval.json'))['method'])" 2>/dev/null || true)
    [ -n "$M" ] && $PY stepin_v4/policy4.py --method $M --feat $O/feat_$V --aux $AUX --out $O/pol_$V/$r --tradeoff \
      > $O/pol_$V/$r.tradeoff.log 2>&1 || true
  done; log "calibration sweeps done"
) &
PSW=$!

# Stage 4 (GPUs 0-3)
P=$O/perc_$V/ep$(best perc_$V)
$TR --nproc_per_node=4 --master_port=29563 stepin_v4/train_resp.py --mode sft --perc $P --out $O/resp_sft > $O/resp_sft.log 2>&1
$TR --nproc_per_node=4 --master_port=29564 stepin_v4/train_resp.py --mode dpo --perc $P --init $O/resp_sft/adapter \
  --epochs 3 --batch 16 --lr 5e-6 --out $O/resp_dpo > $O/resp_dpo.log 2>&1
for R in resp_sft resp_dpo; do
  $TR --nproc_per_node=4 --master_port=29565 stepin_v4/train_resp.py --mode gen --perc $P --init $O/$R/adapter \
    --split test --out $O/$R > $O/$R.gen.log 2>&1
done
log "response stage done"

# perception analysis: single-task Stage-1 runs, same optimisation as the multi-task variant
HL=$([ $V = C2 ] && echo "--head-lr 1e-3" || echo "")
single() { CUDA_VISIBLE_DEVICES=$2 $TR --nproc_per_node=2 --master_port=$3 stepin_v4/train_perc.py --tasks $1 --epochs 3 $HL \
             --out $O/single_$1 > $O/single_$1.log 2>&1; }
single S 0,1 29566 & P1=$!
single F 2,3 29567 & P2=$!
wait $P1 $P2
single K 0,1 29568 & P3=$!
extract $O/single_S/ep$(best single_S) $O/feat_single_S 2,3 test,test_unseen
extract $O/single_F/ep$(best single_F) $O/feat_single_F 2,3 test,test_unseen
wait $P3
extract $O/single_K/ep$(best single_K) $O/feat_single_K 0,1,2,3 test,test_unseen
$PY stepin_v4/perc_eval.py --probe $O/feat_base --feat $O/feat_$V --out $O/perc_multi.json > $O/perc_eval.log 2>&1
$PY stepin_v4/perc_eval.py --feat $O/feat_single_S --feat $O/feat_single_F --feat $O/feat_single_K \
  --out $O/perc_single.json >> $O/perc_eval.log 2>&1
log "perception analysis done"
wait $PAB $PSW
log "ALL DONE"
