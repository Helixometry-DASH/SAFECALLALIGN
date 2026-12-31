#!/bin/bash
# STEP-IN v5, all five languages (en, ko, zh, hi, hi-en), family-holdout split, re-voiced audio.
# GPUs 0 and 2 ONLY (user, 2026-12-16). Each GPU is free as soon as its stage ends. Pipeline:
#   1. wait for the dataset fix (records re-timed)
#   2. Stage-1 perception, variant C (English-best settings)                         GPUs 0,2
#   3. features                                                                       GPUs 0,2
#   4. Stages 2-3 on CPU: BC -> corrective -> TIPO, hyper-parameter sweeps, calib rule  (background)
#   5. messages: SFT -> DPO -> generation (cap 320 tokens)                             GPUs 0,2
#   6. hyper-parameter round 2 for perception (only if Dev says round 1 was still improving at its last
#      epoch): higher LoRA / head learning rates -> features -> policy; Dev picks the better of the two
#   7. the previous all5 model on the same data (decisions + messages)                 GPUs 0,2
#   8. summary: STEP-IN v5 vs previous, per language, uncalibrated + calibrated eps = 5%
set -uo pipefail
cd /home/girish/Girish/SAFECALLALIGN; source env.sh; export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 EXTRACT_THREADS=2   # shared server: few cores, low priority
renice -n 10 -p $$ >/dev/null; ionice -c3 -p $$ 2>/dev/null || true
O=runs/stepin_v5_all5; PY=envs/fraudgen/bin/python; TR=envs/fraudgen/bin/torchrun; S=stepin_v5
mkdir -p $O
log() { echo "[v5 $(date -u +%m-%d\ %H:%M)] $*"; }
best() { $PY -c "import json;print(json.load(open('$O/$1/best.json'))['best_epoch'])"; }
F=/media/mainNAS/DATASET/SAFECallAlign/_backup_same_voice/finish.out
extract() {   # $1 ckpt, $2 out dir
  local px=()
  for n in 0 1; do
    g=$([ $n = 0 ] && echo 0 || echo 2)
    CUDA_VISIBLE_DEVICES=$g $PY $S/extract4.py --ckpt $1 --out $2 --shard $n --nshard 2 > $2.s$n.log 2>&1 &
    px+=($!)
  done
  wait "${px[@]}"
  for n in 0 1; do grep -q "all done" $2.s$n.log || { log "extraction failed: $2.s$n.log"; exit 1; }; done
  log "features done: $2"
}
devobj() { $PY -c "
import json; c=json.load(open('$1/chosen.json')); e=json.load(open('$1/'+c['tipo']+'/'+c.get('eval_file','eval.json')))
print(e['dev_calibrated']['obj'])"; }

until grep -q "records done" $F 2>/dev/null; do
  grep -qE "FAILED|NOT CLEAN|Traceback" $F 2>/dev/null && { log "dataset fix did not finish cleanly: $F"; exit 1; }
  sleep 60
done
log "dataset records re-timed; starting"

# 2-3. perception round 1 (variant C: heads F,E,H,K,S,R + temporary action head 0.5; LoRA r16, lr 1e-4, 3 epochs)
CUDA_VISIBLE_DEVICES=0,2 $TR --nproc_per_node=2 --master_port=29581 $S/train_perc.py --out $O/perc_C \
  --extra 1 --aux-act 0.5 --epochs 3 --dev-n 400 > $O/perc_C.log 2>&1
[ -f $O/perc_C/best.json ] || { log "perception failed: $O/perc_C.log"; exit 1; }
P=$O/perc_C/ep$(best perc_C); log "perception round 1 done, best $P"
extract $P $O/feat_C

# 4. policy on CPU (background)
$PY $S/run_policy5.py --feat $O/feat_C --out $O/pol_C --jobs 3 > $O/pol_C.log 2>&1 &
PPOL=$!

# 5. messages
CUDA_VISIBLE_DEVICES=0,2 $TR --nproc_per_node=2 --master_port=29583 $S/train_resp.py --mode sft --perc $P \
  --max-points 2 --out $O/resp_sft > $O/resp_sft.log 2>&1 || { log "message SFT failed"; exit 1; }
CUDA_VISIBLE_DEVICES=0,2 $TR --nproc_per_node=2 --master_port=29584 $S/train_resp.py --mode dpo --perc $P \
  --init $O/resp_sft/adapter --epochs 3 --batch 16 --lr 5e-6 --out $O/resp_dpo > $O/resp_dpo.log 2>&1 || { log "message DPO failed"; exit 1; }
log "message training done"
for R in resp_dpo resp_sft; do
  for SP in test test_unseen; do
    PG=()
    for n in 0 1; do
      g=$([ $n = 0 ] && echo 0 || echo 2)
      GEN_SHARD=$n GEN_NSHARD=2 CUDA_VISIBLE_DEVICES=$g $PY $S/train_resp.py --mode gen --perc $P --init $O/$R/adapter \
        --split $SP --gen-per-lang 200 --out $O/$R > $O/$R.gen_$SP.s$n.log 2>&1 &
      PG+=($!)
    done
    wait "${PG[@]}"
  done
done
log "message generation done"

# 6. perception round 2, only if round 1 was still improving at its last epoch
echo $O/pol_C > $O/best_pol.txt
if [ "$(best perc_C)" = "3" ] && [ ! -f $O/skip_round2 ]; then
  log "round 1 best = last epoch: round 2 with LoRA lr 2e-4, head lr 1e-3"
  CUDA_VISIBLE_DEVICES=0,2 $TR --nproc_per_node=2 --master_port=29585 $S/train_perc.py --out $O/perc_C_lr2 \
    --extra 1 --aux-act 0.5 --epochs 3 --dev-n 400 --lr 2e-4 --head-lr 1e-3 > $O/perc_C_lr2.log 2>&1
  if [ -f $O/perc_C_lr2/best.json ]; then
    extract $O/perc_C_lr2/ep$(best perc_C_lr2) $O/feat_C_lr2
    $PY $S/run_policy5.py --feat $O/feat_C_lr2 --out $O/pol_C_lr2 --jobs 3 > $O/pol_C_lr2.log 2>&1 &
    PPOL2=$!
  else
    log "perception round 2 failed (round 1 kept): $O/perc_C_lr2.log"
  fi
else
  log "round 1 best epoch $(best perc_C): no round 2"
fi

# 7. previous all5 model on the same data (GPUs 0,2)
PV=()
for n in 0 1; do
  g=$([ $n = 0 ] && echo 0 || echo 2)
  CUDA_VISIBLE_DEVICES=$g $PY $S/prev_all5_eval.py --out $O/prev_all5 --shard $n --nshard 2 > $O/prev_all5.s$n.log 2>&1 &
  PV+=($!)
done
wait "${PV[@]}"
for n in 0 1; do grep -q "all done" $O/prev_all5.s$n.log || log "previous-model eval incomplete: $O/prev_all5.s$n.log"; done
log "previous model done (GPUs released)"

wait $PPOL || { log "policy failed: $O/pol_C.log"; exit 1; }
log "policy round 1: $(tr -d '\n ' < $O/pol_C/chosen.json) dev_obj $(devobj $O/pol_C)"
if [ -n "${PPOL2:-}" ]; then
  if wait $PPOL2; then
    D1=$(devobj $O/pol_C); D2=$(devobj $O/pol_C_lr2)
    log "Dev objective: round 1 $D1, round 2 $D2"
    $PY -c "import sys; sys.exit(0 if float('$D2') > float('$D1') else 1)" && echo $O/pol_C_lr2 > $O/best_pol.txt
  else
    log "policy round 2 failed (round 1 kept): $O/pol_C_lr2.log"
  fi
fi
log "chosen on Dev: $(cat $O/best_pol.txt)"
$PY $S/summ5.py --o $O > $O/summary.log 2>&1 || log "summary failed: $O/summary.log"
log "ALL DONE"
