#!/bin/bash
# Ablation driver (low priority). CPU rows now; "w/o Perception Learning" after the main pipeline frees GPUs 0,2.
cd /home/girish/Girish/SAFECALLALIGN; export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 EXTRACT_THREADS=2
O=runs/stepin_v5_all5; PY=envs/fraudgen/bin/python; S=stepin_v5
log() { echo "[abl $(date +%m-%d\ %H:%M)] $*"; }
# dev-tuned thresholds for the earlier stages (stage-wise table); writes only *.tuned files
for n in bc_w2 bcd_w2_lr3e-4; do
  [ -f $O/pol_C/$n/eval.tuned.json ] || nice -n 10 ionice -c3 $PY $S/policy4.py --feat $O/feat_C --aux F,E,H,K,S,R --out $O/pol_C/$n \
     --method tipo --retune --calib-rule tuned --beta 0.1 --c-u 0.5 --xi 0.5 --delta 0.04 > $O/pol_C/$n.retune.log 2>&1 || log "retune $n failed"
done
log "stage retunes done"
nice -n 10 $PY $S/run_ablation5.py --pol $O/pol_C --feat $O/feat_C --out $O/abl_C --jobs 3 > $O/abl_C.log 2>&1 || { log "ablation FAILED: $O/abl_C.log"; exit 1; }
log "CPU ablation rows done"
until grep -q "ALL DONE" $O/run_all5.log; do grep -qE "failed|FAILED" $O/run_all5.log && { log "main pipeline failed; base features not run"; exit 1; }; sleep 300; done
P=()
for n in 0 1; do g=$([ $n = 0 ] && echo 0 || echo 2)
  CUDA_VISIBLE_DEVICES=$g nice -n 10 $PY $S/extract4.py --ckpt base --out $O/feat_base --shard $n --nshard 2 > $O/feat_base.s$n.log 2>&1 & P+=($!); done
wait "${P[@]}" || { log "base feature extraction failed"; exit 1; }
log "base features done (GPUs released)"
nice -n 10 $PY $S/run_ablation5.py --pol $O/pol_C --feat $O/feat_C --feat-base $O/feat_base --out $O/abl_C --jobs 3 >> $O/abl_C.log 2>&1 || { log "noperc FAILED"; exit 1; }
log "ABLATION ALL DONE"
