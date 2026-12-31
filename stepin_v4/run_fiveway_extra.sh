#!/bin/bash
# Extra rows: Dr.GRPO (G=8) and C-GRPO (G=4,16,32), same init/hyper-parameters as run_fourway.sh; plus Dr.GRPO gradient study.
cd /home/girish/Girish/SAFECALLALIGN; source env.sh >/dev/null 2>&1
O=runs/stepin_v4_en; D=$O/fourway
BASE="--feat $O/feat_C --aux F,E,H,K,S,R --init $O/pol_C/tdpo_m1_lr1e-4/head.pt --epochs 12 --batch 32 --lr 3e-4 --beta 0.05 --c-u 1.0 --xi 0.5 --gamma 1.0 --delta 0.04 --eta 0.05 --calib-rule tuned --min-epoch 1"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=""
run() { m=$1; G=$2; s=$3; n=$4
  ( envs/fraudgen/bin/python stepin_v4/policy4.py --method $m $BASE --G $G --seed $s --out $D/$n > $D/$n.log 2>&1 &&
    envs/fraudgen/bin/python stepin_v4/policy4.py --method $m $BASE --G $G --seed $s --out $D/$n --tradeoff > $D/$n.tradeoff.log 2>&1
    echo "$n exit=$?" >> $D/done_extra.txt ) & }
for s in 0 1 2; do
  run drgrpo 8 $s drgrpo_s$s
  for G in 4 16 32; do run cgrpo_gr $G $s cgrpo_gr_G${G}_s$s; done
done
( GV_MU=0 GV_M=drgrpo envs/fraudgen/bin/python stepin_v4/policy4.py --method tipo --feat $O/feat_C --aux F,E,H,K,S,R \
    --init $O/pol_C/tdpo_m1_lr1e-4/head.pt --beta 0.05 --c-u 1.0 --xi 0.5 --gamma 1.0 --batch 32 \
    --out $O/gradvar/w_drgrpo_mu0 --gradvar $O/gradvar/drgrpo_mu0.json > $O/gradvar/drgrpo_mu0.log 2>&1; echo "gradvar drgrpo exit=$?" >> $D/done_extra.txt ) &
wait; echo ALL_DONE >> $D/done_extra.txt
