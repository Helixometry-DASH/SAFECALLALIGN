#!/bin/bash
# GRPO vs C-GRPO vs Sampled TIPO vs TIPO: same init (tdpo_m1_lr1e-4), same hyper-parameters, 3 seeds. CPU only.
cd /home/girish/Girish/SAFECALLALIGN; source env.sh >/dev/null 2>&1
O=runs/stepin_v4_en; D=$O/fourway; mkdir -p $D
COMMON="--feat $O/feat_C --aux F,E,H,K,S,R --init $O/pol_C/tdpo_m1_lr1e-4/head.pt --epochs 12 --batch 32 --lr 3e-4 --beta 0.05 --c-u 1.0 --xi 0.5 --gamma 1.0 --G 8 --delta 0.04 --eta 0.05 --calib-rule tuned --min-epoch 1"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=""
for m in grpo cgrpo_gr stipo tipo; do for s in 0 1 2; do
  ( envs/fraudgen/bin/python stepin_v4/policy4.py --method $m $COMMON --seed $s --out $D/${m}_s$s > $D/${m}_s$s.log 2>&1 &&
    envs/fraudgen/bin/python stepin_v4/policy4.py --method $m $COMMON --seed $s --out $D/${m}_s$s --tradeoff > $D/${m}_s$s.tradeoff.log 2>&1;
    echo "$m s$s exit=$?" >> $D/done.txt ) &
done; done
wait; echo ALL_DONE >> $D/done.txt
