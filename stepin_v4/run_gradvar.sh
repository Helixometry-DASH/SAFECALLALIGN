#!/bin/bash
# Gradient variance / error of each estimator vs the exact TIPO gradient, at the shared init. CPU only.
cd /home/girish/Girish/SAFECALLALIGN; source env.sh >/dev/null 2>&1
O=runs/stepin_v4_en; D=$O/gradvar; mkdir -p $D
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
for mu in 0 1; do for m in stipo grpo cgrpo_gr; do
  ( GV_MU=$mu GV_M=$m envs/fraudgen/bin/python stepin_v4/policy4.py --method tipo --feat $O/feat_C --aux F,E,H,K,S,R \
      --init $O/pol_C/tdpo_m1_lr1e-4/head.pt --beta 0.05 --c-u 1.0 --xi 0.5 --gamma 1.0 --batch 32 \
      --out $D/w_${m}_mu$mu --gradvar $D/${m}_mu$mu.json > $D/${m}_mu$mu.log 2>&1; echo "$m mu$mu exit=$?" >> $D/done.txt ) &
done; done; wait; echo ALL_DONE >> $D/done.txt
