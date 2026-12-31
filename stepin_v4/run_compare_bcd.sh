#!/bin/bash
# Pipeline without trajectory DPO: all method comparisons start from corrective BC (pol_C/bcd_w1 = abl_C_v2/notdpo_s1).
# Same hyper-parameters as run_fourway.sh / run_fiveway_extra.sh / run_gradvar.sh; new output folders. CPU only.
cd /home/girish/Girish/SAFECALLALIGN; source env.sh >/dev/null 2>&1
O=runs/stepin_v4_en; D=$O/fourway_bcd; GV=$O/gradvar_bcd; mkdir -p $D $GV
INIT=$O/pol_C/bcd_w1/head.pt
BASE="--feat $O/feat_C --aux F,E,H,K,S,R --init $INIT --epochs 12 --batch 32 --lr 3e-4 --beta 0.05 --c-u 1.0 --xi 0.5 --gamma 1.0 --delta 0.04 --eta 0.05 --calib-rule tuned --min-epoch 1"
export CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 envs/fraudgen/bin/python stepin_v4/policy4.py"
run() { m=$1; G=$2; s=$3; n=$4
  ( OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 $PY --method $m $BASE --G $G --seed $s --out $D/$n > $D/$n.log 2>&1 &&
    OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 $PY --method $m $BASE --G $G --seed $s --out $D/$n --tradeoff > $D/$n.tradeoff.log 2>&1
    echo "$n exit=$?" >> $D/done.txt ) & }
for s in 0 1 2; do
  run grpo 8 $s grpo_s$s; run drgrpo 8 $s drgrpo_s$s; run stipo 8 $s stipo_s$s; run tipo 8 $s tipo_s$s
  run cgrpo_gr 8 $s cgrpo_gr_s$s
  for G in 4 16 32; do run cgrpo_gr $G $s cgrpo_gr_G${G}_s$s; done
done
GVA="--method tipo --feat $O/feat_C --aux F,E,H,K,S,R --init $INIT --beta 0.05 --c-u 1.0 --xi 0.5 --gamma 1.0 --batch 32"
for mu in 0 1; do for m in stipo grpo cgrpo_gr drgrpo; do
  [ $m = drgrpo ] && [ $mu = 1 ] && continue
  ( OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GV_MU=$mu GV_M=$m $PY $GVA --out $GV/w_${m}_mu$mu --gradvar $GV/${m}_mu$mu.json \
      > $GV/${m}_mu$mu.log 2>&1; echo "gradvar $m mu$mu exit=$?" >> $D/done.txt ) &
done; done
wait
# time/memory benchmark last, alone, so training jobs do not skew the timings
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GV_BENCH=tipo:0,stipo:8,grpo:8,drgrpo:8,cgrpo_gr:4,cgrpo_gr:8,cgrpo_gr:16,cgrpo_gr:32 \
  envs/fraudgen/bin/python stepin_v4/policy4.py $GVA --out $GV/w_bench --gradvar $GV/bench.json > $GV/bench.log 2>&1
echo "bench exit=$?" >> $D/done.txt; echo ALL_DONE >> $D/done.txt
