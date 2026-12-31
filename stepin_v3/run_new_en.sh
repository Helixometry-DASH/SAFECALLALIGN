#!/usr/bin/env bash
# English model trained from scratch on the NEW (family-holdout) split, the staged design:
#   1 perception SFT (Stage-1: LoRA + action head + fraud/evidence/harm heads)
#   4 advice SFT, freeze bundle
#   features: frozen Stage-1 hidden state per turn prefix
#   2a speak-only cloning (bc) -> 2b TIPO -> 3 trajectory DPO with named defects (tdpo)
#   5 conformal calibration (inside train_policy, eps 5%) ; score incl. TIP / TI-F1 / RR ; latency
# GPUs 0-3 only. Waits for the all5 feature extraction (runs/stepin_all5_en) to finish first.
set -u
cd "$(dirname "$0")/.."; source env.sh >/dev/null 2>&1
R=/media/mainNAS/DATASET/SAFECallAlign
O=runs/stepin_new_en; mkdir -p $O
LOG=$O/pipeline.log
say() { echo "[new-en $(date "+%m-%d %H:%M")] $*" | tee -a $LOG; }
run() { say "RUN $*"; "$@" >> $LOG 2>&1 || { say "FAILED: $*"; exit 1; }; }
GP=0,1,2,3; TR="$SCA_ENV/bin/torchrun --nproc_per_node=4 --master_port=29541"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

say "waiting for runs/stepin_all5_en extraction"
until [ "$(grep -l 'all done' runs/stepin_all5_en/extract_s*.log 2>/dev/null | wc -l)" = 4 ]; do sleep 120; done

[ -f $O/sft/heads.pt ] || CUDA_VISIBLE_DEVICES=$GP run $TR scripts/etpa_sft.py --release $R --lang en --split train \
    --grad-accum 8 --seed 0 --out $O/sft
say "stage 1 done"
[ -d $O/advice/adapter ] || CUDA_VISIBLE_DEVICES=$GP run $TR scripts/etpa_advice_sft.py --release $R --lang en \
    --sft-run $O/sft --grad-accum 12 --seed 0 --out $O/advice
say "advice done"
[ -f $O/bundle/manifest.json ] || run $SCA_ENV/bin/python scripts/freeze_final.py --action-run $O/sft --stage1 $O/sft \
    --advice-run $O/advice --out $O/bundle

say "features"
for g in 0 1 2 3; do
  SHARD=$g NSHARD=4 CUDA_VISIBLE_DEVICES=$g $SCA_ENV/bin/python stepin_v3/splits_new_en.py stepin_v2/extract_etpa.py \
    --bundle $O/bundle --splits calib,test,devsel,train --out $O/feat > $O/extract_s$g.log 2>&1 &
done
wait
[ "$(grep -l 'all done' $O/extract_s*.log | wc -l)" = 4 ] || { say "FAILED: extraction"; exit 1; }

P="$SCA_ENV/bin/python stepin_v3/splits_new_en.py stepin_v3/train_policy.py --feat $O/feat --bundle $O/bundle --tune-s0"
run $P --method none --out $O/p0_sft_head
run $P --method bc --epochs 8 --out $O/p1_bc
run $P --method tipo --epochs 12 --init $O/p1_bc/head.pt --out $O/p2_tipo
run $P --method tdpo --epochs 4 --init $O/p2_tipo/head.pt --out $O/p3_tdpo
say "policy done"

# latency of the full model on 40 seen-test calls (decision forward + advice generation), GPU 0
CUDA_VISIBLE_DEVICES=0 run $SCA_ENV/bin/python scripts/etpa_final.py --bundle $O/bundle --release $R --lang en \
    --split test --limit 40 --device cuda:0 --out $O/latency_test40.jsonl
run $SCA_ENV/bin/python stepin_v3/score_new_en.py
say "ALL DONE"
