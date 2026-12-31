#!/bin/bash
# Make ONLY the protection / false-alarm trade-off figure:
#   runs/stepin_v5_all5/figures/fig_tradeoff.{png,pdf,json}
# Usage (from anywhere):   bash stepin_v5/make_fig_tradeoff.sh
#   --recompute   also re-score the three models at eps 1-15% first (CPU only, ~30 min per model;
#                 normally not needed: the data runs/stepin_v5_all5/<run>/tradeoff.json already exists)
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
source env.sh                                   # keeps caches off the NAS
PY="$ROOT/envs/fraudgen/bin/python"             # the project's conda env (python 3.11, matplotlib, torch)
[ -x "$PY" ] || { echo "conda env not found: $PY"; exit 1; }
O=runs/stepin_v5_all5
RUNS="pol_C/bcd_w2_lr3e-4 fair/grpo_G8 tipo_round2/rep1.5_cben1"   # Stage 2, GRPO (same reward), STEP-IN (TIPO)

if [ "$1" = "--recompute" ]; then
  for r in $RUNS; do
    R=$O/$r; echo "re-scoring $r ..."
    ARGS=$("$PY" -c "
import json; a=json.load(open('$R/eval.json'))['args']
skip={'out','tradeoff','retune','gradvar','curve','smoke'}
print(' '.join(f'--{k.replace(\"_\",\"-\")}'+('' if v is True else f' {v}') for k,v in a.items() if k not in skip and v not in (None,'',False)))")
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 ionice -c3 \
      "$PY" stepin_v5/policy4.py $ARGS --out $R --tradeoff > $R.tradeoff.log 2>&1
  done
fi

for r in $RUNS; do [ -f $O/$r/tradeoff.json ] || { echo "missing $O/$r/tradeoff.json - run with --recompute"; exit 1; }; done
"$PY" stepin_v5/plot_tradeoff5.py
echo "done: $ROOT/$O/figures/fig_tradeoff.png (and .pdf)"
