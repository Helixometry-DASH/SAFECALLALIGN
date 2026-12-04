# -*- coding: utf-8 -*-
"""Objective cost vs call length T (appendix 'Scaling with call length').

Times ONLY the part that differs between methods - TIPO's exact lattice (forward +
backward to the head logits) vs GRPO's sampling of G trajectories + returns + the
score-function backward - on synthetic calls with T turns and two event windows.
The shared LLM pass is the same for every method (see fig_time_breakdown).

    python stepin/bench_objective.py --out results/stepin_en/bench_objective.json
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from common import lattice, sample_trajectories, traj_logprob, traj_return, reward_tables, NONE

ap = argparse.ArgumentParser()
ap.add_argument("--Ts", default="5,10,15,20,30,40,60,80,120")
ap.add_argument("--Gs", default="8,32")
ap.add_argument("--reps", type=int, default=30)
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.manual_seed(0); torch.set_num_threads(1)
rows = []
for T in [int(x) for x in a.Ts.split(",")]:
    l1, v1 = T // 4, T // 2
    call = {"turns": [0] * T, "variant": "fraud",
            "_win": [{"kind": "prevent", "l": l1, "v": v1, "accept": (1, 2)},
                     {"kind": "remedy", "l": v1 + 1, "v": T - 1, "accept": (3,)}]}
    tb = reward_tables(call)
    x0 = torch.randn(T, 4, 4)
    ts = []
    for _ in range(a.reps):
        x = x0.clone().requires_grad_(True)
        t0 = time.perf_counter()
        o = lattice(torch.log_softmax(x, -1), call, tables=tb, logp_ref=torch.log_softmax(x0, -1))
        (-o["J"] + 0.05 * o["KL"]).backward()
        ts.append(time.perf_counter() - t0)
    row = {"T": T, "tipo_ms": 1000 * sorted(ts)[len(ts) // 2]}
    for G in [int(g) for g in a.Gs.split(",")]:
        ts = []
        for _ in range(a.reps):
            x = x0.clone().requires_grad_(True)
            t0 = time.perf_counter()
            L = torch.log_softmax(x, -1)
            acts, sts = sample_trajectories(L.detach(), G)
            R = torch.tensor([traj_return(t, call, tables=tb) for t in acts.tolist()])
            (-((R - R.mean()) * traj_logprob(L, acts, sts)).sum() / (G - 1)).backward()
            ts.append(time.perf_counter() - t0)
        row[f"grpo_G{G}_ms"] = 1000 * sorted(ts)[len(ts) // 2]
    rows.append(row); print(row, flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"note": "median ms per call, 1 CPU thread; objective only (LLM pass excluded)", "rows": rows},
          open(a.out, "w"), indent=1)
