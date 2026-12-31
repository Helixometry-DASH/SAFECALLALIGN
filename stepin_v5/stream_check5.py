# Check that streaming perception == full re-encoding (same z_t, same head decisions), on N test calls per language.
#   CUDA_VISIBLE_DEVICES=0 python stepin_v5/stream_check5.py --perc runs/stepin_v5_all5/perc_C_lr2/ep2 --n 2
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common4 import *
from stream_perc5 import Streamer, check_equivalence
import torch
ap = argparse.ArgumentParser(); ap.add_argument("--perc", default="runs/stepin_v5_all5/perc_C_lr2/ep2"); ap.add_argument("--n", type=int, default=2)
ap.add_argument("--out", default="runs/stepin_v5_all5/latency/stream_check.json"); a = ap.parse_args()
torch.set_num_threads(2)
M = Causal(device="cuda:0", adapter=os.path.join(a.perc, "adapter")); M.m.eval()
H = torch.load(os.path.join(a.perc, "heads.pt"), map_location="cuda:0")["heads"]
heads = torch.nn.ModuleDict({k[:-7]: torch.nn.Linear(M.H, w.shape[0]) for k, w in H.items() if k.endswith(".weight")}).to("cuda:0")
heads.load_state_dict(H)
calls = []
by = {}
for c in sorted(load_split("test"), key=lambda c: c["id"]):
    by.setdefault(lang_of(c), []).append(c)
for L, cs in by.items():
    calls += cs[: a.n]
worst, agree = check_equivalence(M, calls, heads)
res = {"calls": len(calls), "turns": sum(len(c["turns"]) for c in calls), "max_abs_diff_z": worst, "head_argmax_agreement": agree}
print(json.dumps(res)); json.dump(res, open(a.out, "w"), indent=1)
