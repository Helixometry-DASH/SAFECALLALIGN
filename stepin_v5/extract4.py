# Cache z_t (LayerNorm'd decision-token state) and the perception distributions h_t for every turn of
# every English call, from a trained Stage-1 checkpoint. One pass per call.
#   CUDA_VISIBLE_DEVICES=0 python stepin_v4/extract4.py --ckpt runs/stepin_v4_en/perc_C/ep3 --out .../feat --shard 0 --nshard 4
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common4 import *
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--splits", default="calib,test,test_unseen,devsel,train")
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
a = ap.parse_args()
import torch
torch.set_num_threads(int(os.environ.get("EXTRACT_THREADS", "6")))   # shared box: do not take every core
BASE_ONLY = a.ckpt == "base"                     # ablation: no perception learning (untrained backbone, no heads)
M = Causal(device="cuda:0", adapter=None if BASE_ONLY else os.path.join(a.ckpt, "adapter")); M.m.eval()
if BASE_ONLY:
    M.m.disable_adapter_layers()                   # fresh LoRA is a no-op anyway (B = 0); make it explicit
H = {"heads": {}} if BASE_ONLY else torch.load(os.path.join(a.ckpt, "heads.pt"), map_location="cuda:0")
heads = torch.nn.ModuleDict({k: torch.nn.Linear(M.H, v.shape[0]) for k, v in
                             ((k[:-7], w) for k, w in H["heads"].items() if k.endswith(".weight"))}).to("cuda:0")
heads.load_state_dict(H["heads"])
import json
os.makedirs(a.out, exist_ok=True)
json.dump({"ckpt": a.ckpt, "heads": os.path.join(a.ckpt, "heads.pt")}, open(os.path.join(a.out, "meta.json"), "w"))
t0, n = time.time(), 0
for split in a.splits.split(","):
    calls = load_split(split)[a.shard::a.nshard]
    d = os.path.join(a.out, split); os.makedirs(d, exist_ok=True)
    for i, c in enumerate(calls):
        f = os.path.join(d, c["id"] + ".pt")
        if os.path.exists(f):
            continue
        with torch.no_grad():
            z = M.encode(turn_segments(c))
            p = {k: torch.softmax(heads[k](z).float(), -1).cpu() for k in heads}
        assert z.shape[0] == len(c["turns"]) and torch.isfinite(z).all()
        torch.save({"z": z.half().cpu(), "p": p}, f + ".tmp"); os.replace(f + ".tmp", f)
        n += 1
        if i % 50 == 0:
            print(f"[{split}] {i + 1}/{len(calls)} {n / (time.time() - t0):.2f} calls/s", flush=True)
    print(f"[{split}] done", flush=True)
print("all done", flush=True)
