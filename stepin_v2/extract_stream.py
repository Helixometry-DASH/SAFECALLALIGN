# -*- coding: utf-8 -*-
"""STEP-IN v2, Phase B2 - per-turn features from the distilled STREAMING student.

Same file format as extract_etpa.py (h, logits, z_fraud, z_evid, z_harm), so train_head.py
runs on it with --feat runs/stepin_v2/feat_stream. The ETPA heads (frozen) give the logits
and aux probabilities from the student's z_t. One causal pass per call; the wall time of
every call is written to timing.jsonl for the speed comparison.

    CUDA_VISIBLE_DEVICES=0 python stepin_v2/extract_stream.py --ckpt runs/stepin_v2/distill/ep3 --splits train
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "stepin"))
from common import *  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--init", default="runs/stepin_en/sft_s0/ep2")
ap.add_argument("--bundle", default="checkpoints/etpa_final_v1")
ap.add_argument("--splits", default="train,devsel,calib,test")
ap.add_argument("--out", default="runs/stepin_v2/feat_stream")
a = ap.parse_args()

import torch, torch.nn as nn
M = StepInModel(device="cuda:0", sft_adapter=[os.path.join(a.init, "adapter"), os.path.join(a.ckpt, "adapter")], new_lora=False)
M.m.eval()
sd = torch.load(os.path.join(a.bundle, "action", "heads.pt"), map_location="cpu")
TH = nn.ModuleDict({k: nn.Linear(2048, sd[k + ".weight"].shape[0]) for k in ("action", "z_fraud", "z_evid", "z_harm")})
TH.load_state_dict({k: v.float() for k, v in sd.items() if k.split(".")[0] in TH}); TH = TH.to(M.dev).float()
os.makedirs(a.out, exist_ok=True)
tlog = open(os.path.join(a.out, "timing.jsonl"), "a")
for split in a.splits.split(","):
    d = os.path.join(a.out, split); os.makedirs(d, exist_ok=True)
    calls = load_split(split)
    for i, c in enumerate(calls):
        f = os.path.join(d, c["id"] + ".pt")
        if os.path.exists(f):
            continue
        segs = turn_segments(c)
        with torch.inference_mode():
            torch.cuda.synchronize(); t0 = time.time()
            z = M.encode(segs)
            torch.cuda.synchronize(); dt = time.time() - t0
            out = {"h": z.half().cpu(), "logits": TH["action"](z).cpu()}
            for k in ("z_fraud", "z_evid", "z_harm"):
                out[k] = torch.softmax(TH[k](z), -1).cpu()
        torch.save(out, f + ".tmp"); os.replace(f + ".tmp", f)
        tlog.write(json.dumps({"split": split, "id": c["id"], "turns": len(segs), "sec": dt}) + "\n"); tlog.flush()
        if i % 50 == 0:
            print(f"[{split}] {i + 1}/{len(calls)}", flush=True)
    print(f"[{split}] done", flush=True)
print("all done", flush=True)
