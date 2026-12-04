# -*- coding: utf-8 -*-
"""Keep GPUs reserved between jobs (user request 2026-11-24): hold memory on each visible
card and run a small matmul now and then so the cards show as busy. Stops on SIGTERM.
    CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/gpu_hold.py --gb 20
"""
import argparse, signal, time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--gb", type=float, default=20.0, help="memory to hold per card")
a = ap.parse_args()
stop = False
signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("stop", True))
held, mats = [], []
for d in range(torch.cuda.device_count()):
    with torch.cuda.device(d):
        held.append(torch.empty(int(a.gb * 2**30), dtype=torch.uint8, device=d))
        mats.append(torch.randn(4096, 4096, device=d))
print(f"[hold] holding {a.gb} GB on {len(held)} cards", flush=True)
while not stop:
    for m in mats:
        m @ m
    time.sleep(2)
print("[hold] released", flush=True)
