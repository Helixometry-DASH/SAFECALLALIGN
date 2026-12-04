# -*- coding: utf-8 -*-
"""Run an ETPA bundle on the held-out benign CALIBRATION calls of one language (100 per
language, results/splits/calibration_benign_500.json; never used for training or testing) and
save its per-turn action logits. Calibration itself is offline (scripts/calibrate_v2.py).

    CUDA_VISIBLE_DEVICES=2 python scripts/calib_etpa.py --bundle checkpoints/etpa_final_all5_s0 --lang en \
        --out runs/calib_etpa/all5_s0/en.jsonl
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--bundle", required=True); ap.add_argument("--lang", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
import soundfile as sf
from etpa_final import FinalETPA
ids = {x for x in json.load(open(f"{ROOT}/results/splits/calibration_benign_500.json")) if x.split("_")[0] == a.lang}
root = f"{ROOT}/release/SAFECALLALIGN/{a.lang}/val"
calls = [c for c in map(json.loads, open(f"{root}/annotations/calls.jsonl")) if c["id"] in ids]
assert len(calls) == 100 and all(c["variant"] == "benign" for c in calls), (a.lang, len(calls))
done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
final = FinalETPA.load(a.bundle, device="cuda:0")
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "a") as fh:
    for i, c in enumerate(calls):
        if c["id"] in done:
            continue
        w, _ = sf.read(os.path.join(root, c["audio"]["path"]), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        dec = [final.decide(w[: int(t["end_ms"] / 1000 * final.sr)]) for t in c["turns"]]
        fh.write(json.dumps({"id": c["id"], "logits": [d["logits"] for d in dec], "z_harm": [d.get("z_harm") for d in dec]}) + "\n")
        fh.flush(); print(f"[calib {a.lang}] {i + 1}/{len(calls)}", flush=True)
