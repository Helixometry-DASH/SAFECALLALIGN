# -*- coding: utf-8 -*-
"""Speed: ETPA (re-encodes the audio prefix at every turn) vs the STEP-IN streaming student
(one causal pass per call; per turn with a KV cache). Same GPU, same N test calls, batch 1,
decisions only (no message generation, which both models share).

Reports per call: total seconds for all T decisions, and seconds per decision. ETPA's last
turn is one forward over the full call audio; the streaming pass is causal, so with a KV
cache its per-turn cost is about call_sec / T (amortised; the cache path itself is not timed).

    CUDA_VISIBLE_DEVICES=0 python stepin_v2/bench_speed.py --ckpt runs/stepin_v2/distill/ep3 --n 40
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "stepin")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import *  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--init", default="runs/stepin_en/sft_s0/ep2")
ap.add_argument("--bundle", default="checkpoints/etpa_final_v1")
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--out", default="results/stepin_v2/speed.json")
a = ap.parse_args()
import torch, soundfile as sf
calls = random.Random(0).sample(load_split("test"), a.n)
sync = torch.cuda.synchronize
res = {"n_calls": a.n, "turns": [len(c["turns"]) for c in calls]}

# ---- streaming student
M = StepInModel(device="cuda:0", sft_adapter=[os.path.join(a.init, "adapter"), os.path.join(a.ckpt, "adapter")], new_lora=False)
M.m.eval()
st_total = []
with torch.inference_mode():
    M.encode(turn_segments(calls[0]))                      # warm-up
    for c in calls:
        segs = turn_segments(c)
        sync(); t0 = time.time(); M.encode(segs); sync(); st_total.append(time.time() - t0)
del M; torch.cuda.empty_cache()

# ---- ETPA per-prefix
from etpa_final import FinalETPA, ACTION_PROMPT
final = FinalETPA.load(a.bundle, device="cuda:0", mode="lowmem"); final.fast = True
def etpa_step(audio):
    inp = final._inputs([{"role": "user", "content": [{"type": "audio", "audio": audio}, {"type": "text", "text": ACTION_PROMPT}]}], audio)
    final.act_model(**inp, return_dict=True)
et_total, et_last = [], []
with torch.inference_mode():
    for c in calls:
        w, _ = sf.read(os.path.join(c["_root"], c["audio"]["path"]), dtype="float32")
        w = w.mean(axis=1) if w.ndim > 1 else w
        sync(); t0 = time.time(); last = 0.0
        for t in c["turns"]:
            t1 = time.time(); etpa_step(w[: int(t["end_ms"] / 1000 * final.sr)]); sync(); last = time.time() - t1
        et_total.append(time.time() - t0); et_last.append(last)

m = lambda x: round(float(np.mean(x)), 4) if x else None
res |= {"etpa": {"call_sec": m(et_total), "last_turn_sec": m(et_last)},
        "stream": {"call_sec": m(st_total), "per_turn_sec_amortised": m([x / len(c["turns"]) for x, c in zip(st_total, calls)])}}
res["etpa"]["per_turn_sec"] = m([x / len(c["turns"]) for x, c in zip(et_total, calls)])
res["speedup_call"] = round(m(et_total) / m(st_total), 2)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res, indent=1))
