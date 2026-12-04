# -*- coding: utf-8 -*-
"""STEP-IN v2, Phase A - perception features from the English ETPA model.

For every turn t of every English call, the ETPA model (checkpoints/etpa_final_v1: SFT -> DPO
-> advice SFT, trained on English only) hears the audio PREFIX up to t - exactly as at
inference - and we save its decision state h_t (last hidden state at the decision token),
its action logits and its extra-head predictions (fraud, evidence, harm stage). One file
per call, so the run resumes after an interruption.

    CUDA_VISIBLE_DEVICES=5 python stepin_v2/extract_etpa.py --splits train,devsel,calib,test
-> runs/stepin_v2/feat/<split>/<call id>.pt  {h: (T, H) fp16, logits, z_fraud, z_evid, z_harm}
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "stepin")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import load_split  # noqa: E402  (English splits: train / devsel / calib / test)

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default="checkpoints/etpa_final_v1")
ap.add_argument("--splits", default="train,devsel,calib,test")
ap.add_argument("--out", default="runs/stepin_v2/feat")
a = ap.parse_args()

import torch, soundfile as sf
from etpa_final import FinalETPA, ACTION_PROMPT
final = FinalETPA.load(a.bundle, device="cuda:0", mode="lowmem")
final.fast = True
H = final.heads


@torch.inference_mode()
def features(audio):
    inp = final._inputs([{"role": "user", "content": [
        {"type": "audio", "audio": audio}, {"type": "text", "text": ACTION_PROMPT}]}], audio)
    out = final.act_model(**inp, output_hidden_states=True, return_dict=True)
    h = out.hidden_states[-1][:, -1, :]
    return (h[0].float().cpu(), H["action"](h).float()[0].cpu(),
            torch.softmax(H["z_fraud"](h).float()[0], -1).cpu(),
            torch.softmax(H["z_evid"](h).float()[0], -1).cpu(),
            torch.softmax(H["z_harm"](h).float()[0], -1).cpu())


t0 = time.time(); n = 0
for split in a.splits.split(","):
    calls = load_split(split)
    d = os.path.join(a.out, split); os.makedirs(d, exist_ok=True)
    for i, c in enumerate(calls):
        f = os.path.join(d, c["id"] + ".pt")
        if os.path.exists(f):
            continue
        w, _ = sf.read(os.path.join(c["_root"], c["audio"]["path"]), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        rows = [features(w[: int(t["end_ms"] / 1000 * final.sr)]) for t in c["turns"]]
        hs, lg, zf, ze, zh = (torch.stack(x) for x in zip(*rows))
        torch.save({"h": hs.half(), "logits": lg, "z_fraud": zf, "z_evid": ze, "z_harm": zh}, f + ".tmp")
        os.replace(f + ".tmp", f)
        n += len(c["turns"])
        if i % 20 == 0:
            print(f"[{split}] {i + 1}/{len(calls)}  {n / (time.time() - t0):.2f} prefixes/s", flush=True)
    print(f"[{split}] done", flush=True)
print("all done", flush=True)
