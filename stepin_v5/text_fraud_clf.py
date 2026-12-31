# -*- coding: utf-8 -*-
"""Transcript-only fraud vs benign classifier (user request 12-31): a simple streaming TEXT baseline.

Model: hashed features of each turn (speaker-tagged char 2-4-grams + words, 2^20 buckets, binary), linear score per turn
s_t = w.x_t; prefix logit at turn t = b + mean_{tau<=t} s_tau  (only what has been said so far).
Label of a prefix: 1 iff fraud call and t >= MASK_PREFIX (the per-turn F label the ears learn; twins share the prefix).
Train on train; L2 chosen on Dev (devsel) by prefix BCE. Threshold: per-language split-conformal eps on calib benign calls
(max prefix logit per call) + the uncalibrated rule (p > 0.5). Streaming actions: first crossing -> STRONG, else NONE
(the AntiFraud-SFT rule). Scored with metrics_v2.call_detail + metrics_tip.agg on test and test_unseen.
    PYTHONHASHSEED=0 envs/fraudgen/bin/python stepin_v5/text_fraud_clf.py --out runs/stepin_v5_all5/text_clf
"""
import argparse, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "stepin_v3")]
from common4 import load_split, lang_of, MASK_PREFIX                        # noqa: E402
from metrics_v2 import events_v2, call_detail                               # noqa: E402
from metrics_tip import agg                                                 # noqa: E402
import torch                                                                # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--eps", type=float, default=0.02)
ap.add_argument("--l2", default="1e-6,1e-5,1e-4"); ap.add_argument("--steps", type=int, default=300)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
assert os.environ.get("PYTHONHASHSEED") == "0", "run with PYTHONHASHSEED=0 (stable feature hashing)"
torch.manual_seed(0); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
D = 1 << 20; LS = ["en", "ko", "zh", "hi", "hi-en"]; KEYS = ("A-F1", "TIP", "TIR", "TI-F1", "PHIR", "RR", "NID", "BCFAR", "PIR", "B-F1")
t0 = time.time()


def feats(turn):
    sp = "c" if turn["speaker"] == "caller" else "v"
    s = " ".join(turn["text"].lower().split()); g = {f"{sp}w|{w}" for w in s.split()}
    for n in (2, 3, 4):
        g |= {f"{sp}{n}|{s[i:i + n]}" for i in range(len(s) - n + 1)}
    return sorted({hash(x) % D for x in g})


def build(calls):
    rows, cols, off, y, call_of = [], [], [0], [], []
    for ci, c in enumerate(calls):
        fr = c["variant"] == "fraud"
        for t in c["turns"]:
            f = feats(t); cols += f; rows += [len(y)] * len(f)
            y.append(1.0 if fr and int(t["index"]) >= MASK_PREFIX else 0.0); call_of.append(ci)
        off.append(len(y))
    X = torch.sparse_coo_tensor(torch.tensor([rows, cols]), torch.ones(len(rows)), (len(y), D)).coalesce().to_sparse_csr()
    return X, torch.tensor(y), torch.tensor(off)


def prefix_logit(X, off, w, b):
    s = (X @ w.unsqueeze(1)).squeeze(1); out = torch.empty_like(s)
    for i in range(len(off) - 1):
        lo, hi = int(off[i]), int(off[i + 1]); seg = s[lo:hi]
        out[lo:hi] = torch.cumsum(seg, 0) / torch.arange(1, hi - lo + 1, dtype=s.dtype)
    return out + b


S = {k: load_split(k) for k in ("train", "devsel", "calib", "test", "test_unseen")}
B = {k: build(v) for k, v in S.items()}
print(json.dumps({"built": {k: [len(S[k]), int(B[k][0].shape[0]), int(B[k][0].values().numel())] for k in S}, "sec": round(time.time() - t0)}), flush=True)
Xtr, ytr, otr = B["train"]; pos_w = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))
best = None
for l2 in map(float, a.l2.split(",")):
    w = torch.zeros(D, requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for st in range(a.steps):
        opt.zero_grad()
        z = prefix_logit(Xtr, otr, w, b)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, ytr, pos_weight=torch.tensor(pos_w)) + l2 * (w ** 2).sum()
        loss.backward(); opt.step()
    with torch.no_grad():
        Xd, yd, od = B["devsel"]; zd = prefix_logit(Xd, od, w, b)
        dl = float(torch.nn.functional.binary_cross_entropy_with_logits(zd, yd, pos_weight=torch.tensor(pos_w)))
        acc = float(((zd > 0).float() == yd).float().mean())
    print(json.dumps({"l2": l2, "train_loss": round(float(loss), 4), "dev_bce": round(dl, 4), "dev_turn_acc": round(100 * acc, 2), "sec": round(time.time() - t0)}), flush=True)
    if best is None or dl < best[0]:
        best = (dl, l2, w.detach().clone(), b.detach().clone())
_, L2, w, b = best
torch.save({"w": w.to_sparse(), "b": b, "l2": L2, "D": D}, os.path.join(a.out, "model.pt"))


def per_call(split):
    X, y, off = B[split]
    with torch.no_grad():
        z = prefix_logit(X, off, w, b)
    return [z[int(off[i]):int(off[i + 1])].numpy() for i in range(len(off) - 1)]


Zc = per_call("calib"); tau = {}
for L in LS:
    m = sorted(float(z.max()) for z, c in zip(Zc, S["calib"]) if lang_of(c) == L)
    k = math.ceil((len(m) + 1) * (1 - a.eps)); tau[L] = m[k - 1] if k <= len(m) else float("inf")
res = {"l2": L2, "eps": a.eps, "tau_logit": tau, "dev_bce": round(best[0], 4)}


def auroc(sc, lab):
    o = np.argsort(sc); r = np.empty(len(sc)); r[o] = np.arange(1, len(sc) + 1); P = sum(lab); N = len(lab) - P
    return (r[np.array(lab) == 1].sum() - P * (P + 1) / 2) / max(1, P * N)


for split in ("test", "test_unseen"):
    Z = per_call(split); C = S[split]
    lab = [int(c["variant"] == "fraud") for c in C]; full = [float(z[-1]) for z in Z]
    res[f"{split}_call_level_full_transcript"] = {"AUROC": round(100 * auroc(np.array(full), lab), 2),
                                                   "acc@0.5": round(100 * np.mean([(f > 0) == l for f, l in zip(full, lab)]), 2)}
    for rule in ("calibrated", "uncalibrated"):
        dets = {L: [] for L in LS}
        for z, c in zip(Z, C):
            th = tau[lang_of(c)] if rule == "calibrated" else 0.0
            acts, prev = [], False
            for x in z:
                cur = bool(x > th); acts.append("STRONG" if cur and not prev else "NONE"); prev = prev or cur
            ids = [t["index"] for t in c["turns"]]
            dets[lang_of(c)].append(call_detail(c, {(c["id"], i): ac for i, ac in zip(ids, acts)}, events_v2(c)))
        by = {L: {k: round(100 * v, 2) for k, v in agg(dets[L]).items() if k in KEYS} for L in LS}
        res[f"{split}_{rule}_by_lang"] = by
        res[f"{split}_{rule}_avg"] = {k: round(sum(by[L][k] for L in LS) / 5, 2) for k in KEYS}
json.dump(res, open(os.path.join(a.out, "eval.json"), "w"), indent=1)
for split in ("test", "test_unseen"):
    print(split, "call-level", res[f"{split}_call_level_full_transcript"])
    for rule in ("calibrated", "uncalibrated"):
        print(" ", rule, res[f"{split}_{rule}_avg"])
print("TEXT CLF DONE", round(time.time() - t0), "s", flush=True)
