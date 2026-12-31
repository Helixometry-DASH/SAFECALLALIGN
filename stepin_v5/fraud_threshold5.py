# -*- coding: utf-8 -*-
""""Why not just warn when the fraud probability is high?" baselines (user request 12-29). No training: the FINAL
model's own perception heads (e2e5/train/ep1/feat), so only the decision rule differs from STEP-IN.
  FS-single : one warning at the first turn where logit P(fraud) > tau; tier = the perception A head's best warning
              action at that turn; then silent (= policy4 --method early, but with the A-head tier)
  FS-early  : policy4 --method early exactly: first crossing, REMEDIATE if the harm head says EXPOSED, else STRONG
  FS-rewarn : FS-single, then a new warning whenever the A head's best warning level CHANGES while P(fraud) > tau
              (the natural "threshold + perception" heuristic: escalate / remediate when the heads change)
tau per language = split-conformal on that language's 100 benign calibration calls (score = the call's alarm score
under that rule = max over turns of logit P(fraud)) at eps in {1%, 2%, 5%}; uncalibrated = P(fraud) > 1/2.
    python stepin_v5/fraud_threshold5.py --out runs/stepin_v5_all5/baselines/fraud_threshold.json
"""
import argparse, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "stepin_v3")]
import torch
from common4 import load_split, ACTIONS, HARM, lang_of, LANGS
from metrics_v2 import events_v2, call_detail
from metrics_tip import agg
ap = argparse.ArgumentParser()
ap.add_argument("--feat", default="runs/stepin_v5_all5/e2e5/train/ep1/feat"); ap.add_argument("--out", required=True)
ap.add_argument("--start", type=int, default=0, help="first turn the rule may fire (4 = skip the shared prefix, where the F head "
                "is never trained: common4.MASK_PREFIX); scores before it are ignored, also for calibration")
a = ap.parse_args(); torch.set_num_threads(2)
EXPOSED = HARM.index("EXPOSED"); K = ("A-F1", "TIP", "TIR", "TI-F1", "PHIR", "RR", "NID", "BCFAR", "PIR")


def load(split):
    D = []
    for c in load_split(split):
        x = torch.load(os.path.join(ROOT, a.feat, split, c["id"] + ".pt")); pf = x["p"]["F"][:, 1].float().clamp(1e-6, 1 - 1e-6)
        D.append({"c": c, "lo": (torch.log(pf) - torch.log1p(-pf)).numpy(), "A": (x["p"]["A"][:, 1:].float().argmax(-1) + 1).numpy(),
                  "H": x["p"]["H"].float().argmax(-1).numpy(), "evs": events_v2(c), "fraud": c["variant"] == "fraud", "L": lang_of(c)})
    return D


def acts(d, tau, rule):
    T = len(d["lo"]); out = [0] * T; first = next((t for t in range(a.start, T) if d["lo"][t] > tau), None)
    if first is None:
        return out
    if rule == "FS-early":
        out[first] = 3 if d["H"][first] == EXPOSED else 2; return out
    out[first] = int(d["A"][first]); last = out[first]
    if rule == "FS-rewarn":
        for t in range(first + 1, T):
            if d["lo"][t] > tau and int(d["A"][t]) != last:
                out[t] = last = int(d["A"][t])
    return out


def score(D, taus, rule):
    dets = {L: [] for L in LANGS}
    for d in D:
        dets[d["L"]].append(call_detail(d["c"], {(d["c"]["id"], t): ACTIONS[x] for t, x in enumerate(acts(d, taus[d["L"]], rule))}, d["evs"]))
    r = {"ALL": agg(sum(dets.values(), []))} | {L: agg(v) for L, v in dets.items() if v}
    return {g: {k: round(100 * m[k], 2) for k in K} for g, m in r.items()}


CA, TE, TU = load("calib"), load("test"), load("test_unseen")
res = {}
for e in (0.01, 0.02, 0.05, None):
    if e is None:
        taus = {L: 0.0 for L in LANGS}; name = "uncal"
    else:
        taus = {}; name = f"eps{int(100 * e)}"
        for L in LANGS:                                   # every rule alarms iff some turn crosses tau -> one score
            S = sorted(float(d["lo"][a.start:].max()) if len(d["lo"]) > a.start else -1e9 for d in CA if d["L"] == L); k = math.ceil((len(S) + 1) * (1 - e))
            taus[L] = S[k - 1] if k <= len(S) else float("inf")
    res[name] = {"tau": taus}
    for rule in ("FS-single", "FS-early", "FS-rewarn"):
        res[name][rule] = {"test": score(TE, taus, rule), "test_unseen": score(TU, taus, rule)}
        print(name, rule, "seen", res[name][rule]["test"]["ALL"], "| unseen", res[name][rule]["test_unseen"]["ALL"], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
print("FS DONE")
