# -*- coding: utf-8 -*-
"""Detection-style comparison that is FAIR to single-alert baselines (user request 12-29): every system is judged on
what a single alert can do, plus the full 9 metrics. Per fraud call, e1 = its first protective event (window [l, v]):
  DetR      : fraud calls with any warning                       (call-level detection rate)
  E1-hit    : a warning inside e1's window with an accepted action (first event served)
  E1-early  : a warning before e1 opens                          (= PIR)
  E1-NID    : normalised delay to the first warning in e1's window, 1 if missed (lower = earlier)
  BCFAR     : benign calls with any warning
  Call-F1   : F1 of fraud-vs-benign at call level (warned = predicted fraud)
Systems (same calls, same final-model features): STEP-IN (final) at eps 1% / 2% / uncalibrated (decision files),
SCoRL (scorl5.py head), fraud score + threshold rules (fraud_threshold5.py logic, prefix skipped and not).
    python stepin_v5/first_event5.py --out runs/stepin_v5_all5/baselines/first_event.json
"""
import argparse, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "stepin_v3")]
import torch, torch.nn as nn
from common4 import load_split, ACTIONS, HARM, lang_of, LANGS
from metrics_v2 import events_v2, call_detail, WARN
from metrics_tip import agg
ap = argparse.ArgumentParser()
ap.add_argument("--feat", default="runs/stepin_v5_all5/e2e5/train/ep1/feat"); ap.add_argument("--out", required=True)
ap.add_argument("--scorl", default="runs/stepin_v5_all5/baselines/scorl_s0/head.pt")
a = ap.parse_args(); torch.set_num_threads(2)
O = os.path.join(ROOT, "runs/stepin_v5_all5"); EXPOSED = HARM.index("EXPOSED")
K = ("A-F1", "TIP", "TIR", "TI-F1", "PHIR", "RR", "NID", "BCFAR", "PIR")
sc = nn.Sequential(nn.Linear(2048, 768), nn.ReLU(), nn.Linear(768, 2)); sc.load_state_dict(torch.load(os.path.join(ROOT, a.scorl))); sc.eval()


def load(split):
    D = []
    for c in load_split(split):
        x = torch.load(os.path.join(ROOT, a.feat, split, c["id"] + ".pt")); pf = x["p"]["F"][:, 1].float().clamp(1e-6, 1 - 1e-6)
        with torch.no_grad():
            lp = torch.log_softmax(sc(x["z"].float()), -1)
        D.append({"c": c, "lo": (torch.log(pf) - torch.log1p(-pf)).numpy(), "A": (x["p"]["A"][:, 1:].float().argmax(-1) + 1).numpy(),
                  "H": x["p"]["H"].float().argmax(-1).numpy(), "sc": (lp[:, 1] - lp[:, 0]).numpy(),
                  "evs": events_v2(c), "fraud": c["variant"] == "fraud", "L": lang_of(c)})
    return D


def first_cross(s, tau, start):
    return next((t for t in range(start, len(s)) if s[t] > tau), None)


def rule_acts(d, tau, rule, start):
    T = len(d["lo"]); out = [0] * T
    s = d["sc"] if rule == "SCoRL" else d["lo"]; f = first_cross(s, tau, start)
    if f is None:
        return out
    if rule == "FS-early":
        out[f] = 3 if d["H"][f] == EXPOSED else 2; return out
    out[f] = int(d["A"][f]); last = out[f]
    if rule == "FS-rewarn":
        for t in range(f + 1, T):
            if d["lo"][t] > tau and int(d["A"][t]) != last:
                out[t] = last = int(d["A"][t])
    return out


def taus_for(CA, rule, eps, start):
    if eps is None:
        return {L: 0.0 for L in LANGS}
    out = {}
    for L in LANGS:
        S = sorted(float((d["sc"] if rule == "SCoRL" else d["lo"])[start:].max()) if len(d["lo"]) > start else -1e9 for d in CA if d["L"] == L)
        k = math.ceil((len(S) + 1) * (1 - eps)); out[L] = S[k - 1] if k <= len(S) else float("inf")
    return out


def first_event(D, actmap):
    fr = [d for d in D if d["fraud"]]; be = [d for d in D if not d["fraud"]]
    det = hit = early = 0; nid = []
    for d in fr:
        acts = actmap[d["c"]["id"]]; w = [t for t, x in enumerate(acts) if x in WARN]; det += bool(w)
        e = min(d["evs"], key=lambda e: e["l"]) if d["evs"] else None
        if e is None:
            continue
        early += any(t < e["l"] for t in w)
        inw = [t for t in w if e["l"] <= t <= e["v"] and acts[t] in e["accept"]]
        hit += bool(inw); nid.append((inw[0] - e["l"]) / (e["v"] - e["l"] + 1) if inw else 1.0)
    fa = sum(any(x in WARN for x in actmap[d["c"]["id"]]) for d in be)
    p = det / max(1, det + fa); r = det / max(1, len(fr))
    return {"DetR": round(100 * r, 2), "E1-hit": round(100 * hit / len(fr), 2), "E1-early": round(100 * early / len(fr), 2),
            "E1-NID": round(100 * sum(nid) / len(nid), 2), "BCFAR": round(100 * fa / len(be), 2), "Call-F1": round(100 * 2 * p * r / max(1e-9, p + r), 2)}


def full(D, actmap):
    dets = [call_detail(d["c"], {(d["c"]["id"], t): x for t, x in enumerate(actmap[d["c"]["id"]])}, d["evs"]) for d in D]
    m = agg(dets); return {k: round(100 * m[k], 2) for k in K}


CA = load("calib"); res = {}
SP = {"test": load("test"), "test_unseen": load("test_unseen")}
for sp, D in SP.items():
    R = {}
    for lab, path, key in (("STEP-IN eps1", "pirfix/L_cu1.0_cb1/decisions_{}.jsonl", "calibrated"), ("STEP-IN eps2", "e2e5/cal2pct/decisions_{}.tuned.jsonl", "calibrated"),
                           ("STEP-IN uncal", "e2e5/refresh_ep1_b0.3_rep1.5/decisions_{}.jsonl", "uncalibrated")):
        am = {r["id"]: r[key] for r in map(json.loads, open(os.path.join(O, path.format(sp))))}
        R[lab] = {"first_event": first_event(D, am), "full": full(D, am)}
    for rule, start in (("SCoRL", 0), ("FS-single", 0), ("FS-single", 4), ("FS-early", 4), ("FS-rewarn", 0), ("FS-rewarn", 4)):
        for eps in (0.01, 0.02, None):
            taus = taus_for(CA, rule, eps, start)
            am = {d["c"]["id"]: [ACTIONS[x] for x in rule_acts(d, taus[d["L"]], rule, start)] for d in D}
            lab = f"{rule}{' skip4' if start else ''} {'uncal' if eps is None else 'eps' + str(int(100 * eps))}"
            R[lab] = {"first_event": first_event(D, am), "full": full(D, am)}
    res[sp] = R
    for lab, v in R.items():
        print(f"{sp:11s} {lab:24s} " + " ".join(f"{k} {x:6.2f}" for k, x in v["first_event"].items()) + " | TI-F1 " + f"{v['full']['TI-F1']:6.2f} NID {v['full']['NID']:6.2f}", flush=True)
json.dump(res, open(os.path.join(ROOT, a.out), "w"), indent=1)
print("FIRST EVENT DONE")
