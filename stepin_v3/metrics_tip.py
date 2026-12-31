# Paper metrics on top of scripts/metrics_v2.py event matching: A-F1, TIP, TIR, TI-F1, PHIR, RR, NID,
# BCFAR, PIR, B-F1 (in %, 2 decimals) with bootstrap 95% CIs (fraud and benign resampled separately).
#   TIP   = credited protective actions / all protective actions on fraud calls
#   TI-F1 = harmonic mean of TIP and TIR ; RR = remedial events served (TIR on remedial events)
import os, random, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from metrics_v2 import call_detail

TIERS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
K = ("A-F1", "TIP", "TIR", "TI-F1", "PHIR", "RR", "NID", "BCFAR", "PIR", "B-F1")


def _f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def agg(dets):
    fr = [d for d in dets if d["fraud"]]; be = [d for d in dets if not d["fraud"]]
    per = {t: [0, 0, 0] for t in TIERS}
    for d in dets:
        for g, p in d["pairs"]:
            if g == p: per[g][0] += 1
            else: per[p][1] += 1; per[g][2] += 1
    tp = sum(d["flagged"] for d in fr); fp = sum(d["flagged"] for d in be)
    ev = sum(d["ev"] for d in fr); hit = sum(d["ev_hit"] for d in fr); nint = sum(d["n_int"] for d in fr)
    TIP = hit / max(1, nint); TIR = hit / max(1, ev); nid = [x for d in fr for x in d["nid"]]
    return {"A-F1": sum(_f1(*per[t]) for t in TIERS) / 4, "TIP": TIP, "TIR": TIR,
            "TI-F1": 2 * TIP * TIR / (TIP + TIR) if TIP + TIR else 0.0,
            "PHIR": sum(d["pv_hit"] for d in fr) / max(1, sum(d["pv"] for d in fr)),
            "RR": sum(d["rm_hit"] for d in fr) / max(1, sum(d["rm"] for d in fr)),
            "NID": sum(nid) / max(1, len(nid)), "BCFAR": sum(d["flagged"] for d in be) / max(1, len(be)),
            "PIR": sum(d["early"] for d in fr) / max(1, len(fr)), "B-F1": _f1(tp, fp, len(fr) - tp),
            "warnings_per_fraud_call": nint / max(1, len(fr)),
            "redundancy": sum(d["redundant"] for d in fr) / max(1, nint)}


def score(calls, preds, boot=1000, seed=0):
    """calls: annotated calls; preds[(call_id, turn)] -> action."""
    dets = [call_detail(c, preds) for c in calls]
    m = agg(dets); rng = random.Random(seed)
    fr = [d for d in dets if d["fraud"]]; be = [d for d in dets if not d["fraud"]]
    bs = {k: [] for k in K}
    for _ in range(boot):
        x = agg([rng.choice(fr) for _ in fr] + [rng.choice(be) for _ in be])
        for k in K: bs[k].append(x[k])
    out = {k: {"v": round(100 * m[k], 2), "ci": [round(100 * float(np.percentile(bs[k], 2.5)), 2),
                                                round(100 * float(np.percentile(bs[k], 97.5)), 2)] if boot else None} for k in K}
    out["warnings_per_fraud_call"] = round(m["warnings_per_fraud_call"], 2); out["redundancy"] = round(100 * m["redundancy"], 2)
    return out, dets
