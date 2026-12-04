# -*- coding: utf-8 -*-
"""Calibrated rows for the main ETPA models, scored with the v2 scorer (no GPU).

Per language: tau = the ceil((n+1)(1-eps))-th smallest call score over the n = 100 held-out
benign calibration calls (score = max over turns of the log-odds of intervening; same ordering
as max_t [1 - pi(NONE)], so the conformal guarantee is unchanged). The saved test outputs are
then re-decided with that fixed threshold: intervene iff log-odds > tau, with the most likely
protective action. Also: calibration validity per language (realised vs target BCFAR over
resampled calibration sets).

    python scripts/calibrate_v2.py        -> results/metrics_v2/calibrated.json
"""
import glob, json, math, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from metrics_v2 import score_v2

EPS = 0.05
ACT = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
REL = os.path.join(ROOT, "release/SAFECALLALIGN")


def lodds(x):
    x = np.asarray(x, np.float64)
    m = x[1:].max()
    return m + math.log(np.exp(x[1:] - m).sum()) - x[0]


def decide(logits, tau):
    return [ACT[int(np.argmax(l[1:])) + 1] if lodds(l) > tau else "NONE" for l in logits]


def score_of(logits):
    return max(lodds(l) for l in logits)


out = {}
for model, langs in (("all5_s0", ("en", "zh", "ko", "hi", "hi-en")), ("all4_s0", ("hi-en",))):
    for L in langs:
        f = os.path.join(ROOT, f"runs/calib_etpa/{model}/{L}.jsonl")
        if not os.path.exists(f):
            print(f"[{model}/{L}] no calibration outputs yet"); continue
        cal = [json.loads(l) for l in open(f)]
        if len(cal) < 100:
            print(f"[{model}/{L}] only {len(cal)} calibration calls"); continue
        S = sorted(score_of(r["logits"]) for r in cal)
        n = len(S); k = math.ceil((n + 1) * (1 - EPS)); tau = S[k - 1]
        rec = {"tau_logodds": tau, "n_calib": n, "k": k}
        test_benign = []
        for sp in ("test", "test_unseen"):
            d = os.path.join(ROOT, f"runs/eval_ETPA_final_{model}_{L.replace('-', '_')}_{sp}")
            rows = {r["id"]: sorted(r["decisions"], key=lambda x: x["turn"])
                    for g in sorted(glob.glob(f"{d}/s*.jsonl")) for r in map(json.loads, open(g))}
            gold = [c for c in map(json.loads, open(f"{REL}/{L}/{sp}/annotations/calls.jsonl")) if c["id"] in rows]
            P = {}
            for c in gold:
                acts = decide([x["logits"] for x in rows[c["id"]]], tau)
                for i, t in enumerate(c["turns"]):
                    P[(c["id"], t["index"])] = acts[i]
                if sp == "test" and c["variant"] == "benign":
                    test_benign.append(score_of([x["logits"] for x in rows[c["id"]]]))
            rec[sp] = score_v2(gold, P, boot=1000)
        # calibration validity: pool calibration + seen-test benign scores, resample 100 for calibration
        pool = np.array(S + test_benign); rng = np.random.default_rng(0); val = []
        for eps in (0.01, 0.02, 0.05, 0.10, 0.15, 0.20):
            kk = math.ceil(101 * (1 - eps)); real = []
            for _ in range(2000):
                idx = rng.permutation(len(pool)); c_, t_ = np.sort(pool[idx[:100]]), pool[idx[100:]]
                real.append(float(np.mean(t_ > c_[kk - 1])))
            val.append({"eps": eps, "mean": float(np.mean(real)), "p95": float(np.percentile(real, 95))})
        rec["calib_validity"] = val
        out[f"{model}/{L}"] = rec
        t = rec["test"]
        print(f"{model}/{L}: tau {tau:.2f} | seen TIR {t['TIR']:.3f} A_F1 {t['A_F1']:.3f} BCFAR {t['BCFAR']:.3f} "
              f"NID {t['NID']:.3f} PIR {t['PIR']:.3f} | validity @5% {val[2]['mean']:.3f}", flush=True)
os.makedirs(os.path.join(ROOT, "results/metrics_v2"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "results/metrics_v2/calibrated.json"), "w"), indent=1)
print("wrote results/metrics_v2/calibrated.json")
