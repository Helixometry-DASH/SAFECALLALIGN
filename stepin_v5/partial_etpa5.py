# Interim ETPA vs STEP-IN on ONLY the test calls ETPA has finished so far (same calls for both; read-only, CPU).
# ETPA calibrated = per-language conformal (eps 5%) on the calibration calls finished so far (same rule as summ5.py).
# STEP-IN = saved decisions of runs/stepin_v5_all5/abl_opt/full (calibrated = its deployed 5% rule).
import glob, json, math, sys
import numpy as np
R = "/home/girish/Girish/SAFECALLALIGN"
sys.path[:0] = [f"{R}/stepin_v5", f"{R}/scripts", f"{R}/stepin_v3"]
from common4 import load_split, lang_of, LANGS
from metrics_v2 import events_v2, call_detail
from metrics_tip import agg
KEYS = ("A-F1", "TIP", "TIR", "TI-F1", "PHIR", "RR", "NID", "BCFAR", "PIR"); ACT = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
PV = f"{R}/runs/stepin_v5_all5/prev_all5"; SI = f"{R}/runs/stepin_v5_all5/abl_opt/full"
def read(split):
    D = {}
    for f in glob.glob(f"{PV}/dec_{split}.s*.jsonl"):
        for l in open(f):
            r = json.loads(l); D[r["id"]] = r
    return D
def lodds(x):
    x = np.asarray(x, np.float64); m = x[1:].max(); return m + math.log(np.exp(x[1:] - m).sum()) - x[0]
cal = read("calib"); tau = {}
for L in LANGS:
    S = sorted(max(lodds(x) for x in r["logits"]) for r in cal.values() if r["lang"] == L)
    k = math.ceil((len(S) + 1) * 0.95); tau[L] = S[k - 1] if 0 < k <= len(S) else float("inf")
print("calibration calls per language:", {L: sum(r["lang"] == L for r in cal.values()) for L in LANGS})
for split in ("test", "test_unseen"):
    D = read(split)
    if not D:
        print(f"\n{split}: no ETPA calls yet"); continue
    calls = [c for c in load_split(split) if c["id"] in D]
    SD = {json.loads(l)["id"]: json.loads(l) for l in open(f"{SI}/decisions_{split}.jsonl")}
    nf = sum(c["variant"] == "fraud" for c in calls)
    print(f"\n{split}: {len(calls)} calls ({nf} fraud, {len(calls) - nf} legitimate); languages {sorted({lang_of(c) for c in calls})}")
    print(f"{'model':32s}" + "".join(f"{k:>8s}" for k in KEYS))
    for name, rule in (("ETPA (uncalibrated)", "u"), ("ETPA (calibrated 5%)", "c"), ("STEP-IN (uncalibrated)", "uncalibrated"), ("STEP-IN (calibrated 5%)", "calibrated")):
        P = {}
        for c in calls:
            if rule in ("u", "c"):
                for t, x in enumerate(D[c["id"]]["logits"]):
                    P[(c["id"], t)] = ACT[int(np.argmax(x))] if rule == "u" else (ACT[int(np.argmax(x[1:])) + 1] if lodds(x) > tau[lang_of(c)] else "NONE")
            else:
                for t, x in enumerate(SD[c["id"]][rule]):
                    P[(c["id"], t)] = x
        m = agg([call_detail(c, P, events_v2(c)) for c in calls])
        print(f"{name:32s}" + "".join(f"{100 * m[k]:8.2f}" for k in KEYS))
