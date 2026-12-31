# Score the staged English model (runs/stepin_new_en) on the new seen test: one row per stage.
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from metrics_tip import score, K
O = os.path.join(ROOT, "runs/stepin_new_en")
R = os.environ.get("SAFECALLALIGN_RELEASE", "/media/mainNAS/DATASET/SAFECallAlign")
calls = [json.loads(l) for l in open(f"{R}/en/test/annotations/calls.jsonl", encoding="utf-8")]
ROWS = [("p0_sft_head", "Stage 1 SFT head (no state)"), ("p1_bc", "+ speak-only cloning (state)"),
        ("p2_tipo", "+ TIPO"), ("p3_tdpo", "+ trajectory DPO (full model)")]
res = {"test": "en seen test, new split", "calls": len(calls), "rows": {}}
for d, name in ROWS:
    f = os.path.join(O, d, "decisions_test.jsonl")
    if not os.path.exists(f):
        continue
    dec = {json.loads(l)["id"]: json.loads(l) for l in open(f)}
    row = {"name": name}
    for rule in ("calibrated", "uncalibrated"):
        P = {(c["id"], t): dec[c["id"]][rule][t] for c in calls for t in range(len(c["turns"]))}
        row[rule], _ = score(calls, P)
    res["rows"][d] = row
lf = os.path.join(O, "latency_test40.jsonl")
if os.path.exists(lf):
    dl = [x["latency_s"] for l in open(lf) for x in json.loads(l)["decisions"] if x.get("latency_s") is not None]
    gl = [x["gen_latency_s"] for l in open(lf) for x in json.loads(l)["decisions"] if x.get("gen_latency_s") is not None]
    q = lambda v, p: round(float(np.percentile(v, p)), 2)
    res["latency_s"] = {"decision_mean": round(float(np.mean(dl)), 2), "decision_p95": q(dl, 95),
                        "advice_mean": round(float(np.mean(gl)), 2) if gl else None, "advice_p95": q(gl, 95) if gl else None,
                        "turns": len(dl), "note": "Stage-1 forward per turn; the policy head adds < 1 ms (CPU)"}
json.dump(res, open(os.path.join(O, "metrics.json"), "w"), indent=1)
for rule in ("calibrated", "uncalibrated"):
    print(f"\n== {rule}\n{'model':34}" + "".join(f"{k:>8}" for k in K) + "  warn/call  red%")
    for d, r in res["rows"].items():
        print(f"{r['name']:34}" + "".join(f"{r[rule][k]['v']:8.2f}" for k in K) + f"  {r[rule]['warnings_per_fraud_call']:8.2f} {r[rule]['redundancy']:6.2f}")
print("\nlatency:", res.get("latency_s"))
