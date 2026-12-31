# Final tables for STEP-IN v4 (English): every row re-scored from its saved per-turn decisions with
# stepin_v3/metrics_tip.py (2 decimals, 95% bootstrap CIs over calls), on the seen test and the unseen test.
#   python stepin_v4/score4.py --pol runs/stepin_v4_en/pol_C --out runs/stepin_v4_en/tables.json
import argparse, json, os, sys
ROOT = "/home/girish/Girish/SAFECALLALIGN"; sys.path.insert(0, f"{ROOT}/stepin_v3"); sys.path.insert(0, f"{ROOT}/stepin_v5")
from metrics_tip import score, K
from common4 import load_split
ap = argparse.ArgumentParser()
ap.add_argument("--pol", required=True); ap.add_argument("--abl", default="")
ap.add_argument("--out", required=True); ap.add_argument("--boot", type=int, default=1000)
a = ap.parse_args()
CH = json.load(open(f"{a.pol}/chosen.json"))
CALLS = {s: load_split(s) for s in ("test", "test_unseen")}


def rows_of(d, rule):
    f = {s: f"{d}/decisions_{s}.jsonl" for s in CALLS}
    if not all(os.path.exists(x) for x in f.values()):
        return None
    out = {}
    for s, calls in CALLS.items():
        dec = {json.loads(l)["id"]: json.loads(l) for l in open(f[s])}
        P = {(c["id"], t): dec[c["id"]][rule][t] for c in calls for t in range(len(c["turns"]))}
        m, _ = score(calls, P, boot=a.boot)
        out[s] = {k: m[k] for k in K} | {"warn_per_fraud_call": m["warnings_per_fraud_call"], "repeat_pct": m["redundancy"]}
    return out


P = lambda n: f"{a.pol}/{n}"
MAIN = [("SFT", P(CH["sft"]), "uncalibrated"), ("SFT + Calibration", P(CH["sft"]), "calibrated"),
        ("SFT + DPO", P("sft_dpo"), "calibrated"), ("Early Detection", P("early"), "calibrated"),
        ("GRPO", P("grpo_G8"), "calibrated"), ("Dr. GRPO", P("drgrpo_G8"), "calibrated"), ("C-GRPO", P("cgrpo_G8"), "calibrated"),
        ("Event-Grounded BC", P(CH["bc"]), "calibrated"), ("+ Corrective Supervision", P(CH["bc_corrective"]), "calibrated"),
        ("+ Trajectory DPO", P(CH["tdpo"]), "calibrated"), ("+ TIPO (STEP-IN)", P(CH["tipo"]), "calibrated")]
GRPO = [("Stage 2", P(CH["tdpo"]), "calibrated", "--"), ("GRPO", P("grpo_G8"), "calibrated", 8), ("Dr. GRPO", P("drgrpo_G8"), "calibrated", 8)] + \
       [("C-GRPO", P(f"cgrpo_G{g}"), "calibrated", g) for g in (4, 8, 16, 32)] + [("TIPO (ours)", P(CH["tipo"]), "calibrated", "--")]
res = {"main": [], "grpo": [], "ablation": [], "extra": []}
for lab, d, rule in MAIN:
    res["main"].append({"method": lab, "run": d, "rule": rule, **(rows_of(d, rule) or {})})
for lab, d, rule, g in GRPO:
    res["grpo"].append({"method": lab, "G": g, "run": d, "rule": rule, **(rows_of(d, rule) or {})})
res["extra"].append({"method": "STEP-IN, one threshold for all states", "run": P(CH["tipo"]), "rule": "single", **(rows_of(P(CH["tipo"]), "single") or {})})
res["extra"].append({"method": "BC + corrective, least-severe oracle", "run": P("bcd_least"), "rule": "calibrated", **(rows_of(P("bcd_least"), "calibrated") or {})})
if a.abl and os.path.exists(f"{a.abl}/rows.json"):
    for lab, d, rule in json.load(open(f"{a.abl}/rows.json")):
        res["ablation"].append({"method": lab, "run": d, "rule": rule, **(rows_of(d, rule) or {})})
json.dump(res, open(a.out, "w"), indent=1)
for tab in ("main", "grpo", "ablation", "extra"):
    for s in CALLS:
        print(f"\n== {tab} / {s}\n{'method':42}" + "".join(f"{k:>8}" for k in K))
        for r in res[tab]:
            if s in r:
                print(f"{(r['method'] + (' G=' + str(r['G']) if 'G' in r else '')):42}" + "".join(f"{r[s][k]['v']:8.2f}" for k in K))
