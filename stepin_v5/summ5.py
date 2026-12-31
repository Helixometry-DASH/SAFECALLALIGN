# STEP-IN v5 vs the previous all5 model, per language, seen + unseen test, uncalibrated and calibrated (eps = 5%,
# split-conformal per language on the same 500 held-out benign calls). Same scorer for both (metrics_v2 events +
# stepin_v3/metrics_tip agg). Also message completeness (share of messages that hit the 320-token cap) and length.
#   python stepin_v5/summ5.py --o runs/stepin_v5_all5            -> <o>/summary.json + summary.md
import argparse, glob, json, math, os, sys
import numpy as np
ROOT = "/home/girish/Girish/SAFECALLALIGN"
sys.path.insert(0, f"{ROOT}/stepin_v5"); sys.path.insert(0, f"{ROOT}/scripts"); sys.path.insert(0, f"{ROOT}/stepin_v3")
from common4 import load_split, lang_of, LANGS
from metrics_v2 import events_v2, call_detail
from metrics_tip import agg
ap = argparse.ArgumentParser(); ap.add_argument("--o", default=f"{ROOT}/runs/stepin_v5_all5"); ap.add_argument("--eps", type=float, default=0.05); ap.add_argument("--pol", default="")
a = ap.parse_args()
KEYS = ("A-F1", "TIP", "TIR", "TI-F1", "PHIR", "RR", "NID", "BCFAR", "PIR")
ACT = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
SPLITS = ("test", "test_unseen")
CALLS = {s: load_split(s) for s in SPLITS}
EVS = {c["id"]: events_v2(c) for s in SPLITS for c in CALLS[s]}


def metrics(calls, P):
    out = {}
    for L in LANGS + ["all"]:
        cs = [c for c in calls if L == "all" or lang_of(c) == L]
        if cs and all((c["id"], 0) in P for c in cs):
            m = agg([call_detail(c, P, EVS[c["id"]]) for c in cs]); out[L] = {k: round(100 * m[k], 2) for k in KEYS}
    return out


res = {"stepin_v5": {}, "previous_all5": {}, "messages": {}}
# ---- STEP-IN v5: every stage's saved decisions (calibrated = deployed per-language rule)
pol = a.pol or (open(f"{a.o}/best_pol.txt").read().strip() if os.path.exists(f"{a.o}/best_pol.txt") else f"{a.o}/pol_C")
if os.path.exists(f"{pol}/chosen.json"):
    CH = json.load(open(f"{pol}/chosen.json"))
    rows = [("BC", CH["bc"], "eval.json"), ("BC + corrective", CH["bc_corrective"], "eval.json"),
            ("STEP-IN (TIPO)", CH["tipo"], CH.get("eval_file", "eval.json"))]
    for lab, run, ef in rows:
        sfx = ".tuned" if ef == "eval.tuned.json" else ""
        for rule in ("uncalibrated", "calibrated"):
            for s in SPLITS:
                f = f"{pol}/{run}/decisions_{s}{sfx}.jsonl"
                if not os.path.exists(f):
                    continue
                P = {}
                for l in open(f):
                    r = json.loads(l)
                    for t, x in enumerate(r[rule]):
                        P[(r["id"], t)] = x
                res["stepin_v5"].setdefault(lab, {}).setdefault(rule, {})[s] = metrics(CALLS[s], P)
# ---- previous all5 model: logits -> uncalibrated argmax; calibrated = per-language conformal on the calib calls


def lodds(x):
    x = np.asarray(x, np.float64); m = x[1:].max()
    return m + math.log(np.exp(x[1:] - m).sum()) - x[0]


pv = f"{a.o}/prev_all5"
def read(split):
    D = {}
    for f in glob.glob(f"{pv}/dec_{split}.s*.jsonl"):
        for l in open(f):
            r = json.loads(l); D[r["id"]] = r
    return D
cal = read("calib")
if cal:
    tau = {}
    for L in LANGS:
        S = sorted(max(lodds(x) for x in r["logits"]) for r in cal.values() if r["lang"] == L)
        k = math.ceil((len(S) + 1) * (1 - a.eps)); tau[L] = S[k - 1] if k <= len(S) else float("inf")
    res["previous_all5"]["tau_per_lang"] = tau
    res["previous_all5"]["calib_calls"] = {L: sum(1 for r in cal.values() if r["lang"] == L) for L in LANGS}
    for s in SPLITS:
        D = read(s)
        if len(D) < len(CALLS[s]):
            res["previous_all5"].setdefault("incomplete", {})[s] = f"{len(D)}/{len(CALLS[s])}"
            continue
        for rule in ("uncalibrated", "calibrated"):
            P = {}
            for cid, r in D.items():
                for t, x in enumerate(r["logits"]):
                    if rule == "uncalibrated":
                        P[(cid, t)] = ACT[int(np.argmax(x))]
                    else:
                        P[(cid, t)] = ACT[int(np.argmax(x[1:])) + 1] if lodds(x) > tau[r["lang"]] else "NONE"
            res["previous_all5"].setdefault(rule, {})[s] = metrics(CALLS[s], P)
# ---- messages
for name, pat in (("STEP-IN v5 (message SFT)", f"{a.o}/resp_sft/gen_{{s}}.r*.jsonl"),
                  ("STEP-IN v5 (message SFT+DPO)", f"{a.o}/resp_dpo/gen_{{s}}.r*.jsonl"),
                  ("previous all5", f"{pv}/gen_{{s}}.s*.jsonl")):
    for s in SPLITS:
        R = [json.loads(l) for f in glob.glob(pat.format(s=s)) for l in open(f)]
        if not R:
            continue
        out = {}
        for L in LANGS:
            r = [x for x in R if x["lang"] == L]
            if r:
                out[L] = {"n": len(r), "cut_at_cap_pct": round(100 * sum(x["hit_cap"] for x in r) / len(r), 2),
                          "gen_tokens_mean": round(sum(x["gen_tokens"] for x in r) / len(r), 1),
                          "ref_tokens_mean": round(sum(x["ref_tokens"] or 0 for x in r) / len(r), 1),
                          "empty_pct": round(100 * sum(not x["generated"].strip() for x in r) / len(r), 2)}
        res["messages"].setdefault(name, {})[s] = out
json.dump(res, open(f"{a.o}/summary.json", "w"), indent=1, ensure_ascii=False)
# ---- markdown
md = ["# STEP-IN v5 (all 5 languages) vs previous all5 model", "",
      f"Calibrated = split-conformal threshold per language at eps = {a.eps:.0%} on the 500 held-out benign calls (100/lang).", ""]
for s in SPLITS:
    for rule in ("uncalibrated", "calibrated"):
        md += [f"## {s} — {rule}", "", "| model | lang | " + " | ".join(KEYS) + " |", "|---|---|" + "---|" * len(KEYS)]
        for lab, R in [("previous all5", res["previous_all5"])] + list(res["stepin_v5"].items()):
            for L, m in R.get(rule, {}).get(s, {}).items():
                md.append(f"| {lab} | {L} | " + " | ".join(f"{m[k]:.2f}" for k in KEYS) + " |")
        md.append("")
md += ["## messages (cut = hit the 320-token cap)", "", "| model | split | lang | n | cut % | gen tok | ref tok | empty % |", "|---|---|---|---|---|---|---|---|"]
for name, S in res["messages"].items():
    for s, LL in S.items():
        for L, m in LL.items():
            md.append(f"| {name} | {s} | {L} | {m['n']} | {m['cut_at_cap_pct']} | {m['gen_tokens_mean']} | {m['ref_tokens_mean']} | {m['empty_pct']} |")
open(f"{a.o}/summary.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
