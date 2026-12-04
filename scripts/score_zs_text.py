# -*- coding: utf-8 -*-
"""Score zero-shot dumps (text LLMs in runs/zs_text, audio LMs in runs/zs) with the official
v2 scorer on English, Korean and Hinglish (seen test), plus the 3-language average.
Missing decisions count as NONE. Writes results/zeroshot_text/scores.json and prints a table.

    envs/fraudgen/bin/python scripts/score_zs_text.py
"""
import glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from metrics_v2 import score_v2

LANGS = ("en", "ko", "hi-en")
SHOW = ("B_F1", "A_F1", "BCFAR", "TIR", "PHIR", "NID", "PIR")
REL = os.path.join(ROOT, "release/SAFECALLALIGN")
MODELS = [("Qwen2.5-72B-Instruct (AWQ)", "runs/zs_text/Q2.5-72B"),
          ("InternLM2.5-20B-Chat", "runs/zs_text/InternLM2.5-20B"),
          ("DeepSeek-R1-Distill-Qwen-32B (AWQ)", "runs/zs_text/R1-Distill-Q32B"),
          ("Qwen2-Audio-7B-Instruct", "runs/zs/Q2-A-7B-I"), ("Qwen2.5-Omni-3B", "runs/zs/Q2.5-O-3B"),
          ("Qwen2.5-Omni-7B", "runs/zs/Q2.5-O-7B"), ("Qwen3-Omni-30B-A3B", "runs/zs/Q3-O-30B-A3B"),
          ("MiniCPM-o-2.6", "runs/zs/MCPM-o-2.6"), ("MiniCPM-o-4.5", "runs/zs/MCPM-o-4.5"),
          ("Kimi-Audio-7B", "runs/zs/Kimi-A-7B"), ("AntiFraud-SFT", "runs/zs/AntiFraud-SFT")]

res = {}
for name, d in MODELS:
    per = {}
    for L in LANGS:
        fs = glob.glob(os.path.join(ROOT, d, f"{L}_test*.jsonl"))
        if not fs:
            continue
        dec = {}
        for f in fs:
            for r in map(json.loads, filter(str.strip, open(f, encoding="utf-8"))):
                dec[r["id"]] = {x["turn"]: x["action"] for x in r["decisions"]}
        calls = [json.loads(l) for l in open(f"{REL}/{L}/test/annotations/calls.jsonl") if l.strip()]
        n_all = len(calls)
        calls = [c for c in calls if c["id"] in dec]
        preds = {(c["id"], t["index"]): dec[c["id"]].get(t["index"], "NONE") for c in calls for t in c["turns"]}
        m = score_v2(calls, preds)
        m["n_calls"], m["n_gold"] = len(calls), n_all
        per[L] = m
    if not per:
        continue
    full = len(per) == len(LANGS) and all(m["n_calls"] == m["n_gold"] for m in per.values())
    avg = {k: round(sum(per[L][k] for L in per) / len(per), 4) for k in SHOW} if full else None
    res[name] = {"per_lang": per, "avg": avg, "complete": full}

os.makedirs(os.path.join(ROOT, "results/zeroshot_text"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "results/zeroshot_text/scores.json"), "w"), indent=1)
hdr = f"{'model':38s} {'lang':6s} " + " ".join(f"{k:>6s}" for k in SHOW) + "   calls"
print(hdr)
for name, r in res.items():
    for L, m in r["per_lang"].items():
        print(f"{name:38s} {L:6s} " + " ".join(f"{100 * m[k]:6.1f}" for k in SHOW) + f"   {m['n_calls']}/{m['n_gold']}")
    if r["avg"]:
        print(f"{name:38s} {'AVG':6s} " + " ".join(f"{100 * r['avg'][k]:6.1f}" for k in SHOW))
    print()
