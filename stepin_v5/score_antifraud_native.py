# -*- coding: utf-8 -*-
"""Score AntiFraud-SFT native-prompt dumps (stepin_v5/zs_antifraud_native.py) on the current seen test split.

Per-turn is_fraud -> action (rule of the paper's Appendix D.2 / reviewer note):
    not fraud               -> NONE
    fraud, previous not      -> STRONG        (first turn counts as "previous not fraud")
    fraud, previous fraud    -> NONE          (already warned)
An unparseable reply counts as "not fraud". Scored with metrics_v2.call_detail + metrics_tip.agg (events_v2, the
scorer of every other row); A-F1 is reported as "--" in the paper (the model cannot choose CAUTION/STRONG/REMEDIATE).
Works on a partial dump: only calls already written are scored (reported per language with call counts).

    envs/fraudgen/bin/python stepin_v5/score_antifraud_native.py runs/zs_native/AntiFraud-SFT
"""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "stepin_v3")]
from common4 import load_split, lang_of                                   # noqa: E402
from metrics_v2 import events_v2, call_detail                              # noqa: E402
from metrics_tip import agg                                                # noqa: E402

D = sys.argv[1]; LS = ["en", "ko", "zh", "hi", "hi-en"]
K = ["TIP", "TIR", "TI-F1", "PHIR", "RR", "NID", "BCFAR", "PIR", "B-F1", "A-F1"]


def to_actions(preds):
    acts, prev = [], False
    for p in preds:
        acts.append("STRONG" if p and not prev else "NONE"); prev = bool(p)
    return acts


dec = {}
for f in glob.glob(os.path.join(D, "*_test.jsonl")):
    for r in map(json.loads, filter(str.strip, open(f, encoding="utf-8"))):
        dec[r["id"]] = sorted(r["decisions"], key=lambda x: x["turn"])
calls = [c for c in load_split("test") if c["id"] in dec]
dets = {L: [] for L in LS}; unparsed = n_turn = 0
for c in calls:
    ds = dec[c["id"]]; turn_ids = [t["index"] for t in c["turns"]]
    by = {x["turn"]: x["is_fraud"] for x in ds}
    unparsed += sum(by.get(t) is None for t in turn_ids); n_turn += len(turn_ids)
    acts = to_actions([bool(by.get(t)) for t in turn_ids])
    dets[lang_of(c)].append(call_detail(c, {(c["id"], t): a for t, a in zip(turn_ids, acts)}, events_v2(c)))
res = {"n_calls": len(calls), "unparsed_turn_pct": round(100 * unparsed / max(1, n_turn), 2), "by_lang": {}}
for L in LS:
    if dets[L]:
        m = agg(dets[L]); res["by_lang"][L] = {k: round(100 * m[k], 2) for k in K} | {"n_calls": len(dets[L])}
full = [L for L in LS if L in res["by_lang"]]
res["avg_over_langs_present"] = {k: round(sum(res["by_lang"][L][k] for L in full) / len(full), 2) for k in K}
res["pooled"] = {k: round(100 * v, 2) for k, v in agg(sum(dets.values(), [])).items() if k in K}
json.dump(res, open(os.path.join(D, "scores.json"), "w"), indent=1)
print(f"calls scored {len(calls)}  unparsed turns {res['unparsed_turn_pct']}%")
print("| Lang | calls | " + " | ".join(K) + " |")
for L in full:
    r = res["by_lang"][L]; print(f"| {L} | {r['n_calls']} | " + " | ".join(f"{r[k]:.2f}" for k in K) + " |")
print("| Avg | | " + " | ".join(f"{res['avg_over_langs_present'][k]:.2f}" for k in K) + " |")
