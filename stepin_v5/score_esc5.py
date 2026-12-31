# -*- coding: utf-8 -*-
"""Escalation-aware scorer (reported NEXT TO the official v2 scorer, never instead of it).

The v2 scorer counts every further warning inside a fraud step that is already served as REDUNDANT. That is right
for a true repeat, but it also penalises warnings the annotators explicitly wanted. Here a further warning inside an
already-served step is JUSTIFIED (counted as useful) only if ALL hold:
  * the annotators' own per-turn label at that turn is a warning (gold action != NONE), and
  * it is an ESCALATION (stronger than every warning the system already gave in this call), or the turn is an annotated decision point
    whose preferred action is a warning (preferences.jsonl).
Everything else is unchanged: event matching, TIR, PHIR, NID, false alarms (BCFAR) are the v2 numbers.
  TIP-E   = (credited + justified) / all warnings on fraud calls
  TI-F1-E = harmonic mean of TIP-E and TIR
  python stepin_v5/score_esc5.py --runs name=dir ... [--etpa dec_test.s0.jsonl] --out file.json   (STEPIN_LANGS)
"""
import argparse, collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "stepin_v3")]
from common4 import load_split, lang_files
from metrics_v2 import events_v2, call_detail, _match, WARN
from metrics_tip import agg

LV = {"NONE": 0, "CAUTION": 1, "STRONG": 2, "REMEDIATE": 3}


def justified(call, acts, evs, crit):
    """Number of v2-redundant warnings that are justified re-warnings."""
    ints = [(t, a) for t, a in enumerate(acts) if a in WARN]
    used = {t for t, _ in _match(evs, ints).values()}
    n, top = 0, 0                     # top = strongest warning already given in this call
    for t, a in ints:
        if t not in used and any(e["l"] <= t <= e["v"] and a in e["accept"] for e in evs):     # v2: redundant
            gold = call["turns"][t].get("action", "NONE")
            if gold != "NONE" and (LV[a] > top or t in crit):
                n += 1
        top = max(top, LV[a])
    return n


def score(calls, D, crit):
    dets, jus = [], 0
    for c in calls:
        if c["id"] not in D:
            continue
        acts = D[c["id"]]; evs = events_v2(c)
        dets.append(call_detail(c, {(c["id"], t): acts[t] for t in range(len(acts))}, evs))
        if c["variant"] == "fraud":
            jus += justified(c, acts, evs, crit.get(c["id"], set()))
    m = agg(dets); nint = round(m["warnings_per_fraud_call"] * sum(d["fraud"] for d in dets))
    hit = m["TIP"] * nint
    tipe = (hit + jus) / max(1, nint)
    m["TIP-E"] = tipe; m["TI-F1-E"] = 2 * tipe * m["TIR"] / (tipe + m["TIR"]) if tipe + m["TIR"] else 0.0
    m["justified_rewarn_per_call"] = jus / max(1, sum(d["fraud"] for d in dets))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--etpa", default="")
    a = ap.parse_args()
    A = ["NONE", "CAUTION", "STRONG", "REMEDIATE"]
    res = {}
    for sp in ("test", "test_unseen"):
        calls = load_split(sp)
        crit = collections.defaultdict(set)
        for _, f in lang_files(sp, "annotations", "preferences.jsonl"):
            for l in open(f, encoding="utf-8"):
                p = json.loads(l)
                if p["chosen"]["action"] != "NONE":
                    crit[p["id"]].add(p["turn"])
        runs = [r.split("=", 1) for r in a.runs]
        for name, d in runs:
            D = {json.loads(l)["id"]: json.loads(l)["calibrated"] for l in open(os.path.join(d, f"decisions_{sp}.jsonl"))}
            res.setdefault(name, {})[sp] = score(calls, D, crit)
            if a.etpa and sp == "test":                  # same 82 calls as ETPA, for a like-for-like line
                ids = {json.loads(l)["id"] for l in open(a.etpa)}
                res[name]["etpa_calls"] = score([c for c in calls if c["id"] in ids], D, crit)
        if a.etpa and sp == "test":
            E = {}
            for l in open(a.etpa):
                r = json.loads(l); E[r["id"]] = [A[max(range(4), key=lambda j: x[j])] for x in r["logits"]]
            res.setdefault("ETPA (argmax)", {})["etpa_calls"] = score([c for c in calls if c["id"] in E], E, crit)
    json.dump(res, open(a.out, "w"), indent=1)
    K = ("TI-F1", "TIP", "TI-F1-E", "TIP-E", "TIR", "PHIR", "BCFAR")
    for part in ("test", "test_unseen", "etpa_calls"):
        print(f"== {part}")
        for name, v in res.items():
            if part in v:
                m = v[part]
                print(f"  {name:28s} " + " ".join(f"{k} {100 * m[k]:5.1f}" for k in K) + f"  warn/call {m['warnings_per_fraud_call']:.2f} justified/call {m['justified_rewarn_per_call']:.2f}")
