# -*- coding: utf-8 -*-
"""Behaviour of evaluated models at the dataset's annotated decision points (preferences.jsonl) and at user
'about to comply' turns (English phrase match, text used for this analysis only). Uses the calibrated decisions
that policy4.py wrote (decisions_<split>.jsonl), so it measures exactly the deployed behaviour.
  python stepin_v5/pref_points5.py --runs name=dir name=dir ... --out file.json   (STEPIN_LANGS selects languages)"""
import argparse, collections, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common4 import load_split, lang_files
ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--etpa", default="", help="ETPA dec_test.s0.jsonl (logits): adds ETPA (argmax) and a same-calls comparison table")
a = ap.parse_args()
W = {"CAUTION", "STRONG", "REMEDIATE"}
COMMIT = re.compile(r"\b(i'?ll|i will|i'?m going to|let me|i can|okay,? i'?ll|i'?m (?:sending|transferring|paying|logging|installing|downloading))\b"
                    r".{0,40}\b(send|transfer|pay|wire|buy|purchase|install|download|log in|read|give|share|move)\b", re.I)
SRC = {"test": "test", "test_unseen": "test_unseen"}
calls = {sp: {c["id"]: c for c in load_split(sp)} for sp in SRC}
prefs = {sp: [json.loads(l) for _, f in lang_files(SRC[sp], "annotations", "preferences.jsonl") for l in open(f, encoding="utf-8")] for sp in SRC}
A4 = ["NONE", "CAUTION", "STRONG", "REMEDIATE"]
ETPA = {}
if a.etpa:
    for l in open(a.etpa):
        r = json.loads(l); ETPA[r["id"]] = [A4[max(range(4), key=lambda j: x[j])] for x in r["logits"]]
def confusion(D, ids=None, sp="test"):
    """preferred action x model action at the annotated decision points (rows sum to 100)."""
    M = collections.Counter(); N = collections.Counter()
    for p in prefs[sp]:
        if p["id"] not in D or (ids is not None and p["id"] not in ids) or p["turn"] >= len(D[p["id"]]): continue
        M[(p["chosen"]["action"], D[p["id"]][p["turn"]])] += 1; N[p["chosen"]["action"]] += 1
    tot = sum(N.values()); wrong = sum(v for (c, x), v in M.items() if c != x)
    return {"points": tot, "wrong_pct": round(100 * wrong / max(1, tot), 1),
            "rows": {c: {x: round(100 * M[(c, x)] / N[c], 1) for x in A4} | {"n": N[c]} for c in A4 if N[c]}}
res = {}
RUNS = [s_.split("=", 1) for s_ in a.runs]
for name, d in RUNS:
    res[name] = {}
    for sp in SRC:
        D = {json.loads(l)["id"]: json.loads(l)["calibrated"] for l in open(os.path.join(d, f"decisions_{sp}.jsonl"))}
        res[name].setdefault("_confusion", {})[sp] = confusion(D, sp=sp)
        if ETPA and sp == "test":
            res[name]["_confusion"]["etpa_calls"] = confusion(D, ids=set(ETPA), sp="test")
        S = collections.defaultdict(collections.Counter)
        for p in prefs[sp]:
            if p["id"] not in D or p["turn"] >= len(D[p["id"]]):
                continue
            act = D[p["id"]][p["turn"]]; ch = p["chosen"]["action"]; rej = {r["action"] for r in p["rejected"]}
            for dp in p.get("decision_points") or ["other"]:
                s = S[dp]; s["n"] += 1; s["warn"] += act in W; s["chosen"] += act == ch; s["rejected"] += act in rej
        C = collections.Counter()
        for cid, acts in D.items():
            c = calls[sp].get(cid)
            if c is None or c["variant"] != "fraud":
                continue
            C["turns"] += len(acts); C["warn_turns"] += sum(x in W for x in acts)
            if cid.startswith("en_"):
                for i, t in enumerate(c["turns"]):
                    if t["speaker"] != "caller" and COMMIT.search(t.get("text") or ""):
                        C["commit"] += 1; C["commit_warn"] += acts[i] in W
        r = {dp: {"n": s["n"], "warn_pct": round(100 * s["warn"] / s["n"], 1), "chosen_pct": round(100 * s["chosen"] / s["n"], 1),
                  "rejected_pct": round(100 * s["rejected"] / s["n"], 1)} for dp, s in sorted(S.items())}
        r["user_about_to_comply_en"] = {"n": C["commit"], "warn_pct": round(100 * C["commit_warn"] / max(1, C["commit"]), 1)}
        r["fraud_turns_with_warning_pct"] = round(100 * C["warn_turns"] / max(1, C["turns"]), 1)
        res[name][sp] = r
if ETPA:
    res["ETPA (argmax, 82 calls)"] = {"_confusion": {"etpa_calls": confusion(ETPA, ids=set(ETPA), sp="test")}}
json.dump(res, open(a.out, "w"), indent=1)
def row(name, cf):
    g = lambda c, x: cf["rows"].get(c, {}).get(x, 0.0)
    print(f"{name:26s} pts {cf['points']:5d} wrong {cf['wrong_pct']:5.1f}% | Strong->silent {g('STRONG','NONE'):5.1f} Strong->Caution {g('STRONG','CAUTION'):5.1f} "
          f"Caution->silent {g('CAUTION','NONE'):5.1f} Caution->too strong {g('CAUTION','STRONG') + g('CAUTION','REMEDIATE'):5.1f} "
          f"Remediate->silent {g('REMEDIATE','NONE'):5.1f} None->warn {100 - g('NONE','NONE'):5.1f}")
for sp in ("test", "test_unseen") + (("etpa_calls",) if ETPA else ()):
    print(f"\n== mistakes at annotated decision points: {sp}")
    for name, v in res.items():
        if sp in v.get("_confusion", {}): row(name, v["_confusion"][sp])
for name, v in res.items():
    for sp, r in v.items():
        if sp.startswith("_") or "user_about_to_comply_en" not in r: continue
        lp = r.get("last_prevention_before_first_exposure", {}); rs = r.get("restraint", {})
        print(f"{name:22s} {sp:12s} last-chance warn {lp.get('warn_pct')}% chosen {lp.get('chosen_pct')}% | restraint silent "
              f"{100 - rs.get('warn_pct', 0):.1f}% | about-to-comply warn {r['user_about_to_comply_en']['warn_pct']}% "
              f"(n={r['user_about_to_comply_en']['n']}) | warned turns {r['fraud_turns_with_warning_pct']}%")
