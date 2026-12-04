# -*- coding: utf-8 -*-
"""Per-language, per-split statistics for the dataset table (tab:dataset_statistics).
Fraud types = distinct types in the split; audio hours = summed call durations; turns =
all turns of all calls; danger events = metrics_etpa.events_of over fraud calls (preventive
+ remediation windows); preference pairs = chosen-rejected pairs (one per rejected response).
    python scripts/dataset_stats.py en ko zh hi hi-en
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics_etpa import events_of
R = "release/SAFECALLALIGN"
SPLITS = [("train", "Train"), ("val", "Validation"), ("test", "Test (seen types)"), ("test_unseen", "Test (unseen types)")]
out = {}
for L in sys.argv[1:]:
    rows, tot = [], {"types": set(), "fr": 0, "bn": 0, "h": 0.0, "turns": 0, "ev": 0, "pref": 0, "ann": 0}
    for sp, name in SPLITS:
        d = os.path.join(R, L, sp)
        ann = os.path.join(d, "annotations", "calls.jsonl")
        calls = [json.loads(l) for l in open(ann, encoding="utf-8")] if os.path.exists(ann) else []
        idx = [json.loads(l) for l in open(os.path.join(d, "index.jsonl"), encoding="utf-8")]
        src = calls if calls and "turns" in calls[0] and calls[0]["turns"] and "end_ms" in calls[0]["turns"][-1] else None
        # call-level facts from the audio manifests (independent of annotation)
        fr = bn = turns = 0; h = 0.0; types = set()
        keep = {c["id"] for c in calls if c.get("anchors") is not None}   # annotated calls only
        for var in ("fraud", "benign"):
            for f in sorted(x for x in os.listdir(os.path.join(d, var, "audio_meta")) if x.endswith(".json")):
                if keep and f"{f[:-5]}__{var}" not in keep:
                    continue      # e.g. the pair excluded from annotation (en_task_rebate_0027)
                m = json.load(open(os.path.join(d, var, "audio_meta", f), encoding="utf-8"))
                (fr := fr + 1) if var == "fraud" else (bn := bn + 1)
                h += m["audio"]["duration_ms"] / 3.6e6; turns += len(m["turns"])
        types = {r.get("fraud_type") for r in idx}
        annotated = [c for c in calls if c.get("anchors") is not None]
        ev = sum(len(events_of(c)) for c in annotated if c.get("variant") == "fraud")
        pp = os.path.join(d, "annotations", "preferences.jsonl")
        pref = sum(len(json.loads(l).get("rejected") or []) for l in open(pp, encoding="utf-8")) if os.path.exists(pp) else 0
        rows.append((name, len(types), fr, bn, h, turns, ev, pref, len(annotated)))
        tot["types"] |= types; tot["fr"] += fr; tot["bn"] += bn; tot["h"] += h; tot["turns"] += turns
        tot["ev"] += ev; tot["pref"] += pref; tot["ann"] += len(annotated)
    out[L] = {"rows": rows, "total": tot}
    print(f"== {L}")
    for r in rows:
        print(f"  {r[0]:22s} types {r[1]:2d} fraud {r[2]:5d} benign {r[3]:5d} hours {r[4]:6.1f} turns {r[5]:6d} events {r[6]:5d} prefs {r[7]:6d}  (annotated calls {r[8]})")
    t = tot
    print(f"  {'Total':22s} types {len(t['types']):2d} fraud {t['fr']:5d} benign {t['bn']:5d} hours {t['h']:6.1f} turns {t['turns']:6d} events {t['ev']:5d} prefs {t['pref']:6d}  (annotated calls {t['ann']})")
json.dump({L: {"rows": v["rows"], "total": {**v["total"], "types": len(v["total"]["types"])}} for L, v in out.items()},
          open("results/dataset_stats.json", "w"), indent=1)
