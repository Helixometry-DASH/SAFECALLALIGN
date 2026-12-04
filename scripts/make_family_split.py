# -*- coding: utf-8 -*-
"""Family-holdout split: unseen fraud types are held out as WHOLE mechanism families.

Why: in the release split every unseen type has a close sibling in train
(loan_solicitation~loan_app, pix_payment~upi_payment, card_pickup_courier~courier_collection,
task_rebate~job_task), so "unseen" was nearly in-distribution. Here a family is held out
together, chosen by searching all family combinations of ~400 English pairs for the lowest
caller-text similarity (char 3-gram TF-IDF, after the fork) to the nearest training type,
averaged over the 5 languages.

Does NOT touch the release. Writes a split definition only:
    python scripts/make_family_split.py  ->  results/splits/family_holdout_v1.json
Rules: twins (fraud/benign of a pair) always share a split; the same unseen types in every
language; seen types split per type into train/val/test with the release proportions;
100 benign calibration calls per language drawn from the new val (stratified by type).
"""
import json, os, random, collections, math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL = os.path.join(ROOT, "release", "SAFECALLALIGN")
LANGS = ["en", "zh", "ko", "hi", "hi-en"]
UNSEEN_FAMILIES = {
    "courier": ["card_pickup_courier", "courier_collection"],
    "relationship": ["messenger_phishing", "romance"],
    "task_lure": ["job_task", "task_rebate"],
    "investment": ["investment"],
    "charity": ["charity_donation"],
}
UNSEEN = sorted(t for f in UNSEEN_FAMILIES.values() for t in f)
FRAC = {"train": 0.598, "val": 0.200}          # rest -> test (release seen proportions 968/324/327)
N_CALIB = 100
SEED = 0


def pairs(lang):
    out = {}
    for s in ("train", "val", "test", "test_unseen"):
        for l in open(os.path.join(REL, lang, s, "annotations", "calls.jsonl"), encoding="utf-8"):
            c = json.loads(l)
            p = out.setdefault(c["pair_id"], {"type": c["fraud_type"], "variants": set(), "old_split": s})
            p["variants"].add(c["variant"])
    return out


res = {"version": "family_holdout_v1", "unseen_types": UNSEEN, "unseen_families": UNSEEN_FAMILIES,
       "seed": SEED, "splits": {}, "calibration_benign": {}, "counts": {}}
for L in LANGS:
    P = pairs(L)
    bad = [p for p, v in P.items() if v["variants"] != {"fraud", "benign"}]
    rng = random.Random(f"{SEED}-{L}")
    by = collections.defaultdict(list)
    for pid, v in P.items():
        if pid not in bad:
            by[v["type"]].append(pid)
    sp = {"train": [], "val": [], "test": [], "test_unseen": []}
    for t in sorted(by):
        ids = sorted(by[t]); rng.shuffle(ids)
        if t in UNSEEN:
            sp["test_unseen"] += ids; continue
        n = len(ids); ntr = round(n * FRAC["train"]); nva = round(n * FRAC["val"])
        sp["train"] += ids[:ntr]; sp["val"] += ids[ntr:ntr + nva]; sp["test"] += ids[ntr + nva:]
    # calibration: 100 benign calls from val, round-robin over types
    vb = collections.defaultdict(list)
    for pid in sp["val"]:
        vb[P[pid]["type"]].append(pid)
    for t in vb:
        rng.shuffle(vb[t])
    cal, k = [], 0
    while len(cal) < N_CALIB:
        for t in sorted(vb):
            if k < len(vb[t]) and len(cal) < N_CALIB:
                cal.append(vb[t][k] + "__benign")
        k += 1
    # checks
    allp = [p for s in sp.values() for p in s]
    assert len(allp) == len(set(allp)), "pair in two splits"
    assert not ({P[p]["type"] for p in sp["train"] + sp["val"] + sp["test"]} & set(UNSEEN)), "unseen type leaked"
    assert {P[p]["type"] for p in sp["test_unseen"]} == set(UNSEEN) & set(by)
    res["splits"][L] = {s: sorted(v) for s, v in sp.items()}
    res["calibration_benign"][L] = sorted(cal)
    moved = collections.Counter((P[p]["old_split"], s) for s, v in sp.items() for p in v)
    res["counts"][L] = {"pairs": {s: len(v) for s, v in sp.items()}, "incomplete_pairs_dropped": len(bad),
                        "moved_from_old_split": {f"{a}->{b}": n for (a, b), n in sorted(moved.items())}}
    print(L, res["counts"][L]["pairs"], "dropped", len(bad))

out = os.path.join(ROOT, "results", "splits", "family_holdout_v1.json")
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
print("wrote", out)
