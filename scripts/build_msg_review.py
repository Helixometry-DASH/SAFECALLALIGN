# -*- coding: utf-8 -*-
"""Message-quality assessment, step 2: the human subset for the review page.

From the generated pairs (scripts/msg_quality_gen.py), a stratified random ~10% of the
seen-test protective turns, balanced across languages and protective actions (--per-action
per language and action). Message A / B = reference / STEPIN in random order; which side
is STEPIN is only in the private key.

    python scripts/build_msg_review.py --gen runs/msgq_all5_s0 --items-out webapp/review_static/items.json
-> items.json (page format), results/msg_quality/human_subset_key.json
"""
import argparse, collections, glob, json, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--gen", required=True)
ap.add_argument("--langs", default="en,ko,zh,hi,hi-en")
ap.add_argument("--per-action", type=int, default=130)
ap.add_argument("--items-out", required=True)
ap.add_argument("--key-out", default=f"{ROOT}/results/msg_quality/human_subset_key.json")
ap.add_argument("--seed", type=int, default=2026)
a = ap.parse_args()
rng = random.Random(a.seed)
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
items, key, tot = [], {}, 0
for L in a.langs.split(","):
    rows = [r for f in sorted(glob.glob(f"{a.gen}/{L}/s*.jsonl")) for r in rd(f)
            if r["stepin"].strip() and r["reference"].strip()]
    tot += len(rows)
    calls = {c["id"]: c for c in rd(f"{ROOT}/release/SAFECALLALIGN/{L}/test/annotations/calls.jsonl")}
    by = collections.defaultdict(list)
    for r in rows: by[r["action"]].append(r)
    pick = []
    for act in sorted(by):
        rng.shuffle(by[act]); pick += by[act][:a.per_action]
    rng.shuffle(pick)
    for i, r in enumerate(pick):
        iid = f"{L}-{i + 1:03d}"
        sf = rng.random() < 0.5
        c = calls[r["call_id"]]
        items.append({"id": iid, "lang": L, "action": r["action"],
                      "turns": [["c" if t["speaker"] == "caller" else "r", t["text"]] for t in c["turns"][:r["turn"] + 1]],
                      "A": r["stepin"] if sf else r["reference"], "B": r["reference"] if sf else r["stepin"]})
        key[iid] = {"stepin_side": "A" if sf else "B", "call_id": r["call_id"], "turn": r["turn"], "action": r["action"]}
    print(f"[{L}] {len(rows)} protective turns, picked {len(pick)} {dict(collections.Counter(r['action'] for r in pick))}")
os.makedirs(os.path.dirname(a.key_out), exist_ok=True)
json.dump(key, open(a.key_out, "w"), indent=1)
json.dump(items, open(a.items_out, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(f"{len(items)} items = {100 * len(items) / max(tot, 1):.1f}% of {tot} protective test turns -> {a.items_out}")
