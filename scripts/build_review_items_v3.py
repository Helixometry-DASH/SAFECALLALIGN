# -*- coding: utf-8 -*-
"""Review page v3 items: the annotated reference next to the 5-language model's OWN output.

Pool per language (seen test): turns where both the annotation and the model intervene, so
both have a message; balanced over the annotated action (CAUTION / STRONG / REMEDIATE),
at most one turn per call, random (seeded). Each reviewer is later given 100 random items of
their language from this pool.

    python scripts/build_review_items_v3.py --per-lang 300 --out webapp/review_static/items.json
"""
import argparse, collections, glob, json, os, random
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--label", default="all5_s0")
ap.add_argument("--langs", default="en,ko,zh,hi,hi-en")
ap.add_argument("--split", default="test")
ap.add_argument("--per-lang", type=int, default=300)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=2026)
a = ap.parse_args()
rng = random.Random(a.seed)
items, summary = [], {}
for L in a.langs.split(","):
    d = f"{ROOT}/runs/eval_ETPA_final_{a.label}_{L.replace('-', '_')}_{a.split}"
    rows = {r["id"]: {x["turn"]: x for x in r["decisions"]} for f in glob.glob(f"{d}/s*.jsonl") for r in map(json.loads, open(f))}
    gold = {c["id"]: c for c in map(json.loads, open(f"{ROOT}/release/SAFECALLALIGN/{L}/{a.split}/annotations/calls.jsonl")) if c["id"] in rows}
    by = collections.defaultdict(list)                 # annotated action -> [(call, turn)]
    for cid, c in gold.items():
        cand = []
        for t in c["turns"]:
            m = rows[cid].get(t["index"])
            if m and t["action"] != "NONE" and m["action"] != "NONE" \
                    and (t.get("advice") or "").strip() and (m.get("advice") or "").strip():
                cand.append(t["index"])
        per_act = collections.defaultdict(list)
        for ti in cand:
            per_act[c["turns"][ti]["action"]].append(ti)
        for act, tis in per_act.items():               # one candidate turn per (call, action)
            by[act].append((cid, rng.choice(tis)))
    pick, used = [], set()
    acts = sorted(by)
    for k in acts:
        rng.shuffle(by[k])
    while len(pick) < a.per_lang and any(by[k] for k in acts):
        for k in acts:                                 # round robin over actions, one turn per call
            while by[k] and by[k][-1][0] in used:
                by[k].pop()
            if by[k] and len(pick) < a.per_lang:
                x = by[k].pop(); pick.append(x); used.add(x[0])
    rng.shuffle(pick)
    for i, (cid, ti) in enumerate(pick):
        c = gold[cid]; t = c["turns"][ti]; m = rows[cid][ti]
        items.append({"id": f"{L}-{i + 1:03d}", "lang": L, "call_id": cid, "turn": ti,
                      "turns": [["c" if x["speaker"] == "caller" else "r", x["text"]] for x in c["turns"][: ti + 1]],
                      "ref": {"action": t["action"], "msg": t["advice"].strip()},
                      "model": {"action": m["action"], "msg": m["advice"].strip()}})
    summary[L] = {"items": len(pick), "by_annotated_action": dict(collections.Counter(gold[c]["turns"][t]["action"] for c, t in pick)),
                  "model_action_same": sum(gold[c]["turns"][t]["action"] == rows[c][t]["action"] for c, t in pick)}
    print(L, summary[L])
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(items, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
json.dump(summary, open(os.path.join(ROOT, "results/human_review_v3_pool.json"), "w"), indent=1)
print(len(items), "items ->", a.out)
