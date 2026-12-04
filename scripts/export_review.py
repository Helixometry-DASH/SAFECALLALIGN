# -*- coding: utf-8 -*-
"""Pick a review sample and write it as the JSON the review page embeds.

Spread over fraud_type and requested_action rather than taken off the top, so a reviewer
reading 24 calls sees 24 different situations. Earlier samples were the first N records,
which in a sharded run means 24 calls from one profile block.
"""
import argparse, collections, json, os, random, sys

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.src, encoding="utf-8")]
pairs = collections.defaultdict(dict)
for r in rows:
    pairs[r["pair_id"]][r["variant"]] = r
full = [p for p in pairs.values() if "fraud" in p and "benign" in p]

# Stratify by requested_action FIRST, then spread over fraud_type inside each.
# Taking one per fraud_type alone gave 20 of 24 money transfers, because the corpus is
# 80% transfers - which mirrors the data but shows a reviewer almost one situation.
rng = random.Random(a.seed)
rng.shuffle(full)
by_act = collections.defaultdict(list)
for p in full:
    by_act[p["fraud"]["requested_action"]].append(p)

picked, seen_type = [], set()
acts = sorted(by_act, key=lambda k: -len(by_act[k]))
# round-robin over the ask types, preferring a fraud_type not picked yet
while len(picked) < a.n and any(by_act.values()):
    for k in acts:
        if len(picked) >= a.n or not by_act[k]:
            continue
        pool = by_act[k]
        j = next((i for i, p in enumerate(pool)
                  if p["fraud"]["fraud_type"] not in seen_type), 0)
        p = pool.pop(j)
        seen_type.add(p["fraud"]["fraud_type"])
        picked.append(p)

out = []
for p in picked[:a.n]:
    f, b = p["fraud"], p["benign"]
    out.append({
        "id": f["pair_id"],
        "type": f["fraud_type"], "ask": f["requested_action"],
        "entity": f["impersonated_entity"], "region": f.get("region"),
        "caller": f["caller_name"], "callee": f["callee_name"],
        "role": f.get("caller_role_spoken"),
        "fork": f["divergence_turn"], "n": f["n_turns"],
        "turns_f": [[t["speaker"], t["text"]] for t in f["turns"]],
        "turns_b": [[t["speaker"], t["text"]] for t in b["turns"]],
    })
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{len(out)} pairs -> {a.out}")
print("fraud types:", len(set(x['type'] for x in out)),
      " asks:", collections.Counter(x['ask'] for x in out).most_common())
