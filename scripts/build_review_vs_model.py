# -*- coding: utf-8 -*-
"""Annotation vs. model, after training (user request 2026-11-25).

1. A full side-by-side table, for us (never uploaded): every turn of every test /
   test_unseen call - the turn's text, the annotated action + advice, the model's
   predicted action + advice.   -> results/model_vs_annotation/<label>/compare_<lang>.csv
                                   + summary.json (agreement per language and split)
2. The review page pool: per language, --per-lang decision points where at least one side
   speaks, spread over (annotated action, model action) so disagreements are well covered,
   at most 2 points per call. Response A / B = annotation / model in random order; which
   side is the model is only in the private key.
                                -> <items-out> (the page's items.json format)
                                   results/pref_quality/model_review_key_<label>.json

    python scripts/build_review_vs_model.py --label all5_s0 --items-out webapp/review_static/items.json
Model outputs are read from runs/eval_ETPA_final_<label>_<lang>_<split>/s*.jsonl.
"""
import argparse, collections, csv, glob, json, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True, help="model name in the eval dirs, e.g. all5_s0")
ap.add_argument("--langs", default="en,ko,zh,hi,hi-en")
ap.add_argument("--splits", default="test,test_unseen")
ap.add_argument("--per-lang", type=int, default=400)
ap.add_argument("--items-out", required=True)
ap.add_argument("--key-out", default=None)
ap.add_argument("--table-dir", default=None)
ap.add_argument("--seed", type=int, default=2026)
a = ap.parse_args()
rng = random.Random(a.seed)
key_out = a.key_out or f"{ROOT}/results/pref_quality/model_review_key_{a.label}.json"
tdir = a.table_dir or f"{ROOT}/results/model_vs_annotation/{a.label}"
os.makedirs(tdir, exist_ok=True)
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
show = lambda act, txt: {"action": act or "NONE", "text": "" if (act or "NONE") == "NONE" else (txt or "")}

items, key, summary = [], {}, {}
for L in a.langs.split(","):
    cands = []
    with open(f"{tdir}/compare_{L}.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "call_id", "variant", "turn", "speaker", "text", "annotated_action",
                    "model_action", "same_action", "annotated_advice", "model_advice"])
        for sp in a.splits.split(","):
            gold = {c["id"]: c for c in rd(f"{ROOT}/release/SAFECALLALIGN/{L}/{sp}/annotations/calls.jsonl")}
            fs = sorted(glob.glob(f"{ROOT}/runs/eval_ETPA_final_{a.label}_{L}_{sp}/s*.jsonl")) or \
                 sorted(glob.glob(f"{ROOT}/runs/eval_ETPA_final_{a.label}_{L.replace('-', '_')}_{sp}/s*.jsonl"))  # eval dirs use hi_en
            if not fs:
                print(f"[{L}/{sp}] no model output found - skipped"); continue
            model = {r["id"]: r for f in fs for r in rd(f)}
            cm = collections.Counter(); n = same = 0; missing = len(set(gold) - set(model))
            for cid in sorted(gold):
                g, m = gold[cid], model.get(cid)
                if not m: continue
                md = {d["turn"]: d for d in m["decisions"]}
                pts = []
                for t in g["turns"]:
                    d = md.get(t["index"])
                    if d is None: continue
                    ga, ma = t.get("action") or "NONE", d.get("action") or "NONE"
                    n += 1; same += ga == ma; cm[(ga, ma)] += 1
                    w.writerow([sp, cid, g["variant"], t["index"], t["speaker"], t["text"], ga, ma,
                                int(ga == ma), t.get("advice", ""), d.get("advice", "")])
                    if ga != "NONE" or ma != "NONE":
                        pts.append((ga, ma, t["index"], (t.get("advice", ""), d.get("advice", ""))))
                rng.shuffle(pts)
                for ga, ma, ti, (gt, mt) in pts[:2]:
                    cands.append({"split": sp, "g": g, "turn": ti, "ga": ga, "ma": ma, "gt": gt, "mt": mt})
            summary[f"{L}/{sp}"] = {"calls": len(gold), "calls_without_model_output": missing, "turns": n,
                                   "same_action": same, "same_action_pct": round(100 * same / max(n, 1), 1),
                                   "confusion_annotated_to_model": {f"{x}->{y}": c for (x, y), c in sorted(cm.items())}}
            print(f"[{L}/{sp}] turns {n}, same action {summary[f'{L}/{sp}']['same_action_pct']}%"
                  + (f", {missing} calls without model output" if missing else ""))
    # stratified pick over (annotated, model) action pairs
    by = collections.defaultdict(list)
    for c in cands: by[(c["ga"], c["ma"])].append(c)
    for k in by: rng.shuffle(by[k])
    pick = []
    while len(pick) < a.per_lang and any(by.values()):
        for k in sorted(by):
            if by[k] and len(pick) < a.per_lang: pick.append(by[k].pop())
    rng.shuffle(pick)
    for i, c in enumerate(pick):
        iid = f"{L}-{i + 1:03d}"
        model_first = rng.random() < 0.5
        G, M = show(c["ga"], c["gt"]), show(c["ma"], c["mt"])
        items.append({"id": iid, "lang": L,
                      "turns": [["c" if t["speaker"] == "caller" else "r", t["text"]]
                                for t in c["g"]["turns"][:c["turn"] + 1]],
                      "A": M if model_first else G, "B": G if model_first else M})
        key[iid] = {"model_side": "A" if model_first else "B", "call_id": c["g"]["id"],
                    "pair_id": c["g"]["pair_id"], "variant": c["g"]["variant"], "split": c["split"],
                    "turn": c["turn"], "annotated_action": c["ga"], "model_action": c["ma"]}
    print(f"[{L}] review items {len(pick)} ({sum(c['ga'] != c['ma'] for c in pick)} with different actions)")

json.dump(summary, open(f"{tdir}/summary.json", "w"), indent=1, ensure_ascii=False)
json.dump(key, open(key_out, "w"), indent=1, ensure_ascii=False)
os.makedirs(os.path.dirname(os.path.abspath(a.items_out)), exist_ok=True)
json.dump(items, open(a.items_out, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(f"{len(items)} items -> {a.items_out}; key -> {key_out}; tables -> {tdir}")
