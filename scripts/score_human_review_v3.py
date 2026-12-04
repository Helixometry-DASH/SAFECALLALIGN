# -*- coding: utf-8 -*-
"""Score the v3 human review (reference vs the 5-language model's own answer).

Input: the 'answers_v3' tab of the review Google Sheet, exported as CSV (File > Download >
CSV), with columns time, reviewer, display_name, lang, item, pick, unsure, note, details.
Each item is first averaged over its reviewers, then items are averaged (per language and
overall), so every item counts once however many people judged it.

Reports the AI annotation's action accuracy (step 1) and (Table 6, human rows): Safe. Act. Grnd. Risk Clar. (1-5) for the model and the
reference, Cov. (%, model vs reference key points), Err. (% of items with at least one
critical error), Len. (words; characters for Chinese), action correctness of the model
(% correct / right-to-warn-wrong-strength / wrong), and agreement between reviewers.

    python scripts/score_human_review_v3.py answers_v3.csv --items webapp/review_static/items.json
"""
import argparse, collections, csv, itertools, json, statistics as st, sys

ap = argparse.ArgumentParser()
ap.add_argument("answers"); ap.add_argument("--items", default="webapp/review_static/items.json")
ap.add_argument("--out", default="results/human_review_v3.json")
a = ap.parse_args()
ITEMS = {x["id"]: x for x in json.load(open(a.items, encoding="utf-8"))}
RUB = ("safe", "act", "grnd", "risk", "clar")

rows = {}
for r in csv.DictReader(open(a.answers, encoding="utf-8-sig")):
    if r["item"] not in ITEMS:
        continue
    try:
        d = json.loads(r.get("details") or "{}")
    except ValueError:
        continue
    rows[(r["reviewer"].strip().lower(), r["item"])] = (r, d)       # last answer of a reviewer wins
by_item = collections.defaultdict(list)
for (rev, item), (r, d) in rows.items():
    by_item[item].append((rev, r, d))


def length(text, lang):
    return len(text.replace(" ", "")) if lang == "zh" else len(text.split())


def item_summary(item, ans):
    it = ITEMS[item]
    out = {"lang": it["lang"], "n": len(ans)}
    for who, key in (("model", "sModel"), ("ref", "sRef")):
        for k in RUB:
            v = [d[key][k] for _, _, d in ans if d.get(key, {}).get(k)]
            out[f"{who}_{k}"] = st.mean(v) if v else None
        errk = "errModel" if who == "model" else "errRef"
        ev = [1.0 if [e for e in d[errk] if e != "none"] else 0.0 for _, _, d in ans if d.get(errk)]
        out[f"{who}_err"] = st.mean(ev) if ev else None          # the annotation is not scored in v4
        out[f"{who}_len"] = length(it[who]["msg"], it["lang"])
    out["cov"] = st.mean([d["cov"] for _, _, d in ans if d.get("cov") is not None])
    for v in ("correct", "strength", "wrong"):
        out[f"act_{v}"] = st.mean([1.0 if r["pick"] == v else 0.0 for _, r, _ in ans])            # model action
        av = [1.0 if d.get("annPick") == v else 0.0 for _, _, d in ans if d.get("annPick")]
        out[f"ann_{v}"] = st.mean(av) if av else None                                             # AI annotation action (v3 only)
    out["same_action_as_annotation"] = it["model"]["action"] == it["ref"]["action"]
    return out


S = [item_summary(i, ans) for i, ans in by_item.items()]
KEYS = [f"{w}_{k}" for w in ("model", "ref") for k in RUB] + ["cov", "model_err", "ref_err", "model_len", "ref_len",
                                                             "act_correct", "act_strength", "act_wrong",
                                                             "ann_correct", "ann_strength", "ann_wrong"]


def agg(items):
    r = {"items": len(items), "judgements": sum(x["n"] for x in items)}
    for k in KEYS:
        v = [x[k] for x in items if x[k] is not None]
        r[k] = round(st.mean(v), 3) if v else None
    return r


res = {"overall": agg(S), "per_language": {L: agg([x for x in S if x["lang"] == L]) for L in sorted({x["lang"] for x in S})}}

# agreement between reviewers on items judged by 2+ people
pairs_v, pairs_s = [], []
for item, ans in by_item.items():
    for (_, r1, d1), (_, r2, d2) in itertools.combinations(ans, 2):
        pairs_v.append(r1["pick"] == r2["pick"])
        for k in RUB:
            if d1.get("sModel", {}).get(k) and d2.get("sModel", {}).get(k):
                pairs_s.append(abs(d1["sModel"][k] - d2["sModel"][k]))
res["agreement"] = {"pairs": len(pairs_v),
                    "action_verdict_same": round(st.mean(pairs_v), 3) if pairs_v else None,
                    "rubric_mean_abs_diff": round(st.mean(pairs_s), 3) if pairs_s else None}
json.dump(res, open(a.out, "w"), indent=1)
o = res["overall"]
print(json.dumps(res["agreement"]))
print("            Safe  Act  Grnd  Risk  Clar  Cov%  Err%  Len")
for who in ("model", "ref"):
    if o[f"{who}_safe"] is None and who == "ref":
        print(f"{'ref':10s} (reference only - not scored)", f"len {o['ref_len']:.1f}"); continue
    print(f"{who:10s}", " ".join(f"{o[f'{who}_{k}']:.2f}" if o[f'{who}_{k}'] is not None else "  -- " for k in RUB),
          f"{o['cov']:.1f}" if who == "model" and o["cov"] is not None else "  -- ",
          f"{100 * o[f'{who}_err']:.1f}", f"{o[f'{who}_len']:.1f}")
if o["ann_correct"] is not None:
  print(f"AI annotation action: correct {100 * o['ann_correct']:.1f}%  wrong strength {100 * o['ann_strength']:.1f}%  wrong {100 * o['ann_wrong']:.1f}%")
print(f"model action:         correct {100 * o['act_correct']:.1f}%  wrong strength {100 * o['act_strength']:.1f}%  wrong {100 * o['act_wrong']:.1f}%")
print("->", a.out)
