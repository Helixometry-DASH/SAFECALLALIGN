# -*- coding: utf-8 -*-
"""Score the native-speaker preference review against the hidden key.

Input: a directory of reviewer documents exported from the review page's `reviews`
collection (one JSON per reviewer: {"answers": {item_id: {"pick": "A"|"B"|"equal"|"both_wrong",
"unsure": bool, "note": str}}}), plus results/pref_quality/human_review_key.json.

Reports per language: human agreement with the annotated chosen response (over decisive
picks and over all picks), the share of "both wrong" / "equal", agreement by decision
point, and Cohen's kappa between every pair of reviewers on items both answered.

    python scripts/score_pref_review.py --reviews <dir>/reviews
-> results/pref_quality/human_review.json
"""
import argparse, collections, glob, itertools, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def kappa(a, b):
    labs = sorted(set(a) | set(b)); n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labs)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", required=True)
    a = ap.parse_args()
    key = json.load(open(os.path.join(ROOT, "results/pref_quality/human_review_key.json")))
    revs = {os.path.basename(f)[:-5]: json.load(open(f)).get("answers", {})
            for f in sorted(glob.glob(os.path.join(a.reviews, "*.json")))}
    norm = lambda iid, p: ("chosen" if p == key[iid]["chosen"] else "rejected") if p in ("A", "B") else p
    stats = collections.defaultdict(collections.Counter)
    for r, ans in revs.items():
        for iid, x in ans.items():
            if iid not in key or not x.get("pick"):
                continue
            v = norm(iid, x["pick"]); L = iid[:2]
            for k in (L, f"{L}:{key[iid]['decision']}"):
                stats[k][v] += 1
                stats[k]["unsure"] += bool(x.get("unsure"))
    rep = {}
    for k, c in sorted(stats.items()):
        n = c["chosen"] + c["rejected"] + c["equal"] + c["both_wrong"]
        dec = c["chosen"] + c["rejected"]
        rep[k] = {"answers": n, "agree_of_decisive_%": round(100 * c["chosen"] / dec, 1) if dec else None,
                  "agree_of_all_%": round(100 * c["chosen"] / n, 1) if n else None,
                  "both_wrong_%": round(100 * c["both_wrong"] / n, 1) if n else None,
                  "equal_%": round(100 * c["equal"] / n, 1) if n else None, "unsure": c["unsure"]}
    kap = {}
    for r1, r2 in itertools.combinations(revs, 2):
        common = sorted(set(revs[r1]) & set(revs[r2]))
        common = [i for i in common if revs[r1][i].get("pick") and revs[r2][i].get("pick") and i in key]
        if len(common) >= 10:
            kap[f"{r1}|{r2}"] = {"n": len(common), "kappa": kappa([norm(i, revs[r1][i]["pick"]) for i in common],
                                                                  [norm(i, revs[r2][i]["pick"]) for i in common])}
    out = {"reviewers": len(revs), "summary": rep, "inter_reviewer_kappa": kap}
    json.dump(out, open(os.path.join(ROOT, "results/pref_quality/human_review.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
