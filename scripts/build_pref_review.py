# -*- coding: utf-8 -*-
"""Build the native-speaker preference review page (human agreement check).

Samples N preference records per language (stratified by decision point), shows the
annotated CHOSEN and one REJECTED response as "Response A / B" in a fixed random order, and
writes the page with the items embedded. Which side is the annotated chosen one is NOT in
the page: it goes to results/pref_quality/human_review_key.json, used later to score the
reviewers' answers (agreement with the annotation, Cohen's kappa between reviewers).

    python scripts/build_pref_review.py --n 100
-> webapp/pref_review.html, results/pref_quality/human_review_key.json
"""
import argparse, collections, json, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = {"en": "out/v2_full", "ko": "out/v2_ko", "zh": "out/v2_zh"}


def show(c):
    act = c.get("action") or "NONE"
    if act == "NONE" or not (c.get("response") or "").strip():
        return {"action": "NONE", "text": ""}
    return {"action": act, "text": c["response"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    rng = random.Random(2026)
    items, key = [], {}
    for L, d in SRC.items():
        P = [json.loads(l) for l in open(os.path.join(ROOT, d, "preferences.jsonl"), encoding="utf-8")]
        by = collections.defaultdict(list)
        for p in P:
            if p.get("chosen") and p.get("rejected") and p.get("prefix"):
                by[(p.get("decision_points") or ["?"])[0]].append(p)
        for k in by:
            rng.shuffle(by[k])
        pick = []
        while len(pick) < a.n and any(by.values()):
            for k in sorted(by):
                if by[k] and len(pick) < a.n:
                    pick.append(by[k].pop())
        rng.shuffle(pick)
        for i, p in enumerate(pick):
            rej = rng.choice(p["rejected"])
            chosen_first = rng.random() < 0.5
            A, B = (show(p["chosen"]), show(rej)) if chosen_first else (show(rej), show(p["chosen"]))
            iid = f"{L}{i + 1:03d}"
            items.append({"id": iid, "lang": L, "n": i + 1,
                          "turns": [["c" if t["speaker"] == "caller" else "r", t["text"]] for t in p["prefix"]],
                          "A": A, "B": B})
            key[iid] = {"chosen": "A" if chosen_first else "B", "pair_id": p["pair_id"],
                        "turn": p.get("turn"), "decision": (p.get("decision_points") or ["?"])[0],
                        "reject_family": rej.get("reject_family")}
    os.makedirs(os.path.join(ROOT, "results/pref_quality"), exist_ok=True)
    json.dump(key, open(os.path.join(ROOT, "results/pref_quality/human_review_key.json"), "w"), indent=1)
    tpl = open(os.path.join(ROOT, "webapp/pref_review.template.html"), encoding="utf-8").read()
    html = tpl.replace("/*__ITEMS__*/[]", json.dumps(items, ensure_ascii=False, separators=(",", ":")))
    open(os.path.join(ROOT, "webapp/pref_review.html"), "w", encoding="utf-8").write(html)
    print(f"{len(items)} items ({collections.Counter(i['lang'] for i in items)}), "
          f"{len(html) / 1e6:.2f} MB page; key -> results/pref_quality/human_review_key.json")


if __name__ == "__main__":
    main()
