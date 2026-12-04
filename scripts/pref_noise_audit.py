# -*- coding: utf-8 -*-
"""Model-based noise audit of the preference data (cf. HH-RLHF cleaning with a reward-model
committee, self-curation of inverted pairs, wDPO's margin-based noise detection).

The DPO reference cache holds, for every comparison unit, the stage-1 policy's log-prob of
the chosen and of the rejected response (`ref_chosen`, `ref_rejected`). A unit whose
reference margin is strongly NEGATIVE - the model trained on the turn labels clearly prefers
the rejected answer - is a candidate label error (or a genuinely hard case). We report the
share of inverted and strongly inverted units per objective and per reject family, and dump
the worst ones for human review.

    python scripts/pref_noise_audit.py --lang en --cache "runs/etpa_dpo/ref_train.jsonl*"
-> results/pref_quality/noise_audit_<lang>.json, ..._worst.jsonl
"""
import argparse, collections, glob, json, os, statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--cache", required=True, help="glob of reference-cache JSONL files")
    ap.add_argument("--strong", type=float, default=5.0, help="nats; |margin| beyond this is 'strong'")
    ap.add_argument("--worst", type=int, default=50)
    a = ap.parse_args()
    seen, rows = set(), []
    for f in sorted(glob.glob(os.path.join(ROOT, a.cache))):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r["uid"] in seen:
                continue
            seen.add(r["uid"])
            r["margin"] = r["ref_chosen"] - r["ref_rejected"]
            rows.append(r)
    if not rows:
        raise SystemExit("no cache rows found")
    def summ(rs):
        n = len(rs)
        return {"units": n,
                "inverted_%": round(100 * sum(r["margin"] < 0 for r in rs) / n, 2),
                "strongly_inverted_%": round(100 * sum(r["margin"] < -a.strong for r in rs) / n, 2),
                "agrees_strongly_%": round(100 * sum(r["margin"] > a.strong for r in rs) / n, 2),
                "median_margin": round(statistics.median(r["margin"] for r in rs), 2)}
    by_tag = collections.defaultdict(list)
    by_def = collections.defaultdict(list)
    for r in rows:
        by_tag[r.get("tag")].append(r)
        by_def[r.get("defect")].append(r)
    rep = {"lang": a.lang, "reference": "stage-1 policy (trained on turn labels, never on preferences)",
           "all": summ(rows), "by_objective": {k: summ(v) for k, v in sorted(by_tag.items())},
           "by_reject_family_or_defect": {str(k): summ(v) for k, v in sorted(by_def.items(), key=lambda kv: -len(kv[1])) if len(v) >= 20}}
    out = os.path.join(ROOT, "results/pref_quality")
    os.makedirs(out, exist_ok=True)
    json.dump(rep, open(os.path.join(out, f"noise_audit_{a.lang}.json"), "w"), indent=1)
    worst = sorted(rows, key=lambda r: r["margin"])[:a.worst]
    with open(os.path.join(out, f"noise_audit_{a.lang}_worst.jsonl"), "w", encoding="utf-8") as fh:
        for r in worst:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({k: rep[k] for k in ("lang", "all", "by_objective")}, indent=1))


if __name__ == "__main__":
    main()
