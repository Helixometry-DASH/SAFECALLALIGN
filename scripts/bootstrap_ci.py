# -*- coding: utf-8 -*-
"""95% bootstrap confidence intervals for the eight paper metrics (Appendix B, Protocol).

Resamples CALL PAIRS with replacement (a scam call and its benign twin share an opening,
so they are drawn together), rescoring with metrics_etpa.score each time. Several
languages given together -> each language is resampled on its own and the interval is
for the macro average over languages (the zero-shot table's 5-language column).

    python scripts/bootstrap_ci.py --label ZS_Kimi --langs en,ko,zh,hi,hi-en --split test \
        --preds 'runs/zs/Kimi-A-7B/{L}_test*.jsonl' --out results/ci/zs_Kimi.json
"""
import argparse, collections, glob, importlib.util, json, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location("metrics_etpa", os.path.join(HERE, "metrics_etpa.py"))
m = importlib.util.module_from_spec(sp)
sp.loader.exec_module(m)
KEYS = ["B_F1", "A_F1", "A_F1_repeats_free", "BCFAR", "TIR", "FCMR", "PHIR", "NID", "PIR"]


def load(release, L, split, pat):
    calls = [json.loads(l) for l in open(os.path.join(release, L, split, "annotations", "calls.jsonl"),
                                          encoding="utf-8") if l.strip()]
    preds = {}
    files = sorted(glob.glob(pat.replace("{L}", L)))
    if not files:
        raise SystemExit(f"no preds for {L}: {pat}")
    for f in files:
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                for d in r["decisions"]:
                    preds[(r["id"], d["turn"])] = d["action"]
    seen = {k[0] for k in preds}
    calls = [c for c in calls if c["id"] in seen]
    by = collections.defaultdict(list)
    for c in calls:
        by[c["pair_id"]].append(c)
    return list(by.values()), preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--langs", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--preds", required=True, help="glob with {L} for the language")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = {L: load(a.release, L, a.split, a.preds) for L in a.langs.split(",")}

    def macro(sample):
        rs = [m.score([c for p in sample[L] for c in p], data[L][1]) for L in data]
        return {k: sum(r[k] for r in rs) / len(rs) for k in KEYS}

    point = macro({L: data[L][0] for L in data})
    rng = random.Random(a.seed)
    boots = collections.defaultdict(list)
    for _ in range(a.n):
        s = {L: [rng.choice(data[L][0]) for _ in data[L][0]] for L in data}
        for k, v in macro(s).items():
            boots[k].append(v)
    out = {"label": a.label, "langs": a.langs, "split": a.split, "n_boot": a.n,
           "pairs": {L: len(data[L][0]) for L in data}, "metrics": {}}
    for k in KEYS:
        b = sorted(boots[k])
        lo, hi = b[int(0.025 * a.n)], b[int(0.975 * a.n) - 1]
        out["metrics"][k] = {"point": round(point[k], 4), "lo": round(lo, 4), "hi": round(hi, 4)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(a.label, " ".join(f"{k}={v['point']:.3f}[{v['lo']:.3f},{v['hi']:.3f}]"
                            for k, v in out["metrics"].items()), flush=True)


if __name__ == "__main__":
    main()
