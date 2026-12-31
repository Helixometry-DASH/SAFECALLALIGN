# Perception analysis: weighted F1 for scenario (S), fraud (F) and fraud type (K) on every turn after the
# shared prefix (t >= 4); S and K on fraud calls only. Sources:
#   --feat DIR [--feat DIR2 ...]   predictions saved by extract4.py (multi-task, or one single-task run per task)
#   --probe DIR                    linear probes (softmax regression, PyTorch) fitted on train z of DIR
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common4 import load_split, fraud_types, REL, MASK_PREFIX
import torch
ap = argparse.ArgumentParser()
ap.add_argument("--feat", action="append", default=[]); ap.add_argument("--probe", default="")
ap.add_argument("--splits", default="test,test_unseen"); ap.add_argument("--out", required=True)
a = ap.parse_args()
FT = fraud_types()
PAIRS = {json.loads(l)["pair_id"]: json.loads(l) for l in open(os.path.join(REL, "meta", "pairs.jsonl"))}
SC = sorted({p["super_category"] for p in PAIRS.values() if p["split"] == "train"})


def turns(split):
    """(call, t, {task: label}) for supervised turns."""
    for c in load_split(split):
        fr = c["variant"] == "fraud"; p = PAIRS[c["pair_id"]]
        for t in range(MASK_PREFIX, len(c["turns"])):
            y = {"F": int(fr)}
            if fr:
                y["S"] = SC.index(p["super_category"]) if p["super_category"] in SC else -1
                y["K"] = FT.index(c["fraud_type"]) if c["fraud_type"] in FT else -1
            yield c, t, y


def wf1(y, p):
    lab = sorted(set(y)); n = len(y); tot = 0.0
    for k in lab:
        tp = sum(1 for a_, b_ in zip(y, p) if a_ == k and b_ == k); fp = sum(1 for a_, b_ in zip(y, p) if a_ != k and b_ == k)
        fn = sum(1 for a_, b_ in zip(y, p) if a_ == k and b_ != k)
        f = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        tot += f * sum(1 for a_ in y if a_ == k) / n
    return round(100 * tot, 2)


def from_feats(dirs, split):
    Y, P = collections.defaultdict(list), collections.defaultdict(list)
    cache = {}
    for c, t, y in turns(split):
        for k, v in y.items():
            if v < 0:
                continue                              # unseen fraud type: no class exists
            for d in dirs:
                key = (d, c["id"])
                if key not in cache:
                    cache.clear(); cache[key] = torch.load(os.path.join(d, split, c["id"] + ".pt"))["p"]
                if k in cache[key]:
                    Y[k].append(v); P[k].append(int(cache[key][k][t].argmax())); break
    return {k: wf1(Y[k], P[k]) for k in Y}, {k: len(Y[k]) for k in Y}


def probes(d):
    def data(split):
        X, Y = [], collections.defaultdict(list); idx = collections.defaultdict(list); i = 0
        last = None
        for c, t, y in turns(split):
            if last != c["id"]:
                z = torch.load(os.path.join(d, split, c["id"] + ".pt"))["z"].float(); last = c["id"]
            X.append(z[t])
            for k, v in y.items():
                if v >= 0:
                    Y[k].append(v); idx[k].append(i)
            i += 1
        return torch.stack(X), Y, idx
    Xtr, Ytr, Itr = data("train")
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5
    W = {}
    for k, n in (("F", 2), ("S", len(SC)), ("K", len(FT))):
        x = (Xtr[Itr[k]] - mu) / sd; y = torch.tensor(Ytr[k])
        lin = torch.nn.Linear(x.shape[1], n); opt = torch.optim.LBFGS(lin.parameters(), max_iter=300, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); l = torch.nn.functional.cross_entropy(lin(x), y) + 1e-3 * lin.weight.pow(2).sum(); l.backward(); return l
        opt.step(closure); W[k] = lin
    res = {}
    for split in a.splits.split(","):
        X, Y, I = data(split); res[split] = {}
        for k in W:
            with torch.no_grad():
                p = W[k]((X[I[k]] - mu) / sd).argmax(-1).tolist()
            res[split][k] = wf1(Y[k], p)
    return res


out = {}
if a.probe:
    out["probe"] = probes(a.probe)
if a.feat:
    out["feats"] = {s: from_feats(a.feat, s) for s in a.splits.split(",")}
json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out))
