# -*- coding: utf-8 -*-
"""Objective-only cost: TIPO (exact lattice) vs sampled GRPO-family objectives at G = 4, 8, 16, 32.

Times ONLY the step from the policy's log-probs lp (T, 4, TB, 4) to the gradient on lp
(loss + backward), per call, on the same real English train calls (v2 events, streaming
features). The encoder and head cost are identical across methods and excluded.

  tipo        lattice: J (fraud) or P_alarm (benign) + exact KL_traj         (as train_head.py)
  cgrpo       G sampled trajectories, mean-centred advantages + exact KL_traj via the lattice
              (as train_head.py: the KL term is computed with the lattice)
  cgrpo_noKL  the sampled part of cgrpo only (lower bound of any sampled method)
  grpo        G samples, std-normalised advantages, k3 KL on the samples (no lattice)
Also reports the zero-advantage share (all G returns equal: the update carries no signal).

    python stepin_v2/bench_objective.py --n 200 --threads 4
"""
import argparse, json, os, random, sys, time, statistics
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "stepin")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import torch
from common import load_split
from metrics_v2 import events_v2
from lattice2 import build, lattice, simulate, sample, TB, NONE

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200, help="train calls (fraud/benign pairs kept together)")
ap.add_argument("--feat", default="runs/stepin_v2/feat_stream")
ap.add_argument("--bundle", default="checkpoints/etpa_final_v1")
ap.add_argument("--Gs", default="4,8,16,32")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--out", default="results/stepin_v2/objective_cost.json")
a = ap.parse_args()
torch.set_num_threads(a.threads); torch.manual_seed(0); random.seed(0)
os.chdir(ROOT)

sd = torch.load(os.path.join(a.bundle, "action", "heads.pt"), map_location="cpu")
W, b = sd["action.weight"].float(), sd["action.bias"].float()
calls = load_split("train")
by = {}
for c in calls:
    by.setdefault(c["pair_id"], {})[c["variant"]] = c
pids = sorted(p for p, v in by.items() if len(v) == 2)
random.Random(0).shuffle(pids)
D = []
for p in pids:
    for v in ("fraud", "benign"):
        c = by[p][v]; f = os.path.join(a.feat, "train", c["id"] + ".pt")
        if not os.path.exists(f):
            break
        h = torch.load(f)["h"].float()
        evs = events_v2(c)
        base = h @ W.T + b
        D.append({"base": base, "ref": torch.log_softmax(base, -1), "tab": build(c, evs, len(c["turns"])),
                  "fraud": v == "fraud", "T": len(c["turns"]), "n_ev": len(evs)})
    if len(D) >= a.n:
        break
print(json.dumps({"calls": len(D), "fraud": sum(d["fraud"] for d in D),
                  "mean_T": round(sum(d["T"] for d in D) / len(D), 1)}), flush=True)


def policy(d):
    U = torch.zeros(4, TB, 4, requires_grad=True)       # state-dependent part, as the head's U term
    return U, torch.log_softmax(d["base"][:, None, None, :] + U, -1)


def step(d, method, G, gen, zero):
    U, lp = policy(d)
    t0 = time.perf_counter()
    if method == "tipo":
        o = lattice(lp, d["tab"], logp_ref=d["ref"])
        loss = (-o["J"] if d["fraud"] else o["P_alarm"]) + 0.1 * o["KL"]
    else:
        acts, sts = sample(lp.detach(), G, gen=gen)
        T = lp.shape[0]
        ti = torch.arange(T)[None].expand(G, T)
        lps = lp[ti, sts[..., 0], sts[..., 1], acts]
        if d["fraud"]:
            R = torch.tensor([simulate(x, d["tab"]) for x in acts.tolist()])
        else:
            R = (acts != NONE).any(1).float()
        zero.append(float(R.max() == R.min()))
        if method == "grpo":
            adv = (R - R.mean()) / (R.std(unbiased=False) + 1e-4)
            lr = d["ref"][ti, acts] - lps
            loss = -(adv * lps.sum(1) / T).mean() + 0.1 * (lr.exp() - lr - 1).mean()
        else:
            loss = -((R - R.mean()) * lps.sum(1)).sum() / (G - 1)
            if method == "cgrpo":
                loss = loss + 0.1 * lattice(lp, d["tab"], logp_ref=d["ref"])["KL"]
    loss.backward()
    return time.perf_counter() - t0


res = {"calls": len(D), "threads": a.threads, "reps": a.reps, "per_call_ms": {}, "zero_adv": {}}
runs = [("tipo", 0)] + [(m, G) for G in map(int, a.Gs.split(",")) for m in ("cgrpo", "cgrpo_noKL", "grpo")]
for d in D[:4]:                                            # warm-up
    step(d, "tipo", 0, None, []); step(d, "grpo", 4, torch.Generator().manual_seed(0), [])
for m, G in runs:
    key = m if m == "tipo" else f"{m}_G{G}"
    reps, zero = [], []
    for r in range(a.reps):
        gen = torch.Generator().manual_seed(r)
        tot = sum(step(d, m, G, gen, zero) for d in D)
        reps.append(tot / len(D) * 1000)
    res["per_call_ms"][key] = {"median": round(statistics.median(reps), 3), "reps": [round(x, 3) for x in reps]}
    if zero:
        res["zero_adv"][key] = round(sum(zero) / len(zero), 4)
    print(json.dumps({key: res["per_call_ms"][key], "zero_adv": res["zero_adv"].get(key)}), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
print("wrote", a.out)
