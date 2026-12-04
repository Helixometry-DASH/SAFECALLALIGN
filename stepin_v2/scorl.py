# -*- coding: utf-8 -*-
"""Single-stop early-detection baseline: SCoRL (An et al., NAACL 2025, arXiv 2503.06627),
re-implemented on the SAME frozen English prefix features as STEP-IN (runs/stepin_v2/feat),
so only the decision policy differs.

Paper -> here
  * action per turn: continue / alert; the FIRST alert ends the episode (single stop).
  * detection head: MLP [d, 768, 2] on the frozen turn representation (paper: RoBERTa + MLP).
  * turn label y_t = 1 at turns whose gold action is not NONE (paper: grooming/approach turns);
    every benign turn is 0.
  * SFT: per-turn cross-entropy on y_t; Adam, batch 32, lr 5e-5, 10 epochs.
  * RL: REINFORCE (no baseline, no KL), return = terminal reward, Adam lr 2e-4, batch 32
    episodes, 50 epochs, actions sampled. Speed-control reward (Eq. 7):
        alert at risky turn  +speed | alert at non-risky turn  -speed
        no alert, benign     +1     | no alert, fraud          -1
    speed(l) = 1 - penalty(l), penalty(l) = -1 + 2/(1+exp(-p(l-1))), l = 1-based alert turn.
    p per call so that penalty = 0.5 at l*: paper uses "20 risky utterances accumulated" (fraud)
    and the median negative-chat length (benign). Our calls have ~17 turns, so for fraud l* =
    the turn the first protective window closes (first harm), for benign the median benign length.
  * inference: argmax (own decision) and, as for every trained system in the paper, a
    conformal threshold on the 100 English benign calibration calls (eps = 5%).
  * epoch: best Dev-select mean reward (greedy); the paper does not say how it selects.
The alert is single and binary; the tier it is scored with is the ETPA (Stage-1) head's best
warning action at that turn. Data: the ORIGINAL release split (backup), same calls as STEP-IN.

    python stepin_v2/scorl.py --seed 0 --out runs/stepin_v2/scorl_s0
"""
import argparse, json, math, os, random, statistics, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np, torch, torch.nn as nn
from metrics_v2 import events_v2, score_v2

ap = argparse.ArgumentParser()
ap.add_argument("--feat", default="runs/stepin_v2/feat")
ap.add_argument("--rel", default="release_backup/release_split_v1_20261204/en")
ap.add_argument("--calib", default="results/splits/calibration_benign_500.json")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--sft-epochs", type=int, default=10)
ap.add_argument("--sft-lr", type=float, default=5e-5)
ap.add_argument("--rl-epochs", type=int, default=50)
ap.add_argument("--rl-lr", type=float, default=2e-4)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--eps", type=float, default=0.05)
ap.add_argument("--boot", type=int, default=1000)
a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)
LOG = open(os.path.join(a.out, "log.jsonl"), "w")
def log(r):
    LOG.write(json.dumps(r) + "\n"); LOG.flush(); print(json.dumps(r), flush=True)

A = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
CAL = set(json.load(open(os.path.join(ROOT, a.calib))))


def load(split):
    src = {"train": "train", "devsel": "val", "calib": "val", "test": "test", "test_unseen": "test_unseen"}[split]
    D = []
    for l in open(os.path.join(ROOT, a.rel, src, "annotations", "calls.jsonl"), encoding="utf-8"):
        c = json.loads(l)
        if split == "devsel" and c["id"] in CAL or split == "calib" and c["id"] not in CAL:
            continue
        f = os.path.join(ROOT, a.feat, split, c["id"] + ".pt")
        if not os.path.exists(f):
            continue
        x = torch.load(f)
        T = len(c["turns"])
        fraud = c["variant"] == "fraud"
        y = torch.tensor([1 if fraud and (t.get("action") or "NONE") != "NONE" else 0 for t in c["turns"]])
        evs = events_v2(c)
        D.append({"c": c, "h": x["h"].float(), "ref": x["logits"].float(), "y": y, "fraud": fraud,
                  "T": T, "l_star": (min(e["v"] for e in evs) + 2) if evs else T})   # 1-based turn after window 1
    return D


TR, DV, CA, TE, TU = (load(s) for s in ("train", "devsel", "calib", "test", "test_unseen"))
assert len(CA) == 100, len(CA)
med_benign = statistics.median(d["T"] for d in TR if not d["fraud"])
for d in TR + DV + CA + TE + TU:
    lstar = d["l_star"] if d["fraud"] else med_benign
    d["p"] = math.log(3) / max(1.0, lstar - 1)                      # penalty(l*) = 0.5
log({"loaded": {k: len(v) for k, v in zip(("train", "devsel", "calib", "test", "test_unseen"), (TR, DV, CA, TE, TU))},
     "median_benign_turns": med_benign})

head = nn.Sequential(nn.Linear(TR[0]["h"].shape[1], 768), nn.ReLU(), nn.Linear(768, 2))


def speed(d, l):
    return 2.0 / (1.0 + math.exp(d["p"] * (l - 1)))                 # = 1 - penalty(l)


def reward(d, stop):                                                # stop: 0-based turn or None
    if stop is None:
        return 1.0 if not d["fraud"] else -1.0
    s = speed(d, stop + 1)
    return s if int(d["y"][stop]) == 1 else -s


@torch.no_grad()
def logodds(d):
    lp = torch.log_softmax(head(d["h"]), -1)
    return (lp[:, 1] - lp[:, 0])


def first_stop(lo, tau):
    idx = (lo > tau).nonzero()
    return int(idx[0]) if len(idx) else None


def dev_reward(D, tau=0.0):
    return sum(reward(d, first_stop(logodds(d), tau)) for d in D) / len(D)


def preds(D, tau):
    P = {}
    for d in D:
        st = first_stop(logodds(d), tau)
        for t in range(d["T"]):
            P[(d["c"]["id"], t)] = "NONE"
        if st is not None:                                          # tier from the Stage-1 head
            P[(d["c"]["id"], st)] = A[1 + int(torch.argmax(d["ref"][st, 1:]))]
    return P


def conformal():
    S = sorted(float(logodds(d).max()) for d in CA)
    return S[math.ceil((len(S) + 1) * (1 - a.eps)) - 1]


t0 = time.time()
# ---------------------------------------------------------------- SFT
opt = torch.optim.Adam(head.parameters(), lr=a.sft_lr)
for ep in range(a.sft_epochs):
    random.shuffle(TR); tot = 0.0
    for i in range(0, len(TR), a.batch):
        B = TR[i:i + a.batch]
        loss = sum(nn.functional.cross_entropy(head(d["h"]), d["y"]) for d in B) / len(B)
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(B)
    log({"sft_epoch": ep + 1, "loss": round(tot / len(TR), 4), "dev_reward": round(dev_reward(DV), 4)})

# ---------------------------------------------------------------- RL (REINFORCE, speed-control reward)
opt = torch.optim.Adam(head.parameters(), lr=a.rl_lr)
best = (dev_reward(DV), 0, {k: v.clone() for k, v in head.state_dict().items()})
log({"rl_epoch": 0, "dev_reward": round(best[0], 4)})
for ep in range(1, a.rl_epochs + 1):
    random.shuffle(TR); tot = 0.0
    for i in range(0, len(TR), a.batch):
        B = TR[i:i + a.batch]; loss = 0.0
        for d in B:
            lp = torch.log_softmax(head(d["h"]), -1)                # (T, 2)
            act = torch.multinomial(lp.exp(), 1).squeeze(1)         # sample every turn; episode = up to first alert
            nz = (act == 1).nonzero()
            stop = int(nz[0]) if len(nz) else None
            n = (stop + 1) if stop is not None else d["T"]
            R = reward(d, stop); tot += R
            loss = loss - R * lp[torch.arange(n), act[:n]].sum()
        opt.zero_grad(); (loss / len(B)).backward(); opt.step()
    dr = dev_reward(DV)
    log({"rl_epoch": ep, "train_reward": round(tot / len(TR), 4), "dev_reward": round(dr, 4)})
    if dr > best[0] + 1e-9:
        best = (dr, ep, {k: v.clone() for k, v in head.state_dict().items()})
head.load_state_dict(best[2]); torch.save(best[2], os.path.join(a.out, "head.pt"))

# ---------------------------------------------------------------- evaluation
tau0 = conformal()          # as STEP-IN --tune-s0: may be raised on Dev-select, never below the bound
grid = [tau0] + [math.log(p / (1 - p)) for p in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)]
tau = max((x for x in grid if x >= tau0), key=lambda x: (dev_reward(DV, x), -x))
K =("B_F1", "A_F1", "BCFAR", "TIR", "PHIR", "NID", "PIR", "redundancy_rate", "warnings_per_fraud_call")
res = {"best_rl_epoch": best[1], "dev_reward": best[0], "tau_conformal": tau0, "tau": tau, "train_sec": round(time.time() - t0),
       "args": vars(a)}
for name, D in (("test", TE), ("test_unseen", TU)):
    calls = [d["c"] for d in D]
    res[name] = {"calibrated": score_v2(calls, preds(D, tau), boot=a.boot),
                 "uncalibrated": score_v2(calls, preds(D, 0.0), boot=a.boot)}
    log({name: {m: {k: round(100 * res[name][m][k], 1) for k in K} for m in ("calibrated", "uncalibrated")}})
json.dump(res, open(os.path.join(a.out, "eval.json"), "w"), indent=1)
