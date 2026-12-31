# -*- coding: utf-8 -*-
"""SCoRL single-stop early-detection baseline (An et al., NAACL 2025, arXiv 2503.06627), ported from stepin_v2/scorl.py
to the v5 setting (user request 12-29): 5 languages, family-holdout split (common4.load_split), the FINAL model's frozen
features (e2e5/train/ep1/feat: z_t), so only the decision policy differs from STEP-IN.

Paper -> here (unchanged from the v2 port, checked against the paper's description):
  * per turn: continue / alert; the FIRST alert ends the episode (single stop).
  * detection head: MLP [d, 768, 2] on the frozen turn representation (paper: RoBERTa + MLP).
  * turn label y_t = 1 at fraud turns whose annotated action is not NONE; all benign turns 0.
  * SFT: per-turn cross-entropy; Adam, batch 32, lr 5e-5, 10 epochs.
  * RL: REINFORCE (no baseline, no KL), terminal reward, Adam lr 2e-4, batch 32, 50 epochs, sampled actions.
    Speed-control reward (Eq. 7): alert at a risky turn +speed | at a non-risky turn -speed |
    no alert: benign +1, fraud -1;  speed(l) = 1 - penalty(l), penalty(l) = -1 + 2/(1+exp(-p(l-1))), l = 1-based turn,
    p per call so that penalty = 0.5 at l*: fraud l* = turn after the first protective window closes, benign l* = median
    benign length (the paper's "20 utterances" scaled to our call length).
  * epoch selection: best Dev-select mean reward (greedy).
  * the alert is single and binary; its tier is the final model's perception A head's best warning action at that turn.
Deployed like every system: tau per language = split-conformal on that language's 100 benign calibration calls at eps
in {1%, 2%, 5%}, plus uncalibrated (tau = 0, i.e. P(alert) > 1/2). Scored with metrics_v2.call_detail + metrics_tip.agg.
    python stepin_v5/scorl5.py --out runs/stepin_v5_all5/baselines/scorl_s0
"""
import argparse, json, math, os, random, statistics, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "stepin_v3")]
import numpy as np, torch, torch.nn as nn
from common4 import load_split, ACTIONS, lang_of, LANGS
from metrics_v2 import events_v2, call_detail
from metrics_tip import agg

ap = argparse.ArgumentParser()
ap.add_argument("--feat", default="runs/stepin_v5_all5/e2e5/train/ep1/feat")
ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--sft-epochs", type=int, default=10); ap.add_argument("--sft-lr", type=float, default=5e-5)
ap.add_argument("--rl-epochs", type=int, default=50); ap.add_argument("--rl-lr", type=float, default=2e-4)
ap.add_argument("--batch", type=int, default=32)
a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(2)
os.makedirs(a.out, exist_ok=True); LOG = open(os.path.join(a.out, "log.jsonl"), "w")
def log(r):
    LOG.write(json.dumps(r) + "\n"); LOG.flush(); print(json.dumps(r), flush=True)


def load(split):
    D = []
    for c in load_split(split):
        x = torch.load(os.path.join(ROOT, a.feat, split, c["id"] + ".pt"))
        fraud = c["variant"] == "fraud"; evs = events_v2(c); T = len(c["turns"])
        y = torch.tensor([1 if fraud and (t.get("action") or "NONE") != "NONE" else 0 for t in c["turns"]])
        D.append({"c": c, "h": x["z"].float(), "A": x["p"]["A"].float(), "y": y, "fraud": fraud, "T": T, "evs": evs,
                  "L": lang_of(c), "l_star": (min(e["v"] for e in evs) + 2) if evs else T})
    return D


TR, DV, CA, TE, TU = (load(s) for s in ("train", "devsel", "calib", "test", "test_unseen"))
med_benign = statistics.median(d["T"] for d in TR if not d["fraud"])
for d in TR + DV + CA + TE + TU:
    d["p"] = math.log(3) / max(1.0, (d["l_star"] if d["fraud"] else med_benign) - 1)     # penalty(l*) = 0.5
log({"loaded": {k: len(v) for k, v in zip(("train", "devsel", "calib", "test", "test_unseen"), (TR, DV, CA, TE, TU))},
     "median_benign_turns": med_benign, "pos_turn_rate": round(float(torch.cat([d["y"] for d in TR]).float().mean()), 4)})
head = nn.Sequential(nn.Linear(TR[0]["h"].shape[1], 768), nn.ReLU(), nn.Linear(768, 2))
# --- checks of the reward against Eq. 7 (speed in (0, 1], 1 at turn 1, 0.5 at l*)
_d = {"p": math.log(3) / 9.0}
speed = lambda d, l: 2.0 / (1.0 + math.exp(d["p"] * (l - 1)))
assert abs(speed(_d, 1) - 1.0) < 1e-9 and abs(speed(_d, 10) - 0.5) < 1e-9 and 0 < speed(_d, 100) < 0.5


def reward(d, stop):                                        # stop: 0-based turn or None
    if stop is None:
        return 1.0 if not d["fraud"] else -1.0
    s = speed(d, stop + 1)
    return s if int(d["y"][stop]) == 1 else -s


@torch.no_grad()
def logodds(d):
    lp = torch.log_softmax(head(d["h"]), -1); return lp[:, 1] - lp[:, 0]


def first_stop(lo, tau):
    idx = (lo > tau).nonzero(); return int(idx[0]) if len(idx) else None


def dev_reward(D, tau=0.0):
    return sum(reward(d, first_stop(logodds(d), tau)) for d in D) / len(D)


t0 = time.time()
opt = torch.optim.Adam(head.parameters(), lr=a.sft_lr)
for ep in range(a.sft_epochs):                              # SFT
    random.shuffle(TR); tot = 0.0
    for i in range(0, len(TR), a.batch):
        B = TR[i:i + a.batch]; loss = sum(nn.functional.cross_entropy(head(d["h"]), d["y"]) for d in B) / len(B)
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(B)
    log({"sft_epoch": ep + 1, "loss": round(tot / len(TR), 4), "dev_reward": round(dev_reward(DV), 4)})
opt = torch.optim.Adam(head.parameters(), lr=a.rl_lr)      # RL: REINFORCE, speed-control reward
best = (dev_reward(DV), 0, {k: v.clone() for k, v in head.state_dict().items()}); log({"rl_epoch": 0, "dev_reward": round(best[0], 4)})
for ep in range(1, a.rl_epochs + 1):
    random.shuffle(TR); tot = 0.0
    for i in range(0, len(TR), a.batch):
        B = TR[i:i + a.batch]; loss = 0.0
        for d in B:
            lp = torch.log_softmax(head(d["h"]), -1); act = torch.multinomial(lp.exp(), 1).squeeze(1)
            nz = (act == 1).nonzero(); stop = int(nz[0]) if len(nz) else None
            n = (stop + 1) if stop is not None else d["T"]; R = reward(d, stop); tot += R
            loss = loss - R * lp[torch.arange(n), act[:n]].sum()
        opt.zero_grad(); (loss / len(B)).backward(); opt.step()
    dr = dev_reward(DV); log({"rl_epoch": ep, "train_reward": round(tot / len(TR), 4), "dev_reward": round(dr, 4), "sec": round(time.time() - t0)})
    if dr > best[0] + 1e-9:
        best = (dr, ep, {k: v.clone() for k, v in head.state_dict().items()})
head.load_state_dict(best[2]); torch.save(best[2], os.path.join(a.out, "head.pt"))

K = ("A-F1", "TIP", "TIR", "TI-F1", "PHIR", "RR", "NID", "BCFAR", "PIR")


def acts_of(d, tau):
    st = first_stop(logodds(d), tau); acts = [0] * d["T"]
    if st is not None:
        acts[st] = 1 + int(torch.argmax(d["A"][st, 1:]))      # tier from the perception A head
    return acts


def score(D, taus):
    dets = {L: [] for L in LANGS}
    for d in D:
        dets[d["L"]].append(call_detail(d["c"], {(d["c"]["id"], t): ACTIONS[x] for t, x in enumerate(acts_of(d, taus[d["L"]]))}, d["evs"]))
    r = {"ALL": agg(sum(dets.values(), []))} | {L: agg(v) for L, v in dets.items() if v}
    return {g: {k: round(100 * m[k], 2) for k in K} for g, m in r.items()}


def conformal(eps):
    out = {}
    for L in LANGS:
        S = sorted(float(logodds(d).max()) for d in CA if d["L"] == L); k = math.ceil((len(S) + 1) * (1 - eps))
        out[L] = S[k - 1] if k <= len(S) else float("inf")
    return out


res = {"best_rl_epoch": best[1], "dev_reward": best[0], "train_sec": round(time.time() - t0), "args": vars(a)}
for name, taus in [(f"eps{int(100 * e)}", conformal(e)) for e in (0.01, 0.02, 0.05)] + [("uncal", {L: 0.0 for L in LANGS})]:
    res[name] = {"tau": taus, "test": score(TE, taus), "test_unseen": score(TU, taus)}
    log({name: {sp: res[name][sp]["ALL"] for sp in ("test", "test_unseen")}})
json.dump(res, open(os.path.join(a.out, "eval.json"), "w"), indent=1)
log({"SCORL DONE": True})
