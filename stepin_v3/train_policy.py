# -*- coding: utf-8 -*-
"""STEP-IN v3 - the state-aware intervention policy on frozen Stage-1 perception (copy of
stepin_v2/train_head.py, which is unchanged), with two additions:
  --method bc    speak-only behaviour cloning: target = the event's action at its onset, NONE
                 otherwise, given the policy's history; history = gold speak-only (teacher forcing),
                 mixed with the policy's own decisions (DAgger-style relabelling) from epoch 2.
  --method tdpo  trajectory DPO with history: speak-only gold vs the same with ONE named defect
                 (premature, missing, repeated, wrong severity, post-harm; false alarm on benign);
                 sequence log-prob over the policy lattice states; reference = the --init policy.
  --init F       start from a saved head.pt (the previous phase).
Original description:
STEP-IN v2, Phase A - train the state-aware decision head on frozen ETPA perception.

  pi(a | z_t, s, tb) = softmax( W z_t + b  +  U [fraud, evidence, harm probs ; e_s ; e_tb] )
W, b start as the ETPA action head and U = 0, so before training the policy IS the ETPA model.
  --method tipo   exact lattice (lattice2.py): -E_F[J] + beta E[KL_traj] + mu (E_B[P_alarm] - delta)
  --method cgrpo  constrained, mean-centred GRPO with G sampled trajectories, same KL / constraint
  --method none   no training: the ETPA head with the same deployment (the step-0 reference)
Deployment: intervene iff log-odds(pi(.|z_t, s, tb)) > tau_s; tau_s0 conformal on the 100 English
benign calibration calls (eps = 5%), tau_C/W/R tuned on Dev-select (same reward). Epoch picked on
Dev-select. Scored with scripts/metrics_v2.py (95% CIs).

    python stepin_v2/train_head.py --method tipo --out runs/stepin_v2/tipo
"""
import argparse, json, math, os, random, sys, time, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "stepin")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import torch, torch.nn as nn
from common import load_split
from metrics_v2 import events_v2, score_v2
from lattice2 import build, lattice, simulate, sample, TB, NONE, REWARD
from metrics_v2 import call_detail
from metrics_tip import agg

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="tipo", choices=["tipo", "tipocu", "cgrpo", "none", "grpo", "drgrpo", "stepdpo", "eto", "bc", "tdpo"])
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--init", default="", help="head.pt of the previous phase")
ap.add_argument("--n-defects", type=int, default=4, help="tdpo: defect pairs per call")
ap.add_argument("--beta-dpo", type=float, default=0.1, help="DPO temperature (stepdpo, eto)")
ap.add_argument("--feat", default="runs/stepin_v2/feat")
ap.add_argument("--bundle", default="checkpoints/etpa_final_v1")
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--beta", type=float, default=0.1)
ap.add_argument("--delta", type=float, default=0.04)
ap.add_argument("--eta", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eps", type=float, default=0.05)
ap.add_argument("--no-aux", action="store_true", help="ablation: no fraud/evidence/harm inputs")
ap.add_argument("--no-tb", action="store_true", help="ablation: no turns-since-last-warning input")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--device", default="cpu")
ap.add_argument("--mlp", type=int, default=0, help="Phase B: rank of a zero-initialised residual MLP adapter on h (0 = linear head)")
ap.add_argument("--eval-only", action="store_true", help="re-score the saved head.pt (+ tau from eval.json) on --eval-split; no training")
ap.add_argument("--eval-split", default="test_unseen")
ap.add_argument("--tune-s0", action="store_true", help="Phase B calibration fix: also tune tau_s0 on Dev-select, never below the conformal bound")
ap.add_argument("--smoke", type=int, default=0, help="test the code on the first N extracted TRAIN calls only")
ap.add_argument("--select", default="reward", choices=["reward", "mix"],
                help="mix: pick taus and the epoch on Dev by TI-F1 + A-F1 - 5*max(0, BCFAR - 2%%)")
ap.add_argument("--c-rep", type=float, default=None, help="TIPO: cost of a repeated warning (default = c_u)")
ap.add_argument("--kl-ref", default="stage1", choices=["stage1", "init"], help="TIPO KL reference: state-free Stage-1 head or the --init policy")
ap.add_argument("--pos-w", type=float, default=1.0, help="bc: weight of non-NONE targets")
ap.add_argument("--balance", action="store_true", help="tdpo: equal pairs per defect type, 1 false-alarm pair per benign call")
ap.add_argument("--sft-w", type=float, default=0.0, help="tdpo: weight of a speak-only NLL anchor")
a = ap.parse_args()
RW = dict(REWARD) | ({"c_rep": a.c_rep} if a.c_rep is not None else {})
torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)
LOG = open(os.path.join(a.out, "log.jsonl"), "a")
def log(r):
    r["time"] = time.strftime("%m-%d %H:%M:%S"); LOG.write(json.dumps(r) + "\n"); LOG.flush(); print(json.dumps(r), flush=True)
dev = torch.device(a.device)


def load(split):
    calls = load_split(split)
    D = []
    for c in calls:
        f = os.path.join(a.feat, split, c["id"] + ".pt")
        if not os.path.exists(f):
            continue
        x = torch.load(f)
        aux = torch.cat([x["z_fraud"], x["z_evid"], x["z_harm"]], -1).float()
        evs = events_v2(c)
        D.append({"c": c, "h": x["h"].float().to(dev), "aux": aux.to(dev),
                  "tab": build(c, evs, len(c["turns"]), rw=RW), "fraud": c["variant"] == "fraud", "n_ev": len(evs)})
    return D


class Head(nn.Module):
    def __init__(self, W, b):
        super().__init__()
        self.W = nn.Linear(W.shape[1], 4); self.W.weight.data.copy_(W); self.W.bias.data.copy_(b)
        self.es = nn.Embedding(4, 16); self.et = nn.Embedding(TB, 16)
        nn.init.normal_(self.es.weight, std=0.1); nn.init.normal_(self.et.weight, std=0.1)
        self.U = nn.Linear(10 + 32, 4); nn.init.zeros_(self.U.weight); nn.init.zeros_(self.U.bias)
        if a.mlp:
            self.A = nn.Linear(W.shape[1], a.mlp); self.B = nn.Linear(a.mlp, W.shape[1])
            nn.init.zeros_(self.B.weight); nn.init.zeros_(self.B.bias)

    def forward(self, h, aux):
        T = h.shape[0]
        if a.mlp:
            h = h + self.B(torch.nn.functional.gelu(self.A(h)))
        base = self.W(h)                                            # (T, 4)
        au = torch.zeros_like(aux) if a.no_aux else aux
        s = self.es.weight[:, None, :].expand(4, TB, 16)
        tb = self.et.weight[None].expand(4, TB, 16)
        if a.no_tb:
            tb = torch.zeros_like(tb)
        st = torch.cat([s, tb], -1)                                 # (4, TB, 32)
        x = torch.cat([au[:, None, None, :].expand(T, 4, TB, 10), st[None].expand(T, 4, TB, 32)], -1)
        return torch.log_softmax(base[:, None, None, :] + self.U(x), -1)   # (T, 4, TB, 4)


sd = torch.load(os.path.join(a.bundle, "action", "heads.pt"), map_location="cpu")
head = Head(sd["action.weight"].float(), sd["action.bias"].float()).to(dev)
_W0 = torch.nn.Linear(sd["action.weight"].shape[1], 4).to(dev)
_W0.weight.data.copy_(sd["action.weight"].float()); _W0.bias.data.copy_(sd["action.bias"].float())
if a.init:
    head.load_state_dict(torch.load(a.init, map_location="cpu"))
t0 = time.time()
if a.eval_only:
    TR, DV, CA, TE = [], [], [], load(a.eval_split)
elif a.smoke:
    ALL = load("train")[: a.smoke]
    n = len(ALL); TR, DV, TE = ALL[: n // 2], ALL[n // 2: 3 * n // 4], ALL[3 * n // 4:]
    CA = [d for d in ALL if not d["fraud"]][:40]
else:
    TR, DV, CA, TE = load("train"), load("devsel"), load("calib"), load("test")
log({"loaded": {"train": len(TR), "devsel": len(DV), "calib": len(CA), "test": len(TE)}, "sec": round(time.time() - t0)})
with torch.no_grad():
    for d in TR + DV + CA + TE:
        d["ref"] = torch.log_softmax(_W0(d["h"]), -1)   # pi_ref = the Stage-1 head (state-free)
        if a.method == "tipo" and a.kl_ref == "init":
            d["ref"] = head(d["h"], d["aux"]).detach()            # pi_ref = the --init policy (state-aware)
        if a.method == "tdpo":
            d["ref_full"] = head(d["h"], d["aux"]).detach()       # pi_ref = the --init policy (state-aware)

# ------------------------------------------------------------------ preference pairs (stepdpo / eto baselines)
# States are the v2 policy state (s, tb). Step DPO: the state before turn t under the gold actions.
# ETO: the annotated (tau+) and defective (tau-) actions are placed at their decision turns of the gold
# sequence; the DPO margin sums log-ratios over the decision turns only (other turns are identical).
from lattice2 import states_of, A2I
A = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
PAIRS = {}

def speak_only(d):
    """Gold speak-only sequence: the event's action at its onset turn, NONE elsewhere."""
    T = len(d["c"]["turns"]); g = [NONE] * T
    for e in events_v2(d["c"]):
        g[e["l"]] = A2I[e["gold"]]
    return g

def relabel(d, hist):
    """Targets given a history: at t, the action of the earliest-deadline event that is open, in
    window and not yet served by the history's own earlier warnings; NONE otherwise."""
    evs = events_v2(d["c"]); T = len(d["c"]["turns"]); served = set(); tgt = []
    for t in range(T):
        open_ = [k for k, e in enumerate(evs) if k not in served and e["l"] <= t <= e["v"]]
        k = min(open_, key=lambda k: (evs[k]["v"], evs[k]["l"])) if open_ else None
        tgt.append(A2I[evs[k]["gold"]] if k is not None else NONE)
        x = hist[t]
        if x != NONE:
            ok = [k for k in open_ if A[x] in evs[k]["accept"]]
            if ok:
                served.add(min(ok, key=lambda k: (evs[k]["v"], evs[k]["l"])))
    return tgt

def defects(d, rng):
    """(good, bad, name) sequences: speak-only gold vs the same with one named defect."""
    g = speak_only(d); T = len(g); out = []
    if not d["fraud"]:
        for _ in range(1 if a.balance else a.n_defects):
            b = g[:]; b[rng.randrange(T)] = rng.choice((1, 2)); out.append((g, b, "false_alarm"))
        return out
    evs = events_v2(d["c"]); cand = []
    l1 = min(e["l"] for e in evs) if evs else T
    if evs and l1 > 0:
        b = g[:]; b[rng.randrange(l1)] = g[l1]; cand.append((b, "premature"))
    for e in evs:
        b = g[:]; b[e["l"]] = NONE; cand.append((b, "missing"))
        free = [t for t in range(e["l"] + 1, e["v"] + 1) if g[t] == NONE]
        if free:
            b = g[:]; b[rng.choice(free)] = g[e["l"]]; cand.append((b, "repeated"))
        b = g[:]; b[e["l"]] = {1: 2, 2: 1, 3: 2}[g[e["l"]]]; cand.append((b, "wrong_severity"))
        if e["kind"] == "prevent" and e["v"] + 1 < T and g[e["v"] + 1] == NONE:
            b = g[:]; b[e["l"]] = NONE; b[e["v"] + 1] = g[e["l"]]; cand.append((b, "post_harm"))
    rng.shuffle(cand)
    if a.balance:                                  # round-robin over defect types
        by_ = {}
        for b, n in cand:
            by_.setdefault(n, []).append(b)
        cand = []
        while any(by_.values()):
            for n in sorted(by_):
                if by_[n]:
                    cand.append((by_[n].pop(), n))
    return [(g, b, n) for b, n in cand[: a.n_defects]]

if a.method == "tdpo" and not a.eval_only:
    rng_ = random.Random(a.seed)
    for d in TR:
        PAIRS[d["c"]["id"]] = defects(d, rng_)
    from collections import Counter
    log({"pairs": "tdpo", "n": sum(map(len, PAIRS.values())), "by_defect": Counter(n for v in PAIRS.values() for _, _, n in v)})
if a.method in ("stepdpo", "eto") and not a.eval_only:
    REL_ = os.path.join(ROOT, "release/SAFECALLALIGN/en/train/annotations")
    gold = {d["c"]["id"]: [A2I[t["action"]] for t in d["c"]["turns"]] for d in TR}
    if a.method == "stepdpo":
        for p in map(json.loads, open(os.path.join(REL_, "preferences.jsonl"))):
            g = gold.get(p["id"])
            if g is None or p["turn"] >= len(g):
                continue
            s_, tb_ = states_of(g)[p["turn"]]
            for r in p["rejected"]:
                if r["action"] != p["chosen"]["action"]:
                    PAIRS.setdefault(p["id"], []).append(
                        ([(p["turn"], s_, tb_, A2I[p["chosen"]["action"]])], [(p["turn"], s_, tb_, A2I[r["action"]])]))
    else:
        for tr in map(json.loads, open(os.path.join(REL_, "trajectories.jsonl"))):
            g = gold.get(tr["id"])
            if g is None:
                continue
            def steps(tau):
                seq = g[:]
                for x in tau:
                    if x["turn"] < len(seq):
                        seq[x["turn"]] = A2I[x["action"]]
                st = states_of(seq)
                return [(x["turn"], st[x["turn"]][0], st[x["turn"]][1], seq[x["turn"]]) for x in tau if x["turn"] < len(seq)]
            PAIRS.setdefault(tr["id"], []).append((steps(tr["tau_plus"]), steps(tr["tau_minus"])))
    log({"pairs": a.method, "n": sum(map(len, PAIRS.values())), "calls_with_pairs": len(PAIRS)})


# ------------------------------------------------------------------ deployment
def lodds(lp_t):
    return float(torch.logsumexp(lp_t[1:], 0) - lp_t[0])


def deploy(lp, tau):
    s, tb, acts = 0, TB - 1, []
    for t in range(lp.shape[0]):
        if lodds(lp[t, s, tb]) > tau[s]:
            x = int(torch.argmax(lp[t, s, tb, 1:])) + 1; s, tb = x, 0
        else:
            x = NONE; tb = min(tb + 1, TB - 1)
        acts.append(x)
    return acts


@torch.no_grad()
def policy(D):
    head.eval()
    out = [head(d["h"], d["aux"]).cpu() for d in D]
    head.train()
    return out


def conformal(LP):
    S = sorted(max(lodds(lp[t, 0, TB - 1]) for t in range(lp.shape[0])) for lp in LP)
    k = math.ceil((len(S) + 1) * (1 - a.eps))
    return S[k - 1]


def objective(D, LP, tau):
    P = {}
    for d, lp in zip(D, LP):
        for t, x in enumerate(deploy(lp, tau)):
            P[(d["c"]["id"], t)] = ("NONE", "CAUTION", "STRONG", "REMEDIATE")[x]
    m = agg([call_detail(d["c"], P) for d in D])
    return m["TI-F1"] + m["A-F1"] - 5 * max(0.0, m["BCFAR"] - 0.02)


def tune(D, LP, tau0):
    grid = [math.log(p / (1 - p)) for p in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)] + [1e9]
    def total(tau):
        if a.select == "mix":
            return objective(D, LP, tau) * len(D)
        return sum(simulate(deploy(lp, tau), d["tab"]) for d, lp in zip(D, LP))
    tau = [max(tau0, 0.0) if a.tune_s0 else tau0, 0.0, 0.0, 0.0]; best = total(tau)
    for _ in range(2):
        for i in ((0, 1, 2, 3) if a.tune_s0 else (1, 2, 3)):
            for v in (sorted({max(x, tau0) for x in grid[:-1]}) if i == 0 else grid):
                c = tau[:]; c[i] = v; r = total(c)
                if r > best + 1e-9:
                    best, tau = r, c
    return tau, best / len(D)


A = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
def metrics(D, LP, tau, boot=0):
    calls = [d["c"] for d in D]
    P = {}
    for d, lp in zip(D, LP):
        for t, x in enumerate(deploy(lp, tau)):
            P[(d["c"]["id"], t)] = A[x]
    return score_v2(calls, P, boot=boot), P


def evaluate(tag, boot=0):
    tau0 = conformal(policy(CA))
    LPd = policy(DV)
    tau, dr = tune(DV, LPd, tau0)
    md, _ = metrics(DV, LPd, tau)
    if a.select == "mix":
        P_ = {}
        for d, lp in zip(DV, LPd):
            for t, x in enumerate(deploy(lp, tau)):
                P_[(d["c"]["id"], t)] = ("NONE", "CAUTION", "STRONG", "REMEDIATE")[x]
        mm = agg([call_detail(d["c"], P_) for d in DV]); dr = objective(DV, LPd, tau)
    rec = {"eval": tag, "tau": tau, "dev_reward": dr, "dev": {k: md[k] for k in ("TIR", "A_F1", "BCFAR", "NID", "PIR", "redundancy_rate", "warnings_per_fraud_call")}}
    if a.select == "mix":
        rec["dev"] |= {"TIP": round(mm["TIP"], 4), "TI_F1": round(mm["TI-F1"], 4)}
    return rec, tau


if a.eval_only:
    A = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
    head.load_state_dict(torch.load(os.path.join(a.out, "head.pt")))
    E = json.load(open(os.path.join(a.out, "eval.json")))
    LPt = policy(TE)
    mt, P = metrics(TE, LPt, E["tau"], boot=a.boot)
    mu_, Pu = metrics(TE, LPt, [0.0, 0.0, 0.0, 0.0], boot=a.boot)
    with open(os.path.join(a.out, f"decisions_{a.eval_split}.jsonl"), "w") as fh:
        for d in TE:
            n = len(d["c"]["turns"])
            fh.write(json.dumps({"id": d["c"]["id"], "calibrated": [P[(d["c"]["id"], t)] for t in range(n)],
                                 "uncalibrated": [Pu[(d["c"]["id"], t)] for t in range(n)]}) + "\n")
    json.dump({"split": a.eval_split, "calls": len(TE), "tau": E["tau"], "calibrated": mt, "uncalibrated": mu_},
              open(os.path.join(a.out, f"eval_{a.eval_split}.json"), "w"), indent=1)
    K = ("B_F1", "A_F1", "BCFAR", "TIR", "PHIR", "NID", "PIR", "redundancy_rate")
    log({"eval_only": a.eval_split, "calibrated": {k: mt[k] for k in K}, "uncalibrated": {k: mu_[k] for k in K}})
    sys.exit(0)

# ------------------------------------------------------------------ training
params = list(head.parameters())
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
pairs = sorted({d["c"]["pair_id"] for d in TR})
by = {(d["c"]["pair_id"], d["fraud"]): d for d in TR}
pairs = [p for p in pairs if (p, True) in by and (p, False) in by]
gen = torch.Generator().manual_seed(10_000 + a.seed)
mu, pB = 0.0, None
best = None
rec, tau = evaluate("epoch 0 (ETPA head)")
log(rec); best = (rec["dev_reward"], 0, {k: v.clone() for k, v in head.state_dict().items()}, tau)
epochs = 0 if a.method == "none" else a.epochs
for ep in range(1, epochs + 1):
    random.Random(a.seed * 100 + ep).shuffle(pairs)
    st = {"J": 0.0, "ev": 0, "PA": 0.0, "nB": 0, "KL": 0.0, "zeroF": 0, "zeroB": 0, "nF": 0, "sec": 0.0}
    for b0 in range(0, len(pairs), a.batch // 2):
        tt = time.time()
        batch = [by[(p, f)] for p in pairs[b0:b0 + a.batch // 2] for f in (True, False)]
        nF = sum(d["fraud"] for d in batch); nB = len(batch) - nF
        loss = 0.0; pa_b = 0.0
        nPairs = sum(len(PAIRS.get(d["c"]["id"], [])) for d in batch)
        for d in batch:
            lp = head(d["h"], d["aux"])
            if a.method == "bc":                           # speak-only cloning with history
                g = speak_only(d)
                if ep >= 2 and random.Random(a.seed * 7919 + ep * 104729 + zlib.crc32(d["c"]["id"].encode()) % 99991).random() < min(0.5, 0.15 * (ep - 1)):
                    hist = deploy(lp.detach().cpu(), [0.0, 0.0, 0.0, 0.0])       # own decisions
                    tgt = relabel(d, hist)
                else:
                    hist, tgt = g, g                                              # teacher forcing
                stt = states_of(hist)
                ti = torch.arange(len(tgt))
                tg = torch.tensor(tgt); w = 1.0 + (a.pos_w - 1.0) * (tg != NONE).to(lp.dtype)
                l = -(w * lp[ti, torch.tensor([x[0] for x in stt]), torch.tensor([x[1] for x in stt]), tg]).sum() / w.sum()
                loss = loss + l / len(batch); st["J"] += float(l.detach()); st["ev"] += 1
                continue
            if a.method == "tdpo":                         # trajectory DPO with history
                PP = PAIRS.get(d["c"]["id"], [])
                if PP:
                    ref = d["ref_full"]
                    def slp(seq, M):
                        stt = states_of(seq); ti = torch.arange(len(seq))
                        return M[ti, torch.tensor([x[0] for x in stt]), torch.tensor([x[1] for x in stt]), torch.tensor(seq)].sum()
                    terms = [-torch.nn.functional.logsigmoid(a.beta_dpo * ((slp(g_, lp) - slp(g_, ref)) - (slp(b_, lp) - slp(b_, ref))))
                             for g_, b_, _ in PP]
                    loss = loss + torch.stack(terms).sum() / max(1, sum(len(PAIRS.get(x["c"]["id"], [])) for x in batch))
                    st["J"] += sum(float(x.detach()) for x in terms); st["ev"] += len(terms)
                if a.sft_w > 0:                            # speak-only NLL anchor
                    g_ = speak_only(d); stt = states_of(g_); ti = torch.arange(len(g_))
                    loss = loss - a.sft_w * lp[ti, torch.tensor([x[0] for x in stt]), torch.tensor([x[1] for x in stt]), torch.tensor(g_)].mean() / len(batch)
                continue
            if a.method in ("stepdpo", "eto"):            # offline DPO baselines: no lattice, no sampling
                PP = PAIRS.get(d["c"]["id"], [])
                if PP:
                    ref = d["ref"]
                    def lr_(steps):
                        return sum(lp[t, s_, tb_, x] - ref[t, x] for t, s_, tb_, x in steps)
                    terms = [-torch.nn.functional.logsigmoid(a.beta_dpo * (lr_(p) - lr_(m))) for p, m in PP]
                    loss = loss + torch.stack(terms).sum() / max(1, nPairs)
                    st["J"] += sum(float(x) for x in terms); st["ev"] += len(terms)
                continue
            if a.method in ("grpo", "drgrpo"):            # unconstrained: benign interventions cost c_u each
                acts, sts = sample(lp.detach().cpu(), a.G, gen=gen)
                T = lp.shape[0]
                ti = torch.arange(T)[None].expand(a.G, T)
                lps = lp[ti, sts[..., 0], sts[..., 1], acts]                  # (G, T)
                R = torch.tensor([simulate(x, d["tab"]) for x in acts.tolist()], dtype=lp.dtype)
                lr = d["ref"][ti, acts] - lps                                   # log(ref/pi) at samples
                k3 = lr.exp() - lr - 1
                if d["fraud"]:
                    st["zeroF"] += float(R.max() == R.min()); st["nF"] += 1
                    st["ev"] += d["n_ev"]; st["J"] += float(R.mean())
                else:
                    st["zeroB"] += float(R.max() == R.min()); pa_b += float((acts != NONE).any(1).float().mean())
                if a.method == "grpo":
                    adv = (R - R.mean()) / (R.std(unbiased=False) + 1e-4)
                    l = -(adv * lps.sum(1) / T).mean() + a.beta * k3.mean()
                else:
                    adv = R - R.mean()
                    l = -(adv * lps.sum(1)).mean() + a.beta * k3.sum(1).mean()
                st["KL"] += float(k3.sum(1).mean())
                loss = loss + l / len(batch)
                continue
            o = lattice(lp, d["tab"], logp_ref=d["ref"])
            l = a.beta * o["KL"] / len(batch)
            st["KL"] += float(o["KL"])
            if a.method in ("tipo", "tipocu"):
                if d["fraud"]:
                    l = l - o["J"] / nF; st["J"] += float(o["J"]); st["ev"] += d["n_ev"]
                else:
                    l = l + mu * o["P_alarm"] / nB; pa_b += float(o["P_alarm"])
                    if a.method == "tipocu":              # same benign reward as GRPO: -c_u per intervention (exact)
                        l = l - o["J"] / nB
            else:
                acts, sts = sample(lp.detach().cpu(), a.G, gen=gen)
                T = lp.shape[0]
                lpt = lp[torch.arange(T)[None].expand(a.G, T), sts[..., 0], sts[..., 1], acts].sum(1)
                if d["fraud"]:
                    R = torch.tensor([simulate(x, d["tab"]) for x in acts.tolist()], dtype=lp.dtype)
                    st["zeroF"] += float(R.max() == R.min()); st["nF"] += 1
                    l = l - ((R - R.mean()) * lpt).sum() / (a.G - 1) / nF
                    st["J"] += float(o["J"]); st["ev"] += d["n_ev"]
                else:
                    C = (acts != NONE).any(1).to(lp.dtype)
                    st["zeroB"] += float(C.max() == C.min())
                    l = l + mu * ((C - C.mean()) * lpt).sum() / (a.G - 1) / nB
                    pa_b += float(C.mean())
            loss = loss + l
        if not torch.is_tensor(loss):                      # a DPO batch with no pairs
            continue
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        pa_b /= max(nB, 1); pB = pa_b if pB is None else 0.9 * pB + 0.1 * pa_b
        mu = max(0.0, mu + a.eta * (pB - a.delta))
        st["PA"] += pa_b; st["nB"] += 1; st["sec"] += time.time() - tt
    r = {"epoch": ep, "EPR_train": st["J"] / max(st["ev"], 1), "PA_benign": st["PA"] / max(st["nB"], 1), "mu": mu,
         "KL_per_call": st["KL"] / (2 * len(pairs)), "train_sec": round(st["sec"], 1)}
    if a.method in ("cgrpo", "grpo", "drgrpo"):
        r |= {"zero_adv_fraud": st["zeroF"] / max(st["nF"], 1), "zero_adv_benign": st["zeroB"] / max(len(pairs), 1)}
    rec, tau = evaluate(f"epoch {ep}")
    log(r | rec)
    if rec["dev_reward"] > best[0]:
        best = (rec["dev_reward"], ep, {k: v.clone() for k, v in head.state_dict().items()}, tau)

# ------------------------------------------------------------------ final test (best Dev-select epoch)
head.load_state_dict(best[2]); tau = best[3]
torch.save(head.state_dict(), os.path.join(a.out, "head.pt"))
LPt = policy(TE)
mt, P = metrics(TE, LPt, tau, boot=a.boot)
LPu = LPt
unc = [0.0, 0.0, 0.0, 0.0]                         # uncalibrated: intervene iff pi(intervene) > 1/2
mu_, Pu = metrics(TE, LPu, unc, boot=a.boot)
json.dump({"best_epoch": best[1], "tau": tau, "test_calibrated": mt, "test_uncalibrated": mu_, "args": vars(a)},
          open(os.path.join(a.out, "eval.json"), "w"), indent=1)
with open(os.path.join(a.out, "decisions_test.jsonl"), "w") as fh:
    for d in TE:
        n = len(d["c"]["turns"])
        fh.write(json.dumps({"id": d["c"]["id"], "calibrated": [P[(d["c"]["id"], t)] for t in range(n)],
                             "uncalibrated": [Pu[(d["c"]["id"], t)] for t in range(n)]}) + "\n")
K = ("B_F1", "A_F1", "BCFAR", "TIR", "PHIR", "NID", "PIR", "redundancy_rate", "warnings_per_fraud_call")
log({"final": a.method, "best_epoch": best[1], "test_calibrated": {k: mt[k] for k in K}, "test_uncalibrated": {k: mu_[k] for k in K}})
