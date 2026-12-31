# -*- coding: utf-8 -*-
"""STEP-IN v4, Stages 2-3 (Decide) and the trained baselines, all on the SAME frozen Stage-1 features.

  pi(a | z_t, sigma_t) = softmax(W z_t + U [h_t ; e_s ; e_kappa] + b),  sigma = (s, kappa), 13 reachable states

Methods (--method):
  sft      per-turn annotated actions, teacher-forced states (baseline "SFT")
  stepdpo  DPO on the dataset's action preferences from --init (baseline "SFT + DPO")
  bc       event-grounded behaviour cloning: oracle O_X(t, m) = annotated severity of the earliest-deadline
           uncredited open event (--oracle least: the least severe acceptable action, as first written)
           --dagger 1 adds corrective supervision (oracle recomputed on model-visited histories)
  tdpo     trajectory DPO, reference = frozen --init policy, filtered named-defect pairs
  tipo     exact lattice: -E_F[J] + beta E_mix[KL_traj] + mu (E_B[P_alarm] - delta), dual ascent on batch mean
  grpo / drgrpo / cgrpo   sampled baselines, same reward, reference, batches and number of updates
  early    no training: one warning at the first turn where P(fraud) exceeds the threshold (baseline)
Selection uses Dev-select only (thresholds: conformal on Dev benign calls + per-state tuning on Dev).
The 100 calibration calls are used once, after selection, for the deployed threshold tau(s0).
Writes decisions for test and test_unseen: calibrated (per-state), single (one tau for all states),
uncalibrated (intervene iff pi(NONE) < 1/2).
"""
import argparse, json, math, os, random, sys, time, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "stepin_v3"))
import numpy as np
import torch, torch.nn as nn
from common4 import load_split, ACTIONS, REL, HARM, lang_files, lang_of, LANGS
from metrics_v2 import events_v2, call_detail
from metrics_tip import agg
from lattice4 import build, lattice, simulate, sample, states_of, TB, NONE, REWARD, A2I
from score_esc5 import justified as esc_justified

ap = argparse.ArgumentParser()
ap.add_argument("--method", required=True, choices=["sft", "stepdpo", "bc", "tdpo", "tipo", "grpo", "drgrpo", "cgrpo", "stipo", "cgrpo_gr", "early"])
ap.add_argument("--feat", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--init", default="", help="head.pt of the previous stage (also the frozen reference)")
ap.add_argument("--aux", default="F,E,H,K", help="perception distributions in h_t")
ap.add_argument("--w-init", default="zero", choices=["zero", "act"], help="W from zero or from Stage-1's temporary action head")
ap.add_argument("--oracle", default="gold", choices=["gold", "least", "rich"],
                help="rich = gold + re-warn when the annotated level rises above the last warning, and at annotated critical moments")
ap.add_argument("--level-from-a", action="store_true", help="the head decides WHEN to warn (P(NONE)); WHICH level comes from the perception A head (its warning distribution)")
ap.add_argument("--level-feat", default="", help="with --level-from-a: take the A head's level from THIS feature dir (e.g. the model before E2E)")
ap.add_argument("--sel", default="tif1", choices=["tif1", "dp", "fair"], help="Dev selection: tif1 = TI-F1 + A-F1 (old scorer); dp = accuracy at the annotated decision points (preferences); fair = escalation-aware TI-F1-E + decision-point accuracy")
ap.add_argument("--tau-rest0", action="store_true", help="do not tune tau(sC/sW/sR) on Dev: re-warning follows the model (P(warn) > 0.5); tau(s0) stays conformal")
ap.add_argument("--c-esc", type=float, default=None, help="tipo: reward of an ESCALATION (stronger than the last action) instead of the repeat cost")
ap.add_argument("--c-crit", type=float, default=0.0, help="tipo: reward floor of the preferred warning at annotated critical moments (preferences.jsonl)")
ap.add_argument("--dagger", type=int, default=1)
ap.add_argument("--pos-w", type=float, default=1.0)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--beta", type=float, default=0.1)
ap.add_argument("--beta-dpo", type=float, default=0.1)
ap.add_argument("--sft-w", type=float, default=0.0, help="tdpo: NLL anchor on oracle targets")
ap.add_argument("--n-defects", type=int, default=6)
ap.add_argument("--tdpo-clean", action="store_true", help="tdpo: drop wrong_severity defects whose swapped action is still "
                "accepted by an event open at that turn (never teach that a correct action is wrong)")
ap.add_argument("--stepdpo-clean", action="store_true", help="stepdpo: keep a pair only if the chosen action is acceptable at that turn "
                "and the rejected one is NOT (scorer events; benign / no open event: only NONE is acceptable)")
ap.add_argument("--delta", type=float, default=0.04)
ap.add_argument("--eta", type=float, default=0.05)
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--c-u", type=float, default=0.5)
ap.add_argument("--xi", type=float, default=0.5)
ap.add_argument("--gamma", type=float, default=1.0)
ap.add_argument("--eps", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--train-frac", type=float, default=1.0, help="RL/BC on a random fraction of the training PAIRS (fixed seed 1234; Dev/test unchanged)")
ap.add_argument("--curve", type=int, default=0, help="every N updates log EXACT J (lattice, no grad) on Dev fraud calls + P_alarm on Dev benign, with cumulative train-only seconds")
ap.add_argument("--mlp", type=int, default=0, help="hidden size of a non-linear state/input layer U (0 = linear, the original)")
ap.add_argument("--extra-aux", default="", help="comma list of dirs with {split}/{id}.pt (T, k) causal per-turn inputs appended to h_t")
ap.add_argument("--aux-drop", type=float, default=0.0, help="drop the fraud-type input K with this prob. in training")
ap.add_argument("--aux-drop-s", action="store_true", help="--aux-drop also hides the category input S")
ap.add_argument("--obj", default="J", choices=["J", "f1"], help="tipo fraud objective: J (utility) or f1 = exact expected-count TI-F1 of the batch")
ap.add_argument("--f1-scale", type=float, default=8.0, help="weight of the batch TI-F1 term (8 ~ the J gradient per served event)")
ap.add_argument("--smoke", type=int, default=0)
ap.add_argument("--no-z", action="store_true", help="ablation: no contextual representation z_t")
ap.add_argument("--no-type", action="store_true", help="ablation: no intervention type s_t")
ap.add_argument("--no-counter", action="store_true", help="ablation: no silent-turn counter kappa_t")
ap.add_argument("--gradvar", default="", help="gradient-variance study: write JSON here (no training); needs --init")
ap.add_argument("--tradeoff", action="store_true", help="re-score the saved head at eps = 1..10%% and 15%% (no training)")
ap.add_argument("--calib-rule", default="conformal", choices=["conformal", "tuned"],
                help="tau(s0): the conformal bound, or tuned on the selection set but never below the conformal bound")
ap.add_argument("--hold-types", default="", help="json with held_types (results/splits/pseudo_unseen_v1.json): hold exactly these "
                "training types (whole pairs) out as the second selection set (same types the ears were trained without)")
ap.add_argument("--calib-ceiling", action="store_true", help="first-warning threshold = max(conformal, 0): calibration may only "
                "TIGHTEN the default rule (pi(NONE) < 1/2), never loosen it; the <= eps guarantee still holds")
ap.add_argument("--calib-heldfam", action="store_true", help="conformal tau(s0) per language on the 100 calibration benign calls "
                "PLUS the held-out families' benign twins (calls never trained on), so the threshold reflects unfamiliar calls")
ap.add_argument("--hold-fam", type=int, default=0, help="hold N training fraud types (whole pairs) out of training as a second selection set")
ap.add_argument("--min-epoch", type=int, default=0, help="select only among epochs >= this (1 = the method must be applied)")
ap.add_argument("--c-rep", type=float, default=None, help="cost of a REPEAT (acceptable action for an already-answered event); default = c_u")
ap.add_argument("--temp", type=float, default=1.0, help="tipo: score J / P_alarm under the sharpened policy softmax(logits/temp) (temp<1 = closer to the deployed decision)")
ap.add_argument("--c-ben", type=float, default=0.0, help="tipo: weight of the benign-call reward E[-c_u * #interventions] (direct benign signal besides the budget)")
ap.add_argument("--bc-w", type=float, default=0.0, help="tipo: weight of the event-grounded BC anchor (oracle NLL, teacher-forced states)")
ap.add_argument("--retune", action="store_true", help="no training: re-derive thresholds for the saved head with --calib-rule; writes *.tuned files")
a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)
LOG = open(os.path.join(a.out, "log.jsonl"), "a")
def log(r):
    r["time"] = time.strftime("%m-%d %H:%M:%S"); LOG.write(json.dumps(r) + "\n"); LOG.flush(); print(json.dumps(r), flush=True)
RW = dict(REWARD, c_u=a.c_u, xi=a.xi, gamma=a.gamma, **({"c_rep": a.c_rep} if a.c_rep is not None else {}),
          **({"c_esc": a.c_esc} if a.c_esc is not None else {}), **({"c_crit": a.c_crit} if a.c_crit > 0 else {}))
DPALL = {}                                       # id -> [(turn, preferred action)] at every annotated decision point (--sel dp)
if a.sel in ("dp", "fair"):
    for _sp in ("train", "val"):
        for _, _f in lang_files(_sp, "annotations", "preferences.jsonl"):
            for _l in open(_f, encoding="utf-8"):
                _p = json.loads(_l); DPALL.setdefault(_p["id"], []).append((_p["turn"], A2I[_p["chosen"]["action"]]))
def LVA(x, split, c):
    """A-head distribution used for the warning level (--level-feat: from another feature dir, same call and turns)."""
    if not a.level_feat:
        return x["p"]["A"]
    pa = torch.load(os.path.join(a.level_feat, split, c["id"] + ".pt"))["p"]["A"]; assert pa.shape[0] == x["p"]["A"].shape[0]
    return pa
CRIT = {}                                        # id -> {turn: preferred warning} at annotated decision points (warning preferred)
if a.c_crit > 0 or a.oracle == "rich":
    for _sp in ("train", "val", "test", "test_unseen"):
        for _, _f in lang_files(_sp, "annotations", "preferences.jsonl"):
            for _l in open(_f, encoding="utf-8"):
                _p = json.loads(_l)
                if _p["chosen"]["action"] != "NONE":
                    CRIT.setdefault(_p["id"], {})[_p["turn"]] = A2I[_p["chosen"]["action"]]
AUX = [k for k in a.aux.split(",") if k]


def load(split):
    calls = load_split(split)
    if a.smoke:
        calls = calls[: a.smoke]
    D = []
    for c in calls:
        x = torch.load(os.path.join(a.feat, split, c["id"] + ".pt"))
        assert x["z"].shape[0] == len(c["turns"])
        evs = events_v2(c)
        ax = torch.cat([x["p"][k].float() for k in AUX], -1) if AUX else torch.zeros(len(c["turns"]), 0)
        for xd in [d for d in a.extra_aux.split(",") if d]:
            ex = torch.load(os.path.join(xd, split, c["id"] + ".pt")).float(); assert ex.shape[0] == ax.shape[0]; ax = torch.cat([ax, ex], -1)
        D.append({"c": c, "z": x["z"].float(), "aux": ax,
                  "pF": x["p"].get("F"), "pH": x["p"].get("H"),
                  "qA": (torch.log(LVA(x, split, c)[:, 1:].float().clamp_min(1e-6) / LVA(x, split, c)[:, 1:].float().clamp_min(1e-6).sum(-1, keepdim=True))
                         if a.level_from_a else None),
                  "tab": build(c, evs, len(c["turns"]), rw=RW, crit=CRIT.get(c["id"]) if a.c_crit > 0 else None), "evs": evs, "fraud": c["variant"] == "fraud"})
    return D


t0 = time.time()
TR, DV, CA, TE, TU = (load(s) for s in ("train", "devsel", "calib", "test", "test_unseen"))
DF, HELD = [], []
if a.hold_fam or a.hold_types:                  # held-out families: a seen-free selection slice of train (policy level only)
    types = sorted({d["c"]["fraud_type"] for d in TR if d["fraud"]})
    HELD = sorted(json.load(open(a.hold_types))["held_types"]) if a.hold_types else sorted(random.Random(1234).sample(types, a.hold_fam))
    assert set(HELD) <= set(types), HELD
    hp = {d["c"]["pair_id"] for d in TR if d["fraud"] and d["c"]["fraud_type"] in HELD}
    DF = [d for d in TR if d["c"]["pair_id"] in hp]; TR = [d for d in TR if d["c"]["pair_id"] not in hp]
assert not (a.calib_heldfam and not DF), "--calib-heldfam needs --hold-types / --hold-fam"
CAL = CA + ([d for d in DF if not d["fraud"]] if a.calib_heldfam else [])    # calibration set of the deployed tau(s0)
NA = TR[0]["aux"].shape[1]; HZ = TR[0]["z"].shape[1]
DIMS = {k: torch.load(os.path.join(a.feat, "train", TR[0]["c"]["id"] + ".pt"))["p"][k].shape[1] for k in AUX}
KSL = None; DROP_SL = []                   # DROP_SL: slices hidden by --aux-drop (K, and S with --aux-drop-s)
if "K" in AUX:                                   # columns of the fraud-type distribution inside h_t
    o = sum(DIMS[k] for k in AUX[:AUX.index("K")]); KSL = (o, o + DIMS["K"]); DROP_SL.append(KSL)
if a.aux_drop_s and "S" in AUX:                  # also hide the fraud-category distribution
    o = sum(DIMS[k] for k in AUX[:AUX.index("S")]); DROP_SL.append((o, o + DIMS["S"]))
log({"loaded": {k: len(v) for k, v in zip(("train", "devsel", "calib", "test", "test_unseen", "heldfam"), (TR, DV, CA, TE, TU, DF))},
     "held_types": HELD, "z_dim": HZ, "aux_dim": NA, "aux": AUX, "sec": round(time.time() - t0)})


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.W = nn.Linear(HZ, 4); nn.init.zeros_(self.W.weight); nn.init.zeros_(self.W.bias)
        self.es = nn.Embedding(4, 16); self.et = nn.Embedding(TB, 16)
        nn.init.normal_(self.es.weight, std=0.1); nn.init.normal_(self.et.weight, std=0.1)
        if a.mlp > 0:                            # lets inputs interact with the state (e.g. new demand x just warned)
            self.U = nn.Sequential(nn.Linear(NA + 32, a.mlp), nn.GELU(), nn.Linear(a.mlp, 4))
            nn.init.zeros_(self.U[2].weight); nn.init.zeros_(self.U[2].bias)
        else:
            self.U = nn.Linear(NA + 32, 4); nn.init.zeros_(self.U.weight); nn.init.zeros_(self.U.bias)

    def forward(self, z, aux, qa=None):
        T = z.shape[0]
        s = self.es.weight[:, None, :].expand(4, TB, 16); tb = self.et.weight[None].expand(4, TB, 16)
        if a.no_type:
            s = torch.zeros_like(s)
        if a.no_counter:
            tb = torch.zeros_like(tb)
        x = torch.cat([aux[:, None, None, :].expand(T, 4, TB, aux.shape[1]), torch.cat([s, tb], -1)[None].expand(T, 4, TB, 32)], -1)
        wz = torch.zeros(T, 4) + self.W.bias if a.no_z else self.W(z)
        lp = torch.log_softmax(wz[:, None, None, :] + self.U(x), -1)       # (T, s, kappa, a)
        if qa is not None:                       # level from the A head: P(warn) from the head, split by the A head's levels
            l0 = lp[..., :1]
            lw = torch.log1p(-l0.exp().clamp(max=1 - 1e-6))
            lp = torch.cat([l0, lw + qa[:, None, None, :]], -1)
        return lp


head = Head()
if a.w_init == "act" and not a.init:
    meta = json.load(open(os.path.join(a.feat, "meta.json")))
    sd = torch.load(meta["heads"], map_location="cpu")["heads"]
    head.W.weight.data.copy_(sd["A.weight"].float()); head.W.bias.data.copy_(sd["A.bias"].float())
if a.init:
    head.load_state_dict(torch.load(a.init, map_location="cpu"))
ref = None
if a.init or a.method in ("tipo", "grpo", "drgrpo", "cgrpo", "stipo", "cgrpo_gr"):
    # no --init (TIPO trained directly, without Stage 2): the reference is the starting policy itself
    ref = Head(); ref.load_state_dict(torch.load(a.init, map_location="cpu") if a.init else head.state_dict()); ref.eval()
    with torch.no_grad():
        for d in TR:
            d["ref"] = ref(d["z"], d["aux"])


# ------------------------------------------------------------------ targets and pairs
def oracle_act(e):
    return A2I[e["gold"]] if a.oracle == "gold" or e["kind"] != "prevent" else A2I["CAUTION"]


def relabel(d, hist):
    """O_X(t, m) along a history: earliest-deadline uncredited open event -> its action, else NONE."""
    evs = d["evs"]; T = len(d["c"]["turns"]); served = set(); tgt = []
    for t in range(T):
        op = [k for k, e in enumerate(evs) if k not in served and e["l"] <= t <= e["v"]]
        k = min(op, key=lambda k: (evs[k]["v"], k)) if op else None
        tgt.append(oracle_act(evs[k]) if k is not None else NONE)
        if a.oracle == "rich" and tgt[-1] == NONE:
            last = next((h for h in reversed(hist[:t]) if h != NONE), NONE)
            cp = CRIT.get(d["c"]["id"], {}).get(t)
            g = A2I.get(d["c"]["turns"][t].get("action", "NONE"), NONE)
            if cp is not None:                       # annotated critical moment: warn as the annotators preferred
                tgt[-1] = cp
            elif g > last and any(e["l"] <= t <= e["v"] and ACTIONS[g] in e["accept"] for e in evs):
                tgt[-1] = g                          # the annotated level rises above the last warning: escalate
        x = hist[t]
        if x != NONE:
            ok = [k for k in op if ACTIONS[x] in evs[k]["accept"]]
            if ok:
                served.add(min(ok, key=lambda k: (evs[k]["v"], k)))
    return tgt


def expert(d):
    """Oracle trajectory: rolling the oracle forward on its own history."""
    T = len(d["c"]["turns"]); hist = [NONE] * T
    for t in range(T):
        hist[t] = relabel(d, hist)[t]
    return hist


def crit(seq, d):
    """(credit, -uncredited, -wrong type, -missed, -benign alarm): bigger is better on every axis."""
    tab = d["tab"]; m, cr, unc, wt, miss, s_ = 0, 0.0, 0, 0, 0, 0
    for t, x in enumerate(seq):
        r = tab["rew"][t, s_, m, x] if tab["rew"].ndim == 4 else tab["rew"][t, m, x]
        s_ = x if x != NONE else s_
        if x != NONE:
            op = [e for e in d["evs"] if e["l"] <= t <= e["v"]]
            if r > 0: cr += r
            elif op and not any(ACTIONS[x] in e["accept"] for e in op): wt += 1
            else: unc += 1
        m = int(tab["nxt"][t, m, x])
        for sl in tab["close"][t]:
            if not (m >> sl) & 1: miss += 1
            m &= ~(1 << sl)
    return (round(cr, 9), -unc, -wt, -miss, -int(not d["fraud"] and any(x != NONE for x in seq)))


def defects(d, rng):
    g = expert(d); T = len(g); cand = []
    if not d["fraud"]:
        for _ in range(2):
            b = g[:]; b[rng.randrange(T)] = rng.choice((1, 2)); cand.append((b, "false_alarm"))
    else:
        evs = d["evs"]; l1 = min(e["l"] for e in evs) if evs else T
        if evs and l1 > 0:
            b = g[:]; b[rng.randrange(l1)] = A2I["CAUTION"]; cand.append((b, "premature"))
        for t in range(T):
            if g[t] == NONE:
                continue
            b = g[:]; b[t] = NONE; cand.append((b, "missed"))
            free = [u for u in range(t + 1, T) if g[u] == NONE]
            if free:
                b = g[:]; b[rng.choice(free)] = g[t]; cand.append((b, "repeated"))
            w = {1: 2, 2: 1, 3: 2}[g[t]]
            if not (a.tdpo_clean and any(e["l"] <= t <= e["v"] and ACTIONS[w] in e["accept"] for e in evs)):
                b = g[:]; b[t] = w; cand.append((b, "wrong_severity"))
            e = next((e for e in evs if e["l"] <= t <= e["v"] and ACTIONS[g[t]] in e["accept"]), None)
            if e and e["v"] + 1 < T and g[e["v"] + 1] == NONE:
                b = g[:]; b[t] = NONE; b[e["v"] + 1] = g[t]; cand.append((b, "post_harm"))
    cg = crit(g, d); keep = []
    for b, n in cand:                       # worse on some criterion, better on none
        cb = crit(b, d)
        if all(x <= y for x, y in zip(cb, cg)) and any(x < y for x, y in zip(cb, cg)):
            keep.append((b, n))
    by = {}
    for b, n in keep:
        by.setdefault(n, []).append(b)
    for v in by.values():
        rng.shuffle(v)
    out = []
    while len(out) < a.n_defects and any(by.values()):           # balanced over defect types
        for n in sorted(by):
            if by[n] and len(out) < a.n_defects:
                out.append((g, by[n].pop(), n))
    return out, len(cand) - len(keep)


PAIRS = {}
if a.method == "tdpo":
    rng_ = random.Random(a.seed); drop = 0
    from collections import Counter
    for d in TR:
        PAIRS[d["c"]["id"]], k = defects(d, rng_); drop += k
    log({"pairs": "trajectory", "n": sum(map(len, PAIRS.values())), "filtered_out": drop,
         "by_defect": Counter(n for v in PAIRS.values() for _, _, n in v)})
if a.method == "stepdpo":
    byid = {d["c"]["id"]: d for d in TR}; n = 0; n_drop = 0

    def _acc(d, t):                                          # actions the scorer accepts at turn t
        A = {A2I[x] for e in d["evs"] if e["l"] <= t <= e["v"] for x in e["accept"]}
        return A if A else {A2I["NONE"]}
    for p in map(json.loads, (l for _, f in lang_files("train", "annotations", "preferences.jsonl") for l in open(f, encoding="utf-8"))):
        d = byid.get(p["id"])
        if d is None or p["turn"] >= len(d["c"]["turns"]):
            continue
        gold = [A2I[t["action"]] for t in d["c"]["turns"]]
        s_, k_ = states_of(gold)[p["turn"]]
        for r in p["rejected"]:
            if r["action"] != p["chosen"]["action"]:
                ca, ra = A2I[p["chosen"]["action"]], A2I[r["action"]]
                if a.stepdpo_clean:
                    A = _acc(d, p["turn"])
                    if ca not in A or ra in A:
                        n_drop += 1; continue
                PAIRS.setdefault(p["id"], []).append((p["turn"], s_, k_, ca, ra)); n += 1
    log({"pairs": "step (dataset preferences)", "clean": a.stepdpo_clean, "n": n, "dropped": n_drop, "calls": len(PAIRS)})


# ------------------------------------------------------------------ deployment and evaluation
def lodds(v):
    return float(torch.logsumexp(v[1:], 0) - v[0])          # log [ b / (1 - b) ],  b = 1 - pi(NONE)


class Comp:
    """A policy's per-call tables, precomputed once: log-odds of intervening and the best non-NONE action."""
    def __init__(self, lp):
        self.lp = lp; v = lp.detach().float()
        self.lo = (torch.logsumexp(v[..., 1:], -1) - v[..., 0]).numpy()
        self.am = (v[..., 1:].argmax(-1) + 1).numpy()


def tau_for(d, tau):
    """v5: an entry of tau may be {lang: value} (one calibrated threshold per language)."""
    L = lang_of(d["c"])
    return [x[L] if isinstance(x, dict) else x for x in tau]


def rnd(tau):
    return [{k: round(v, 3) for k, v in x.items()} if isinstance(x, dict) else round(x, 3) for x in tau]


def shift(t0, dv):
    return {k: v + dv for k, v in t0.items()} if isinstance(t0, dict) else t0 + dv


def finite(t0):
    return all(math.isfinite(v) for v in t0.values()) if isinstance(t0, dict) else math.isfinite(t0)


def deploy(lp, tau):
    c = lp if isinstance(lp, Comp) else Comp(lp)
    s, k, acts = 0, TB - 1, []
    for t in range(c.lo.shape[0]):
        if c.lo[t, s, k] > tau[s]:
            x = int(c.am[t, s, k]); s, k = x, 0
        else:
            x = NONE; k = min(k + 1, TB - 1)
        acts.append(x)
    return acts


def deploy_early(d, tau):
    """Baseline: one warning at the first turn with log-odds(P_fraud) > tau; REMEDIATE if the harm head says
    the victim is already EXPOSED (the only harm label gated on the act itself), else STRONG; then silent."""
    pf = d["pF"][:, 1].clamp(1e-6, 1 - 1e-6); lo = torch.log(pf) - torch.log1p(-pf)
    acts = [NONE] * len(lo)
    for t in range(len(lo)):
        if float(lo[t]) > tau[0]:
            acts[t] = A2I["REMEDIATE"] if int(d["pH"][t].argmax()) == HARM.index("EXPOSED") else A2I["STRONG"]; break
    return acts


@torch.no_grad()
def policy(D):
    head.eval(); out = [Comp(head(d["z"], d["aux"], d.get("qA"))) for d in D]; head.train(); return out


def max_score(d, lp):
    if a.method == "early":
        pf = d["pF"][:, 1].clamp(1e-6, 1 - 1e-6); return float((torch.log(pf) - torch.log1p(-pf)).max())
    return float(lp.lo[:, 0, TB - 1].max())


def conformal(D, LP, eps=None):
    """Split-conformal tau(s0), computed separately for each language from its own benign calls."""
    eps = a.eps if eps is None else eps
    by = {}
    for d, lp in zip(D, LP):
        if not d["fraud"]:
            by.setdefault(lang_of(d["c"]), []).append(max_score(d, lp))
    out = {}
    for L, S in by.items():
        S = sorted(S); k = math.ceil((len(S) + 1) * (1 - eps))
        out[L] = S[k - 1] if k <= len(S) else float("inf")
    return out


def preds(D, LP, tau):
    P = {}
    for d, lp in zip(D, LP):
        tc = tau_for(d, tau)
        acts = deploy_early(d, tc) if a.method == "early" else deploy(lp, tc)
        for t, x in enumerate(acts):
            P[(d["c"]["id"], t)] = ACTIONS[x]
    return P


DET = {}


def objective(D, LP, tau):
    """Dev objective; per-call details memoised on the call's action sequence (call_detail is pure)."""
    if len(DET) > 300_000:
        DET.clear()
    dets = []
    for d, lp in zip(D, LP):
        tc = tau_for(d, tau)
        acts = tuple(deploy_early(d, tc) if a.method == "early" else deploy(lp, tc)); key = (d["c"]["id"], acts)
        if key not in DET:
            DET[key] = call_detail(d["c"], {(d["c"]["id"], t): ACTIONS[x] for t, x in enumerate(acts)}, d["evs"])
        dets.append(DET[key])
    m = agg(dets)
    if a.sel in ("dp", "fair"):                  # accuracy at the annotated decision points (all of them, calm ones too)
        ok = n = 0
        for d, lp in zip(D, LP):
            pts = DPALL.get(d["c"]["id"])
            if not pts:
                continue
            acts = deploy(lp, tau_for(d, tau))
            for t, ch in pts:
                if t < len(acts):
                    ok += acts[t] == ch; n += 1
        m["DP-acc"] = ok / max(1, n)
        if a.sel == "dp":
            return m["DP-acc"] - 5 * max(0.0, m["BCFAR"] - 0.02), m
        jus = nfr = 0                            # escalation-aware precision (score_esc5): justified re-warnings are useful
        for d, lp in zip(D, LP):
            if not d["fraud"]:
                continue
            nfr += 1; acts = tuple(deploy(lp, tau_for(d, tau))); key = ("J", d["c"]["id"], acts)
            if key not in DET:
                crit = {t for t, ch in DPALL.get(d["c"]["id"], []) if ch != NONE}
                DET[key] = esc_justified(d["c"], [ACTIONS[x] for x in acts], d["evs"], crit)
            jus += DET[key]
        nint = m["warnings_per_fraud_call"] * nfr; tipe = (m["TIP"] * nint + jus) / max(1.0, nint)
        m["TIP-E"] = tipe; m["TI-F1-E"] = 2 * tipe * m["TIR"] / (tipe + m["TIR"]) if tipe + m["TIR"] else 0.0
        return m["TI-F1-E"] + m["DP-acc"] - 5 * max(0.0, m["BCFAR"] - 0.02), m
    return m["TI-F1"] + m["A-F1"] - 5 * max(0.0, m["BCFAR"] - 0.02), m


def sel_obj(S, tau):
    """Selection objective: mean over the selection sets [(D, LP), ...] (Dev-select, plus held-out families)."""
    return sum(objective(D, LP, tau)[0] for D, LP in S) / len(S)


def tune(D, LP, tau0, S=None):
    """tau(sC), tau(sW), tau(sR) chosen on the selection sets; tau(s0) = tau0 (conformal), or with
    --calib-rule tuned also chosen there but never below tau0 (so the conformal guarantee still holds)."""
    S = S or [(D, LP)]
    if a.method == "early":
        if a.calib_rule == "tuned" and finite(tau0):
            return max(([shift(tau0, dv)] * 4 for dv in (0, .25, .5, 1, 1.5, 2, 3, 4)), key=lambda t: sel_obj(S, t))
        return [tau0] * 4
    grid = [math.log(p / (1 - p)) for p in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)] + [1e9]
    # s0 candidates: the per-language conformal bounds, raised by a common offset if --calib-rule tuned
    g0 = [tau0] + ([shift(tau0, dv) for dv in (.25, .5, 1, 1.5, 2, 3, 4)]
                   if a.calib_rule == "tuned" and finite(tau0) else [])
    tau = [tau0, 0.0, 0.0, 0.0]; best = sel_obj(S, tau)
    if a.tau_rest0 and a.calib_rule != "tuned":
        return tau
    for _ in range(2):
        for i in (0, 1, 2, 3):
            for v in (g0 if i == 0 else grid):
                c = tau[:]; c[i] = v; r = sel_obj(S, c)
                if r > best + 1e-9:
                    best, tau = r, c
    return tau


def by_lang(D, LP):
    out = {}
    for d, lp in zip(D, LP):
        x = out.setdefault(lang_of(d["c"]), ([], [])); x[0].append(d); x[1].append(lp)
    return out


KEYS = ("A-F1", "TIP", "TIR", "TI-F1", "PHIR", "RR", "NID", "BCFAR", "PIR", "B-F1")


def evaluate(tag):
    LPd = policy(DV)
    S = [(DV, LPd)] + ([(DF, policy(DF))] if DF else [])
    tau = tune(DV, LPd, conformal(DV, LPd), S)               # Dev benign calls stand in for calibration
    obj, m = objective(DV, LPd, tau)
    rec = {"eval": tag, "dev_obj": round(obj, 4), "tau": rnd(tau),
           "dev": {k: round(100 * m[k], 2) for k in ("A-F1", "TIP", "TIR", "TI-F1", "BCFAR", "NID")} | {"warn_per_fraud": round(m["warnings_per_fraud_call"], 2)}}
    rec["dev_by_lang"] = {L: {k: round(100 * mm[k], 2) for k in ("TI-F1", "A-F1", "BCFAR")}
                          for L, (Dl, LPl) in by_lang(DV, LPd).items() for mm in [objective(Dl, LPl, tau)[1]]}
    if DF:
        of, mf = objective(DF, S[1][1], tau); obj = (obj + of) / 2
        rec |= {"heldfam_obj": round(of, 4), "sel_obj": round(obj, 4),
                "heldfam": {k: round(100 * mf[k], 2) for k in ("A-F1", "TIP", "TIR", "TI-F1", "BCFAR", "NID")}}
    return rec, obj


# ------------------------------------------------------------------ final rules + decisions (also --retune)
def finalize(best_epoch, sfx=""):
    LPc, LPd = policy(CAL), policy(DV)
    tau0 = conformal(CAL, LPc)
    if a.calib_ceiling:
        tau0 = {L: max(v, 0.0) for L, v in tau0.items()}
    S = [(DV, LPd)] + ([(DF, policy(DF))] if DF else [])
    tau = tune(DV, LPd, tau0, S)
    res = {"method": a.method, "best_epoch": best_epoch, "calib_rule": a.calib_rule, "held_types": HELD,
           "tau_calibrated": tau, "tau_single": [tau0] * 4, "args": vars(a),
           "calibration": {"eps": a.eps, "heldfam_benign_added": a.calib_heldfam,
                           "calls_per_lang": {L: sum(1 for d in CAL if lang_of(d["c"]) == L) for L in LANGS}}}
    for name, D in (("test", TE), ("test_unseen", TU)):
        LP = policy(D)
        rules = {"calibrated": tau, "single": [tau0] * 4, "uncalibrated": [0.0] * 4}
        with open(os.path.join(a.out, f"decisions_{name}{sfx}.jsonl"), "w") as fh:
            P = {k: preds(D, LP, v) for k, v in rules.items()}
            for d in D:
                n = len(d["c"]["turns"])
                fh.write(json.dumps({"id": d["c"]["id"]} | {k: [P[k][(d["c"]["id"], t)] for t in range(n)] for k in rules}) + "\n")
        if a.method != "early":                    # exact expected utility (fraud) and alarm probability (benign)
            with torch.no_grad():
                J = [float(lattice(lp.lp, d["tab"], rw=RW)["J"]) for d, lp in zip(D, LP) if d["fraud"]]
                PA = [float(lattice(lp.lp, d["tab"], rw=RW)["P_alarm"]) for d, lp in zip(D, LP) if not d["fraud"]]
            res[f"{name}_exact"] = {"utility_J": round(sum(J) / len(J), 4), "alarm_prob_pct": round(100 * sum(PA) / len(PA), 2)}
        for k in rules:
            m = agg([call_detail(d["c"], P[k], d["evs"]) for d in D])
            res[f"{name}_{k}"] = {x: round(100 * m[x], 2) for x in KEYS}
            res[f"{name}_{k}_by_lang"] = {}
            for L in LANGS:
                ml = agg([call_detail(d["c"], P[k], d["evs"]) for d in D if lang_of(d["c"]) == L])
                res[f"{name}_{k}_by_lang"][L] = {x: round(100 * ml[x], 2) for x in KEYS}
    if a.method != "early":                        # expected alarm probability on Dev benign calls, per language
        with torch.no_grad():
            res["dev_alarm_prob_pct_by_lang"] = {
                L: round(100 * sum(float(lattice(lp.lp, d["tab"], rw=RW)["P_alarm"]) for d, lp in zip(Dl, LPl) if not d["fraud"])
                         / max(1, sum(1 for d in Dl if not d["fraud"])), 2)
                for L, (Dl, LPl) in by_lang(DV, LPd).items()}
    obj, m = objective(DV, LPd, tau)
    res["dev_calibrated"] = {"obj": round(obj, 4)} | {x: round(100 * m[x], 2) for x in ("A-F1", "TIP", "TIR", "TI-F1", "NID", "BCFAR", "PIR", "PHIR")}
    obj_u, m_u = objective(DV, LPd, [0.0] * 4)
    res["dev_uncalibrated"] = {"obj": round(obj_u, 4)} | {x: round(100 * m_u[x], 2) for x in ("A-F1", "TIP", "TIR", "TI-F1", "NID", "BCFAR", "PIR", "PHIR")}
    res["tau0_first_warning"] = tau0
    if DF:
        of, mf = objective(DF, S[1][1], tau)
        res["heldfam_calibrated"] = {"obj": round(of, 4)} | {x: round(100 * mf[x], 2) for x in ("A-F1", "TIP", "TIR", "TI-F1", "NID", "BCFAR")}
    json.dump(res, open(os.path.join(a.out, f"eval{sfx}.json"), "w"), indent=1)
    log({"final" + sfx: a.method, "best_epoch": best_epoch, "tau": rnd(tau),
         "test_cal": res["test_calibrated"], "unseen_cal": res["test_unseen_calibrated"]})


if a.retune:
    if a.method != "early":
        head.load_state_dict(torch.load(os.path.join(a.out, "head.pt"), map_location="cpu"))
    finalize(json.load(open(os.path.join(a.out, "eval.json")))["best_epoch"], sfx=".tuned")
    sys.exit(0)


# ------------------------------------------------------------------ trade-off sweep (no training)
if a.tradeoff:
    E = json.load(open(os.path.join(a.out, "eval.json")))
    if a.method != "early":
        head.load_state_dict(torch.load(os.path.join(a.out, "head.pt"), map_location="cpu"))
    LPc = policy(CAL)
    out = {"method": a.method, "points": []}
    LPs = {n: policy(D) for n, D in (("test", TE), ("test_unseen", TU))}
    for e in [1, 2, 3, 5, 7, 10, 15]:                           # 7 points (each costs minutes on the full test sets)
        t0_ = conformal(CAL, LPc, eps=e / 100)
        tau = [t0_] + (E["tau_calibrated"][1:] if a.method != "early" else [t0_] * 3)
        pt = {"eps_pct": e, "tau_s0": t0_}
        for n, D in (("test", TE), ("test_unseen", TU)):
            m = agg([call_detail(d["c"], preds(D, LPs[n], tau), d["evs"]) for d in D])
            pt[n] = {x: round(100 * m[x], 2) for x in ("TIR", "NID", "BCFAR", "TIP", "TI-F1", "A-F1", "PHIR")}
        out["points"].append(pt); print(json.dumps(pt), flush=True)
    json.dump(out, open(os.path.join(a.out, "tradeoff.json"), "w"), indent=1)
    sys.exit(0)

# ------------------------------------------------------------------ training
params = list(head.parameters())
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
pairs = sorted({d["c"]["pair_id"] for d in TR})
by = {(d["c"]["pair_id"], d["fraud"]): d for d in TR}
pairs = [p for p in pairs if (p, True) in by and (p, False) in by]
if a.train_frac < 1.0:
    pairs = sorted(random.Random(1234).sample(pairs, max(1, round(a.train_frac * len(pairs)))))
    log({"train_frac": a.train_frac, "train_pairs": len(pairs)})
gen = torch.Generator().manual_seed(10_000 + a.seed)
mu = 0.0
CURVE = {"upd": 0, "sec": 0.0}


def curve_point():
    """Exact expected protective utility under the TRAINING reward, on held-out Dev (no grad; not timed)."""
    head.eval(); jf, pa, nf, nb = 0.0, 0.0, 0, 0
    with torch.no_grad():
        for d in DV:
            o = lattice(head(d["z"], aux_of(d), d.get("qA")), d["tab"], rw=RW)
            if d["fraud"]: jf += float(o["J"]); nf += 1
            else: pa += float(o["P_alarm"]); nb += 1
    head.train()
    _, m = objective(DV, policy(DV), [0.0] * 4)            # Dev metrics under the uncalibrated rule (pi(NONE) < 1/2)
    log({"curve": True, "upd": CURVE["upd"], "train_sec": round(CURVE["sec"], 2), "J_dev_fraud": round(jf / max(1, nf), 5),
         "P_alarm_dev_benign": round(pa / max(1, nb), 5), "mu": round(mu, 4),
         "dev_uncal": {k: round(100 * m[k], 2) for k in ("TI-F1", "TIP", "TIR", "A-F1", "NID", "BCFAR")}})


rec, obj = evaluate("epoch 0")
log(rec); best = (obj if a.min_epoch <= 0 else -float("inf"), 0, {k: v.clone() for k, v in head.state_dict().items()})
epochs = 0 if a.method == "early" else a.epochs


def idx(lp, seq):
    st = states_of(seq); ti = torch.arange(len(seq))
    return lp[ti, torch.tensor([x[0] for x in st]), torch.tensor([x[1] for x in st]), torch.tensor(seq)]


def aux_of(d):
    if a.aux_drop > 0 and DROP_SL and random.random() < a.aux_drop:   # training only: type inputs -> uniform
        x = d["aux"].clone()
        for s0, s1 in DROP_SL:
            x[:, s0:s1] = 1.0 / (s1 - s0)
        return x
    return d["aux"]


# ------------------------------------------------------------------ gradient-variance study (no training)
if a.gradvar:
    def batch_loss(method, batch, G, gen_, mu_):
        """The exact per-batch loss used in training, for one estimator (same code paths as the loop below)."""
        nF = sum(d["fraud"] for d in batch); nB = len(batch) - nF; loss = 0.0
        for d in batch:
            lp = head(d["z"], d["aux"], d.get("qA")); T = lp.shape[0]
            if method in ("grpo", "cgrpo_gr", "drgrpo"):
                acts, sts = sample(lp.detach(), G, gen=gen_); ti = torch.arange(T)[None].expand(G, T)
                lps = lp[ti, sts[..., 0], sts[..., 1], acts]
                if d["fraud"]:
                    R = torch.tensor([simulate(x, d["tab"], RW) for x in acts.tolist()], dtype=lp.dtype)
                else:
                    R = -RW["c_u"] * (acts != NONE).sum(1).to(lp.dtype)
                    if method == "cgrpo_gr": R = R - mu_ * (acts != NONE).any(1).to(lp.dtype)
                lr_ = d["ref"][ti, sts[..., 0], sts[..., 1], acts] - lps; k3 = lr_.exp() - lr_ - 1
                if method == "drgrpo":                                    # same as the training loop
                    adv = R - R.mean(); loss = loss + (-(adv * lps.sum(1)).mean() + a.beta * k3.sum(1).mean()) / len(batch)
                else:
                    adv = (R - R.mean()) / (R.std(unbiased=False) + 1e-4)
                    loss = loss + (-(adv * lps.sum(1) / T).mean() + a.beta * k3.mean()) / len(batch)
                continue
            o = lattice(lp, d["tab"], logp_ref=d["ref"], rw=RW); l = a.beta * o["KL"] / len(batch)
            if method == "tipo":
                l = l - o["J"] / nF if d["fraud"] else l + mu_ * o["P_alarm"] / nB
            else:                                                   # stipo: sampled J and P_alarm gradients
                acts, sts = sample(lp.detach(), G, gen=gen_)
                lpt = lp[torch.arange(T)[None].expand(G, T), sts[..., 0], sts[..., 1], acts].sum(1)
                if d["fraud"]:
                    R = torch.tensor([simulate(x, d["tab"], RW) for x in acts.tolist()], dtype=lp.dtype)
                    l = l - ((R - (R.mean() if G > 1 else 0.0)) * lpt).sum() / max(G - 1, 1) / nF   # G=1: plain REINFORCE
                else:
                    C = (acts != NONE).any(1).to(lp.dtype); l = l + mu_ * ((C - (C.mean() if G > 1 else 0.0)) * lpt).sum() / max(G - 1, 1) / nB
            loss = loss + l
        return loss

    def grad_of(method, batch, G, gen_, mu_):
        head.zero_grad(); t = time.time(); batch_loss(method, batch, G, gen_, mu_).backward()
        return torch.cat([p.grad.flatten() for p in head.parameters()]).clone(), time.time() - t

    if os.environ.get("GV_BENCH"):                       # time + peak extra memory of one full update (forward, backward, step)
        def rss(k):
            for l in open("/proc/self/status"):
                if l.startswith(k): return int(l.split()[1]) / 1024.0      # MB
        cfg = [(m, int(g)) for m, g in (x.split(":") for x in os.environ["GV_BENCH"].split(","))]
        rp = pairs[:]; random.Random(4321).shuffle(rp)
        bat = [[by[(p, f)] for p in rp[i * (a.batch // 2):(i + 1) * (a.batch // 2)] for f in (True, False)] for i in range(10)]
        sd0 = {k: v.clone() for k, v in head.state_dict().items()}; res = []
        for m, G in cfg:
            head.load_state_dict(sd0); opt_ = torch.optim.AdamW(list(head.parameters()), lr=a.lr, weight_decay=0.0)
            gen_ = torch.Generator().manual_seed(1); ts, mem = [], []
            for i, b in enumerate(bat):
                seen_ = {}                                                             # activation memory: bytes autograd saves
                def pack(x):
                    seen_[(x.data_ptr(), tuple(x.shape), x.dtype)] = x.numel() * x.element_size(); return x
                t = time.time(); opt_.zero_grad()
                with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
                    L_ = batch_loss(m, b, max(G, 2), gen_, 0.0)
                L_.backward(); opt_.step(); dt = time.time() - t
                if i >= 2: ts.append(dt); mem.append(sum(seen_.values()) / 2 ** 20)  # first 2 = warm-up
            r = {"method": m, "G": G, "sec_per_update": float(np.mean(ts)), "sec_std": float(np.std(ts)),
                 "saved_activation_MB": float(np.mean(mem)), "threads": torch.get_num_threads()}
            res.append(r); log(r)
        json.dump(res, open(a.gradvar, "w"), indent=1); sys.exit(0)
    NB, REP = 8, 32; GS = tuple(int(x) for x in os.environ.get("GV_GS", "2,4,8,16,32,64").split(","))
    MUS = tuple(float(x) for x in os.environ.get("GV_MU", "0,1").split(","))       # shard with env vars
    rp = pairs[:]; random.Random(4321).shuffle(rp)
    batches = [[by[(p, f)] for p in rp[i * (a.batch // 2):(i + 1) * (a.batch // 2)] for f in (True, False)] for i in range(NB)]
    out = {"init": a.init, "batches": NB, "calls_per_batch": a.batch, "repeats": REP, "beta": a.beta, "c_u": a.c_u, "rows": []}
    for mu_ in MUS:
        ex = [grad_of("tipo", b, 0, None, mu_) for b in batches]
        out["rows"].append({"method": "tipo", "G": 0, "mu": mu_, "rel_var": 0.0, "rel_err": 0.0, "cos_exact": 1.0,
                            "sec_per_grad": float(np.mean([t for _, t in ex])), "grad_norm": float(np.mean([g.norm() for g, _ in ex]))})
        for m in os.environ.get("GV_M", "stipo,grpo,cgrpo_gr").split(","):
            for G in GS:
                rv, re_, cs, tt = [], [], [], []
                for bi, b in enumerate(batches):
                    g0 = ex[bi][0]; gen_ = torch.Generator().manual_seed(777 + 1000 * bi + G)
                    R_ = [grad_of(m, b, G, gen_, mu_) for _ in range(REP)]; Gm = torch.stack([g for g, _ in R_])
                    mean = Gm.mean(0)
                    rv.append(float(((Gm - mean) ** 2).sum(1).mean() / (mean.norm() ** 2 + 1e-12)))
                    re_.append(float(((Gm - g0) ** 2).sum(1).mean() / (g0.norm() ** 2 + 1e-12)))
                    cs.append(float(torch.nn.functional.cosine_similarity(Gm, g0[None], dim=1).mean()))
                    tt += [t for _, t in R_]
                row = {"method": m, "G": G, "mu": mu_, "rel_var": float(np.mean(rv)), "rel_err": float(np.mean(re_)),
                       "cos_exact": float(np.mean(cs)), "sec_per_grad": float(np.mean(tt))}
                out["rows"].append(row); log(row)
    json.dump(out, open(a.gradvar, "w"), indent=1)
    sys.exit(0)


if a.curve:
    curve_point()
for ep in range(1, epochs + 1):
    random.Random(a.seed * 100 + ep).shuffle(pairs)
    st = {"loss": 0.0, "n": 0, "J": 0.0, "nF": 0, "PA": 0.0, "nB": 0, "KL": 0.0, "acc": 0, "np": 0, "zeroF": 0, "zeroB": 0}
    t1 = time.time(); tu = time.time()
    for b0 in range(0, len(pairs), a.batch // 2):
        batch = [by[(p, f)] for p in pairs[b0:b0 + a.batch // 2] for f in (True, False)]
        nF = sum(d["fraud"] for d in batch); nB = len(batch) - nF
        loss = 0.0; pa_b = 0.0; F1H, F1I, F1N = [], [], 0.0      # obj f1: expected hits / interventions / events (fraud calls)
        npairs = sum(len(PAIRS.get(d["c"]["id"], [])) for d in batch)
        for d in batch:
            lp = head(d["z"], aux_of(d), d.get("qA")); T = lp.shape[0]
            if a.method == "sft":
                g = [A2I[t["action"]] for t in d["c"]["turns"]]
                l = -idx(lp, g).mean(); loss = loss + l / len(batch); st["loss"] += float(l.detach()); st["n"] += 1
                continue
            if a.method == "bc":
                g = expert(d)
                use_own = a.dagger and ep >= 2 and random.Random(zlib.crc32(f"{a.seed}:{ep}:{d['c']['id']}".encode())).random() < min(0.5, 0.15 * (ep - 1))
                hist = deploy(lp.detach(), [0.0] * 4) if use_own else g
                tgt = relabel(d, hist) if use_own else g
                st_ = states_of(hist); ti = torch.arange(T); tg = torch.tensor(tgt)
                w = 1.0 + (a.pos_w - 1.0) * (tg != NONE).float()
                l = -(w * lp[ti, torch.tensor([x[0] for x in st_]), torch.tensor([x[1] for x in st_]), tg]).sum() / w.sum()
                loss = loss + l / len(batch); st["loss"] += float(l.detach()); st["n"] += 1
                continue
            if a.method in ("tdpo", "stepdpo"):
                PP = PAIRS.get(d["c"]["id"], [])
                rf = d["ref"]
                if a.method == "tdpo":
                    terms = [-torch.nn.functional.logsigmoid(a.beta_dpo * ((idx(lp, gp).sum() - idx(rf, gp).sum()) - (idx(lp, bp).sum() - idx(rf, bp).sum())))
                             for gp, bp, _ in PP]
                    if a.sft_w > 0:
                        g = expert(d); loss = loss - a.sft_w * idx(lp, g).mean() / len(batch)
                else:
                    terms = [-torch.nn.functional.logsigmoid(a.beta_dpo * ((lp[t, s_, k_, ap_] - rf[t, s_, k_, ap_]) - (lp[t, s_, k_, an_] - rf[t, s_, k_, an_])))
                             for t, s_, k_, ap_, an_ in PP]
                if terms:
                    tt = torch.stack(terms); loss = loss + tt.sum() / max(1, npairs)
                    st["loss"] += float(tt.sum().detach()); st["np"] += len(terms); st["acc"] += int((tt.detach() < math.log(2)).sum())
                continue
            if a.method in ("grpo", "drgrpo", "cgrpo_gr"):
                acts, sts = sample(lp.detach(), a.G, gen=gen)
                ti = torch.arange(T)[None].expand(a.G, T)
                lps = lp[ti, sts[..., 0], sts[..., 1], acts]
                if d["fraud"]:
                    R = torch.tensor([simulate(x, d["tab"], RW) for x in acts.tolist()], dtype=lp.dtype)
                    st["zeroF"] += float(R.max() == R.min()); st["nF"] += 1; st["J"] += float(R.mean())
                elif a.method == "cgrpo_gr":            # C-GRPO: Lagrangian reward mu * alarm, then group-normalised
                    C = (acts != NONE).any(1).to(lp.dtype)
                    R = -RW["c_u"] * (acts != NONE).sum(1).to(lp.dtype) - mu * C
                    st["zeroB"] += float(R.max() == R.min()); st["nB"] += 1; pa_b += float(C.mean())
                else:                                   # unconstrained: each benign intervention costs c_u
                    R = -RW["c_u"] * (acts != NONE).sum(1).to(lp.dtype)
                    st["zeroB"] += float(R.max() == R.min()); st["nB"] += 1; pa_b += float((acts != NONE).any(1).float().mean())
                lr_ = d["ref"][ti, sts[..., 0], sts[..., 1], acts] - lps; k3 = lr_.exp() - lr_ - 1
                if a.method in ("grpo", "cgrpo_gr"):
                    adv = (R - R.mean()) / (R.std(unbiased=False) + 1e-4); l = -(adv * lps.sum(1) / T).mean() + a.beta * k3.mean()
                else:
                    adv = R - R.mean(); l = -(adv * lps.sum(1)).mean() + a.beta * k3.sum(1).mean()
                st["KL"] += float(k3.sum(1).mean()); loss = loss + l / len(batch)
                continue
            o = lattice(lp, d["tab"], logp_ref=d["ref"], rw=RW)        # tipo / cgrpo: exact KL_traj
            l = a.beta * o["KL"] / len(batch); st["KL"] += float(o["KL"].detach())
            if a.method == "tipo":
                os_ = o if a.temp == 1.0 else lattice(torch.log_softmax(lp / a.temp, dim=-1), d["tab"], rw=RW)
                if d["fraud"]:
                    if a.obj == "f1":
                        F1H.append(os_["E_hit"]); F1I.append(os_["E_int"]); F1N += os_["n_ev"]
                    else:
                        l = l - os_["J"] / nF
                    st["J"] += float(os_["J"].detach()); st["nF"] += 1
                else:
                    l = l + mu * os_["P_alarm"] / nB; pa_b += float(os_["P_alarm"].detach()); st["nB"] += 1
                    if a.c_ben > 0:                                     # benign: every intervention costs c_u
                        l = l - a.c_ben * os_["J"] / nB
                if a.bc_w > 0:                                          # keep the annotated action / timing
                    g = expert(d); st_ = states_of(g); ti = torch.arange(T)
                    nll = -lp[ti, torch.tensor([x[0] for x in st_]), torch.tensor([x[1] for x in st_]), torch.tensor(g)].mean()
                    l = l + a.bc_w * nll / len(batch)
            else:                                                       # cgrpo: sampled J and P_alarm gradients
                acts, sts = sample(lp.detach(), a.G, gen=gen)
                lpt = lp[torch.arange(T)[None].expand(a.G, T), sts[..., 0], sts[..., 1], acts].sum(1)
                if d["fraud"]:
                    R = torch.tensor([simulate(x, d["tab"], RW) for x in acts.tolist()], dtype=lp.dtype)
                    st["zeroF"] += float(R.max() == R.min()); st["nF"] += 1; st["J"] += float(o["J"].detach())
                    l = l - ((R - R.mean()) * lpt).sum() / (a.G - 1) / nF
                else:
                    C = (acts != NONE).any(1).to(lp.dtype); st["zeroB"] += float(C.max() == C.min()); st["nB"] += 1
                    l = l + mu * ((C - C.mean()) * lpt).sum() / (a.G - 1) / nB; pa_b += float(C.mean())
                    if a.method == "stipo" and a.c_ben > 0:          # same benign reward as tipo (E[-c_u * #interventions]), sampled
                        Rb = torch.tensor([simulate(x, d["tab"], RW) for x in acts.tolist()], dtype=lp.dtype)
                        l = l - a.c_ben * ((Rb - Rb.mean()) * lpt).sum() / (a.G - 1) / nB
            loss = loss + l
        if F1H:                                                     # batch TI-F1 = 2 E[hits] / (events + E[interventions])
            loss = loss - a.f1_scale * 2 * torch.stack(F1H).sum() / (F1N + torch.stack(F1I).sum())
        if not torch.is_tensor(loss):
            continue
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if a.method in ("tipo", "cgrpo", "stipo", "cgrpo_gr"):
            mu = max(0.0, mu + a.eta * (pa_b / max(nB, 1) - a.delta))      # projected dual ascent, minibatch mean
        st["PA"] += pa_b
        if a.curve:
            CURVE["upd"] += 1
            if CURVE["upd"] % a.curve == 0:
                CURVE["sec"] += time.time() - tu; curve_point(); tu = time.time()
    if a.curve:
        CURVE["sec"] += time.time() - tu
    r = {"epoch": ep, "train_sec": round(time.time() - t1, 1), "mu": round(mu, 4)}
    if st["n"]: r["loss"] = round(st["loss"] / st["n"], 4)
    if st["np"]: r |= {"dpo_loss": round(st["loss"] / st["np"], 4), "pair_acc": round(st["acc"] / st["np"], 4)}
    if st["nF"]: r |= {"J_fraud": round(st["J"] / st["nF"], 4)}
    if st["nB"]: r |= {"P_alarm_benign": round(st["PA"] / max(1, st["nB"]), 4)}
    if a.method in ("tipo", "cgrpo", "stipo", "cgrpo_gr", "grpo", "drgrpo"): r["KL_per_call"] = round(st["KL"] / (2 * len(pairs)), 4)
    if a.method in ("cgrpo", "stipo", "cgrpo_gr", "grpo", "drgrpo"): r |= {"zero_adv_fraud": round(st["zeroF"] / max(1, st["nF"]), 4), "zero_adv_benign": round(st["zeroB"] / max(1, st["nB"]), 4)}
    for v in r.values():
        if isinstance(v, float) and not math.isfinite(v):
            log({"error": "non-finite", "rec": r}); sys.exit(1)
    rec, obj = evaluate(f"epoch {ep}")
    log(r | rec)
    if obj > best[0]:
        best = (obj, ep, {k: v.clone() for k, v in head.state_dict().items()})

# ------------------------------------------------------------------ final: calibrate once, write decisions
head.load_state_dict(best[2]); torch.save(head.state_dict(), os.path.join(a.out, "head.pt"))
finalize(best[1])
