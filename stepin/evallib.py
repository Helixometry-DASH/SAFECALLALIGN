# -*- coding: utf-8 -*-
"""Deployed STEP-IN policy, conformal calibration, threshold tuning and metrics
(shared by evaluate.py and the in-training Dev-select curves of Exp. 2)."""
import math, random
import numpy as np
import torch
from common import NONE, NEXT_STATE, ACTIONS, reward_tables, traj_return, lattice
from metrics_etpa import score


NEVER = 1e9          # threshold that is never exceeded (log-odds scale)


def lodds(lp_ts):
    """log-odds of intervening, log[(1 - pi(NONE)) / pi(NONE)] for one (t, s) row of log-probs.

    Thresholds live on this scale, not on 1 - pi(NONE): DPO-trained heads saturate, and in
    floating point 1 - pi(NONE) then rounds to exactly 0 or 1 for most calls, which made
    the conformal threshold degenerate (tau_s0 = 0.0 / 1.0) and the ranking meaningless.
    The log-odds is the same ordering (so the same conformal guarantee) without rounding."""
    m = float(np.max(lp_ts[1:]))
    return m + math.log(float(np.sum(np.exp(lp_ts[1:] - m)))) - float(lp_ts[NONE])


def deploy(lp, tau):
    """tau: per-state thresholds on the log-odds scale (see lodds)."""
    s, acts = 0, []
    for t in range(lp.shape[0]):
        if lodds(lp[t, s]) > tau[s]:
            a_ = int(np.argmax(lp[t, s, 1:])) + 1
            s = NEXT_STATE[a_]
        else:
            a_ = NONE
        acts.append(a_)
    return acts


def argmax_policy(lp):
    s, acts = 0, []
    for t in range(lp.shape[0]):
        a_ = int(np.argmax(lp[t, s]))
        if a_ != NONE:
            s = NEXT_STATE[a_]
        acts.append(a_)
    return acts


def conformal_tau0(calls, lp, eps, strict=True):
    Ms = sorted(call_score(lp[c["id"]]) for c in calls)
    n = len(Ms)
    k = min(math.ceil((n + 1) * (1 - eps)), n)
    assert not strict or (n + 1) * (1 - eps) <= n, "n >= 1/eps - 1 needed"
    return Ms[k - 1], {"n": n, "k": k}


def tune_others(calls, lp, tau0):
    grid = [math.log(p / (1 - p)) for p in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)] + [NEVER]
    tb = {c["id"]: reward_tables(c) for c in calls}
    def total(tau):
        return sum(traj_return(deploy(lp[c["id"]], tau), c, tables=tb[c["id"]]) for c in calls)
    tau = [tau0] + [math.log(0.9 / 0.1)] * 3
    best = total(tau)
    for _ in range(3):
        for i in (1, 2, 3):
            for v in grid:
                cand = tau[:]; cand[i] = v
                r = total(cand)
                if r > best + 1e-9:
                    best, tau = r, cand
    return tau, best / max(1, len(calls))


def preds_of(calls, lp, fn):
    P = {}
    for c in calls:
        for t, a_ in zip(c["turns"], fn(lp[c["id"]])):
            P[(c["id"], t["index"])] = ACTIONS[a_]
    return P


def epr(calls, lp):
    J = ev = 0.0
    for c in calls:
        if c["variant"] != "fraud" or not c["_win"]:
            continue
        o = lattice(torch.tensor(lp[c["id"]]), c)
        J += float(o["J"]); ev += len(c["_win"])
    return J / max(ev, 1)


KEYS = ("B_F1", "A_F1", "BCFAR", "TIR", "FCMR", "PHIR", "NID", "PIR")


def report(calls, preds, lp, boot):
    m = score(calls, preds, closed_window=False)
    res = {k: m[k] for k in KEYS}
    res["EPR"] = round(epr(calls, lp), 4)
    res["n_events"] = m["events"]
    if boot:
        rng = random.Random(0)
        fr = [c for c in calls if c["variant"] == "fraud"]
        be = [c for c in calls if c["variant"] == "benign"]
        bs = {k: [] for k in KEYS}
        for _ in range(boot):
            smp = [rng.choice(fr) for _ in fr] + [rng.choice(be) for _ in be]
            # duplicate calls need distinct ids for the scorer
            cc, pp = [], {}
            for j, c in enumerate(smp):
                d = dict(c, id=f"{c['id']}#{j}")
                cc.append(d)
                for t in c["turns"]:
                    pp[(d["id"], t["index"])] = preds[(c["id"], t["index"])]
            mm = score(cc, pp, closed_window=False)
            for k in KEYS:
                if mm[k] is not None:
                    bs[k].append(mm[k])
        res["ci95"] = {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
                       for k, v in bs.items() if v}
    return res




def call_score(lp):
    """M(X) = max_t log-odds of intervening in s0 (monotone in max_t [1 - pi(NONE | z_t, s0)]):
    a benign call alarms iff M(X) > tau_s0."""
    return max(lodds(lp[t, 0]) for t in range(lp.shape[0]))


def tradeoff(test, lp, tau, max_bcfar=0.20):
    """Fig. 4: sweep tau_s0 on the test set (other thresholds fixed) -> (BCFAR, TIR, ...)."""
    ben = sorted(call_score(lp[c["id"]]) for c in test if c["variant"] == "benign")
    nb = len(ben)
    cands = sorted({NEVER} | {ben[nb - 1 - k] for k in range(0, int(max_bcfar * nb) + 2) if nb - 1 - k >= 0})
    pts = []
    for t0 in cands:
        P = preds_of(test, lp, lambda x: deploy(x, [t0] + list(tau[1:])))
        m = score(test, P, closed_window=False)
        pts.append({"tau_s0": t0, **{k: m[k] for k in ("BCFAR", "TIR", "NID", "PIR", "PHIR", "A_F1", "B_F1")}})
    return sorted(pts, key=lambda r: r["BCFAR"])


def calib_validity(calib, test, lp_cal, lp_test, eps_grid=(0.01, 0.02, 0.05, 0.10, 0.15, 0.20),
                   reps=2000, n_cal=100, seed=0):
    """Theorem 2 check: pool the benign calls of calib + test, resample n_cal calibration
    calls, set tau by the conformal rule, record the realised BCFAR on the remaining calls."""
    S = [call_score(lp_cal[c["id"]]) for c in calib] + \
        [call_score(lp_test[c["id"]]) for c in test if c["variant"] == "benign"]
    S = np.asarray(S)
    n_cal = min(n_cal, len(S) // 2)          # smoke tests only; the real pool is 100 + 327
    rng = np.random.default_rng(seed)
    out = []
    for eps in eps_grid:
        k = math.ceil((n_cal + 1) * (1 - eps))
        if k > n_cal:
            continue
        real = []
        for _ in range(reps):
            idx = rng.permutation(len(S))
            cal, te = np.sort(S[idx[:n_cal]]), S[idx[n_cal:]]
            real.append(float(np.mean(te > cal[k - 1])))
        out.append({"eps": eps, "mean": float(np.mean(real)), "p05": float(np.percentile(real, 5)),
                    "p95": float(np.percentile(real, 95)), "share_above_eps": float(np.mean(np.array(real) > eps))})
    return {"pool": len(S), "n_cal": n_cal, "reps": reps, "points": out}
