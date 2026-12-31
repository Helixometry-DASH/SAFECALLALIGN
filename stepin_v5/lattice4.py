# -*- coding: utf-8 -*-
"""TIPO v4 (copy of stepin_v3/lattice2.py + severity factor xi) - the exact intervention lattice for per-event (overlapping) protective events.

Events are those of the official scorer (scripts/metrics_v2.events_v2): one per new request
or new harm; windows may overlap. The reward mirrors the scorer exactly:
  * an intervention is credited to the eligible unserved OPEN event with the earliest
    deadline (the scorer's matching), earning omega_k(t) = exp(-gamma (t - l_k) / (v_k - l_k + 1))
  * an acceptable action for an already-served open event (a repeat)        -> -c_u
  * an action no open event accepts while some event is open (wrong type)   -> -c_type
  * an intervention while no event is open (premature / out of window)      -> -c_u
  * an event that closes unserved                                           -> -c_miss
Policy state: s = last intervention (none/C/W/R) and tb = turns since the last warning
(0, 1, 2, 3+). Lattice cell: (s, tb, m) where m is the served-mask over event SLOTS: events are
packed into slots so that events open at the same time never share one (interval colouring),
so the mask never needs remapping. Cost O(T * 16 * 2^S * |A|), S = max simultaneously open
events (<= 8 in the English data). Exactness is checked against brute force in test_lattice2.py.
"""
import math
import numpy as np

NONE, CAU, STR, REM = 0, 1, 2, 3
A2I = {"NONE": 0, "CAUTION": 1, "STRONG": 2, "REMEDIATE": 3}
import os
TB = int(os.environ.get("STEPIN_TB", "4"))  # turns-since-last-warning buckets 0..L-1, L+ (cap L = TB-1; default 4 = 0,1,2,3+)
REWARD = dict(c_u=0.5, c_miss=1.0, c_type=1.0, gamma=1.0)


def slot_events(evs):
    """Assign each event a slot; events open at the same time get different slots."""
    ends = []                             # slot -> last turn its current event occupies
    out = []
    for e in sorted(evs, key=lambda e: (e["l"], e["v"])):
        s = next((i for i, v in enumerate(ends) if v < e["l"]), None)
        if s is None:
            s = len(ends); ends.append(-1)
        ends[s] = e["v"]
        out.append(dict(e, slot=s, acc=tuple(A2I[a] for a in e["accept"])))
    return out, len(ends)


def build(call, evs, T, rw=REWARD, crit=None):
    """Per-turn tables: next-mask index and reward for every (mask, action); closing bits."""
    sev, S = slot_events(evs)
    M = 1 << S
    nxt = np.zeros((T, M, 4), np.int64)
    rew = np.zeros((T, M, 4), np.float64)
    close = [[] for _ in range(T)]       # slots whose event closes at the end of turn t
    rep = np.zeros((T, M, 4), bool)      # (t, m, a) is a repeat for an already-answered event
    for e in sev:
        close[e["v"]].append(e["slot"])
    for t in range(T):
        openev = [e for e in sev if e["l"] <= t <= e["v"]]
        for m in range(M):
            nxt[t, m, NONE] = m
            for a in (CAU, STR, REM):
                elig = [e for e in openev if not (m >> e["slot"]) & 1 and a in e["acc"]]
                if elig:
                    k = min(elig, key=lambda e: (e["v"], e["l"]))
                    om = math.exp(-rw["gamma"] * (t - k["l"]) / (k["v"] - k["l"] + 1))
                    # severity factor: full credit for the annotated severity, xi for another acceptable one
                    rew[t, m, a] = om * (1.0 if A2I.get(k.get("gold"), a) == a else rw.get("xi", 1.0))
                    nxt[t, m, a] = m | (1 << k["slot"])
                else:
                    nxt[t, m, a] = m
                    if any(a in e["acc"] for e in openev):
                        rew[t, m, a] = -rw.get("c_rep", rw["c_u"])   # repeat for an answered event
                        rep[t, m, a] = True
                    elif openev:
                        rew[t, m, a] = -rw["c_type"]       # wrong action type
                    else:
                        rew[t, m, a] = -rw["c_u"]          # no event open
    if rw.get("c_esc") is not None or crit:
        # state-dependent reward (T, s, M, a); s = the last intervention (0 = none yet)
        r4 = np.repeat(rew[:, None], 4, axis=1)
        if rw.get("c_esc") is not None:      # ESCALATION is never a repeat: a stronger action than the last one earns c_esc
            for s_ in range(4):
                for a in (CAU, STR, REM):
                    if a > s_:
                        r4[:, s_, :, a] = np.where(rep[:, :, a], rw["c_esc"], r4[:, s_, :, a])
        for t, c in (crit or {}).items():    # annotated critical moment: the preferred warning earns >= c_crit
            if 0 <= t < T and c != NONE:
                r4[t, :, :, c] = np.maximum(r4[t, :, :, c], rw.get("c_crit", 1.0))
        rew = r4
    return {"nxt": nxt, "rew": rew, "close": close, "S": S, "M": M, "T": T}


def lattice(logp, tab, logp_ref=None, rw=REWARD, return_occ=False):
    """Exact expected reward J, P_miss, P_alarm and KL_traj (torch, differentiable).

    logp: (T, 4 s, TB tb, 4 a) log pi(a | z_t, s, tb).  logp_ref: (T, 4) state-free reference."""
    import torch
    T, M = tab["T"], tab["M"]
    dev, dt = logp.device, logp.dtype
    p = logp.exp()
    alpha = torch.zeros(4, TB, M, dtype=dt, device=dev)
    alpha[0, TB - 1, 0] = 1.0                       # no warning yet, "long ago"
    nxt = torch.as_tensor(tab["nxt"], device=dev)
    rew = torch.as_tensor(tab["rew"], dtype=dt, device=dev)
    J = logp.new_zeros(()); KL = logp.new_zeros(()); pmiss = logp.new_zeros(()); nint = logp.new_zeros(())   # nint: E[#interventions]
    tb_none = torch.tensor([min(b + 1, TB - 1) for b in range(TB)], device=dev)
    occ = []                                         # return_occ: pre-action state occupancy (s, tb) per turn
    for t in range(T):
        pt = p[t]                                    # (s, tb, a)
        if return_occ:
            occ.append(alpha.sum(-1))
        rt_ = rew[t][:, None] if rew.dim() == 4 else rew[t][None, None]   # (s, 1, M, a) or (1, 1, M, a)
        J = J + (alpha[:, :, :, None] * pt[:, :, None, :] * rt_).sum()
        nint = nint + (alpha.sum(-1) * (1.0 - pt[:, :, NONE])).sum()
        if logp_ref is not None:
            ab = alpha.sum(-1)                       # (s, tb)
            rt = logp_ref[t] if logp_ref.dim() == 4 else logp_ref[t][None, None]   # state-aware or state-free ref
            KL = KL + (ab * (pt * (logp[t] - rt)).sum(-1)).sum()
        new = torch.zeros_like(alpha)
        # NONE: s unchanged, tb -> tb+1, mask unchanged
        stay = alpha * pt[:, :, NONE][:, :, None]
        new = new.index_add(1, tb_none, stay)
        # a in {C, S, R}: s -> a, tb -> 0, mask -> nxt[t, m, a]
        for a in (CAU, STR, REM):
            mass = (alpha * pt[:, :, a][:, :, None]).sum((0, 1))        # (M,)
            moved = torch.zeros(M, dtype=dt, device=dev).index_add(0, nxt[t, :, a], mass)
            new[a, 0] = new[a, 0] + moved
        alpha = new
        for sl in tab["close"][t]:                   # events ending this turn
            bit = 1 << sl
            idx = torch.arange(M, device=dev)
            unserved = (idx & bit) == 0
            pmiss = pmiss + alpha[:, :, unserved].sum()
            # free the slot: clear its bit so the next event in this slot starts unserved
            cleared = torch.zeros_like(alpha).index_add(2, idx & ~bit, alpha)
            alpha = cleared
    J = J - rw["c_miss"] * pmiss
    p_alarm = 1.0 - torch.exp(logp[:, 0, TB - 1, NONE].sum())
    n_ev = float(sum(len(c) for c in tab["close"]))
    # E_hit = expected served events (= n_ev - E[missed]); with E_int this gives the scorer's TI-F1 counts exactly
    out = {"J": J, "P_miss": pmiss, "P_alarm": p_alarm, "KL": KL, "E_int": nint, "E_hit": n_ev - pmiss, "n_ev": n_ev}
    if return_occ:
        out["occ"] = torch.stack(occ)               # (T, 4, TB), sums to 1 per turn
    return out


def simulate(acts, tab, rw=REWARD):
    """Reward of one deterministic action sequence (same rules as the lattice)."""
    m, tot, missed, s_ = 0, 0.0, 0, 0
    for t, a in enumerate(acts):
        tot += tab["rew"][t, s_, m, a] if tab["rew"].ndim == 4 else tab["rew"][t, m, a]
        s_ = a if a != NONE else s_
        m = int(tab["nxt"][t, m, a])
        for sl in tab["close"][t]:
            if not (m >> sl) & 1:
                missed += 1
            m &= ~(1 << sl)
    return tot - rw["c_miss"] * missed


def states_of(acts):
    """Policy state (s, tb) before each turn for an action sequence."""
    s, tb, out = 0, TB - 1, []
    for a in acts:
        out.append((s, tb))
        if a == NONE:
            tb = min(tb + 1, TB - 1)
        else:
            s, tb = a, 0
    return out


def sample(logp, G, gen=None):
    """G trajectories from the policy; returns actions (G, T) and states (G, T, 2)."""
    import torch
    T = logp.shape[0]
    P = logp.detach().exp()
    acts = torch.zeros(G, T, dtype=torch.long); st = torch.zeros(G, T, 2, dtype=torch.long)
    s = torch.zeros(G, dtype=torch.long); tb = torch.full((G,), TB - 1, dtype=torch.long)
    for t in range(T):
        st[:, t, 0], st[:, t, 1] = s, tb
        a = torch.multinomial(P[t, s, tb], 1, generator=gen).squeeze(1)
        acts[:, t] = a
        warn = a != NONE
        s = torch.where(warn, a, s)
        tb = torch.where(warn, torch.zeros_like(tb), torch.clamp(tb + 1, max=TB - 1))
    return acts, st
