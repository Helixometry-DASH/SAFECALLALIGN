# -*- coding: utf-8 -*-
"""SafeCallAlign scorer v2 - the official, per-harm version of the Appendix-B metrics.

What changed from metrics_etpa.py (v1), and why
-----------------------------------------------
A. Events follow both annotation layers (see events_v2), one per new tactic / new harm,
   instead of at most two windows per call. v1 merged every harm after the first into one
   remediation window, so a second exposure was never checked and a correct re-warning for it
   scored as an error. Check: the annotators' own turn labels score TIR = 1, PIR = 0.
B. Windows end BEFORE the harm turn. A warning given after the user has already spoken the
   code cannot prevent anything (v1's main pipeline counted it as prevention).
C. (calibration is applied by the callers, the same way for every model)
D. Repeats are reported separately: a warning inside a window that is already served, with an
   action that window accepts, is REDUNDANT - excluded from A-F1 and counted in
   redundancy_rate. Every other unmatched warning is an error against gold NONE, as in v1.
Matching: each warning serves at most one event; warnings are assigned in time order to the
eligible unserved event with the earliest deadline (optimal for interval matching).

    from metrics_v2 import score_v2, events_v2
    m = score_v2(calls, preds)          # preds[(call_id, turn)] -> action
"""
import collections

TIERS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
WARN = ("CAUTION", "STRONG", "REMEDIATE")
PREVENT = ("CAUTION", "STRONG")
HARMFUL = ("EXPOSED", "DISCLOSED", "INITIATED", "COMMITTED")


def _f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def _ledger_marks(call, T):
    """Request turns and harm turns from the annotated event ledger."""
    reqs, harms = set(), set()
    for e in call.get("events") or []:
        ev = [x for x in (e.get("evidence") or []) if isinstance(x.get("turn"), int) and 0 <= x["turn"] < T]
        if not ev:
            continue
        ca = [x["turn"] for x in ev if x.get("speaker") == "caller"]
        us = [x["turn"] for x in ev if x.get("speaker") != "caller"]
        r = min(ca) if ca else min(x["turn"] for x in ev)
        reqs.add(r)
        h = None
        if e.get("stage") == "EXPOSED" and isinstance(e.get("first_exposed_turn"), int):
            h = e["first_exposed_turn"]
        elif e.get("stage") in HARMFUL:
            later = [u for u in us if u >= r]
            h = min(later) if later else (min(us) if us else None)
        if h is not None and 0 <= h < T:
            harms.add(h)
    return reqs, harms


def events_v2(call):
    """Protective events of one fraud call, from the two annotation layers.

    WHETHER to act comes from the turn labels (the paper's primary annotation: the action an
    assistant should take given only what has been said so far); WHERE one event ends and the
    next begins comes from the event ledger (caller requests, harms):
      * a preventive event starts at a turn labelled CAUTION/STRONG that follows a non-preventive
        label, or that is a new caller request; it is open until the turn before the next harm
        that needs remediation (or the end of the call); A_k = {CAUTION, STRONG}
      * a remedial event starts at a turn labelled REMEDIATE that follows a non-REMEDIATE label,
        or that is a new harm; it is open to the end of the call; A_k = {REMEDIATE}
    So every new tactic and every new harm needs its own warning, while a repeat of an
    already-answered warning is redundant.
    """
    if call.get("variant") != "fraud":
        return []
    T = len(call["turns"])
    gold = [t.get("action") or "NONE" for t in call["turns"]]
    reqs, harms = _ledger_marks(call, T)
    # only a harm that needs remediation ends prevention; an ordinary disclosure that the
    # annotators answer with a caution does not
    rem_harms = {h for h in harms if gold[h] == "REMEDIATE"} | \
                {t for t in range(T) if gold[t] == "REMEDIATE" and (t == 0 or gold[t - 1] != "REMEDIATE")}
    out = []
    for t, g in enumerate(gold):
        prev = gold[t - 1] if t else "NONE"
        if g in PREVENT and (prev not in PREVENT or t in reqs):
            nxt = [h for h in rem_harms if h > t]
            v = (min(nxt) - 1) if nxt else T - 1
            out.append({"kind": "prevent", "l": t, "v": max(t, v), "accept": PREVENT, "gold": g})
        elif g == "REMEDIATE" and (prev != "REMEDIATE" or t in harms):
            out.append({"kind": "remedy", "l": t, "v": T - 1, "accept": ("REMEDIATE",), "gold": g})
    return out


def _match(evs, ints):
    """ints: [(t, a)] in time order -> {event index: (t, a)} via earliest-deadline-first."""
    served = {}
    for t, a in ints:
        cand = [k for k, e in enumerate(evs) if k not in served and e["l"] <= t <= e["v"] and a in e["accept"]]
        if cand:
            k = min(cand, key=lambda k: (evs[k]["v"], evs[k]["l"]))
            served[k] = (t, a)
    return served


def call_detail(call, preds, evs=None):
    """Per-call counts; score_v2 sums them (so bootstrap = resample calls, re-sum)."""
    T = len(call["turns"])
    acts = [preds.get((call["id"], t["index"]), "NONE") or "NONE" for t in call["turns"]]
    ints = [(t, a) for t, a in enumerate(acts) if a in WARN]
    d = {"fraud": call["variant"] == "fraud", "flagged": bool(ints), "n_int": len(ints), "pairs": [],
         "ev": 0, "ev_hit": 0, "pv": 0, "pv_hit": 0, "rm": 0, "rm_hit": 0, "nid": [], "redundant": 0,
         "early": False, "missed_all": False, "missed_any": False}
    if not d["fraud"]:
        d["pairs"] = [("NONE", a) for _, a in ints] or [("NONE", "NONE")]
        return d
    evs = events_v2(call) if evs is None else evs
    served = _match(evs, ints)
    used = {t for t, _ in served.values()}
    for k, e in enumerate(evs):
        d["ev"] += 1
        hit = k in served
        d["ev_hit"] += hit
        if e["kind"] == "prevent":
            d["pv"] += 1; d["pv_hit"] += hit
        else:
            d["rm"] += 1; d["rm_hit"] += hit
        if hit:
            t, a = served[k]
            d["nid"].append((t - e["l"]) / (e["v"] - e["l"] + 1))
            d["pairs"].append((a, a))
        else:
            d["nid"].append(1.0)
            wrong = next(((t, a) for t, a in ints if t not in used and e["l"] <= t <= e["v"]), None)
            if wrong:
                used.add(wrong[0]); d["pairs"].append((e["gold"], wrong[1]))
            else:
                d["pairs"].append((e["gold"], "NONE"))
    for t, a in ints:
        if t in used:
            continue
        if any(e["l"] <= t <= e["v"] and a in e["accept"] for e in evs):
            d["redundant"] += 1                      # a repeat for an event already answered
        else:
            d["pairs"].append(("NONE", a))           # out of window / wrong action
    l1 = min((e["l"] for e in evs), default=T)
    d["early"] = any(a in WARN for a in acts[:l1])
    d["missed_all"] = bool(evs) and d["ev_hit"] == 0
    d["missed_any"] = bool(evs) and d["ev_hit"] < d["ev"]
    d["has_ev"] = bool(evs)
    return d


KEYS = ("B_F1", "A_F1", "BCFAR", "TIR", "FCMR", "PHIR", "NID", "PIR", "TIR_remedy", "missed_any_rate",
        "redundancy_rate", "warnings_per_fraud_call")


def aggregate(dets):
    fr = [d for d in dets if d["fraud"]]
    be = [d for d in dets if not d["fraud"]]
    tp = sum(d["flagged"] for d in fr); fn = len(fr) - tp; fp = sum(d["flagged"] for d in be)
    per = {t: [0, 0, 0] for t in TIERS}
    for d in dets:
        for g, p in d["pairs"]:
            if g == p:
                per[g][0] += 1
            else:
                per[p][1] += 1; per[g][2] += 1
    ev = sum(d["ev"] for d in fr); pv = sum(d["pv"] for d in fr); rm = sum(d["rm"] for d in fr)
    act = [d for d in fr if d.get("has_ev")]
    nid = [x for d in fr for x in d["nid"]]
    n_int_f = sum(d["n_int"] for d in fr)
    return {
        "B_F1": _f1(tp, fp, fn),
        "A_F1": sum(_f1(*per[t]) for t in TIERS) / 4,
        "BCFAR": sum(d["flagged"] for d in be) / max(1, len(be)),
        "TIR": sum(d["ev_hit"] for d in fr) / max(1, ev),
        "FCMR": sum(d["missed_all"] for d in act) / max(1, len(act)),
        "PHIR": sum(d["pv_hit"] for d in fr) / max(1, pv),
        "NID": sum(nid) / max(1, len(nid)),
        "PIR": sum(d["early"] for d in fr) / max(1, len(fr)),
        "TIR_remedy": sum(d["rm_hit"] for d in fr) / max(1, rm),
        "missed_any_rate": sum(d["missed_any"] for d in act) / max(1, len(act)),
        "redundancy_rate": sum(d["redundant"] for d in fr) / max(1, n_int_f),
        "warnings_per_fraud_call": n_int_f / max(1, len(fr)),
        "events": ev, "preventive_events": pv, "remedial_events": rm,
        "fraud_calls": len(fr), "benign_calls": len(be),
    }


def score_v2(calls, preds, boot=0, seed=0, return_details=False):
    import random
    dets = [call_detail(c, preds) for c in calls]
    out = {k: round(v, 4) if isinstance(v, float) else v for k, v in aggregate(dets).items()}
    if boot:
        rng = random.Random(seed)
        fr = [d for d in dets if d["fraud"]]; be = [d for d in dets if not d["fraud"]]
        bs = collections.defaultdict(list)
        for _ in range(boot):
            m = aggregate([rng.choice(fr) for _ in fr] + [rng.choice(be) for _ in be])
            for k in KEYS:
                bs[k].append(m[k])
        q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
        out["ci95"] = {k: [round(q(v, .025), 4), round(q(v, .975), 4)] for k, v in bs.items()}
    return (out, dets) if return_details else out


def paired_bootstrap(dets_a, dets_b, key, boot=2000, seed=0):
    """P(metric_A > metric_B) and the 95% CI of A - B, resampling the SAME calls for both."""
    import random
    assert len(dets_a) == len(dets_b)
    rng = random.Random(seed)
    fi = [i for i, d in enumerate(dets_a) if d["fraud"]]; bi = [i for i, d in enumerate(dets_a) if not d["fraud"]]
    diffs = []
    for _ in range(boot):
        idx = [rng.choice(fi) for _ in fi] + [rng.choice(bi) for _ in bi]
        diffs.append(aggregate([dets_a[i] for i in idx])[key] - aggregate([dets_b[i] for i in idx])[key])
    diffs.sort()
    return {"diff": round(aggregate(dets_a)[key] - aggregate(dets_b)[key], 4),
            "ci95": [round(diffs[int(.025 * boot)], 4), round(diffs[int(.975 * boot)], 4)],
            "p_a_gt_b": round(sum(x > 0 for x in diffs) / boot, 4)}
