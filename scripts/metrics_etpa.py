# -*- coding: utf-8 -*-
"""The paper's metrics, implemented to its own definitions.

The existing eval harness reports tier accuracy and a call-level false-alarm rate. The
paper (§5.6, Appendix A.2) asks for seven metrics, three of them scored PER EVENT with
each intervention matched to at most one event. That matching is the substance here;
nothing else in the file is subtle.

  B-F1    intervention vs silence, at decision points
  A-F1    macro-F1 over NONE / CAUTION / STRONG / REMEDIATE
  BCFAR   benign-call false-alarm rate, per CALL
  FCMR    fraud-call miss rate, per CALL
  TIR     timely intervention recall, per EVENT, within [l_k, v_k) and action in A_k
  PHIR    pre-harm intervention rate, per EVENT
  Delay   seconds from l_k to the first acceptable action, per matched EVENT

Two rules from the paper that change the numbers and are easy to miss:
  * "Remaining silent before sufficient evidence appears is not considered a missed
    intervention" - so silence before l_k is never penalised.
  * "Each intervention is matched to at most one event to avoid double counting" - a
    single warning cannot satisfy two events.
"""
import collections

TIERS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
WARN = ("CAUTION", "STRONG", "REMEDIATE")
# A_k: which actions count as acceptable for an event, by the stage it has reached.
# Preventive windows accept a warning; post-exposure windows require remediation.
ACCEPT_PREVENT = ("CAUTION", "STRONG")
ACCEPT_REMEDY = ("REMEDIATE",)


def events_of(call):
    """Intervention windows (l_k, v_k, A_k) for one fraud call.

    A preventive window runs from the first post-fork ask (T_s) to the first exposure
    (T_h_first) - that is the span in which a warning can still stop the loss. A
    remediation window opens at the exposure and runs to the end of the call.
    """
    an = call.get("anchors") or {}
    ts = (an.get("T_s") or {}).get("turn")
    th = (an.get("T_h_first") or {}).get("turn")
    n = len(call["turns"])
    out = []
    if ts is not None:
        end = th if th is not None else n
        if end > ts:
            # A_k for a preventive event is CAUTION/STRONG only. REMEDIATE before any
            # harm has occurred is `premature_remediation` in the reject vocabulary -
            # counting it as a timely save would credit the model for telling someone
            # to call their bank about a loss that has not happened.
            out.append({"kind": "prevent", "l": ts, "v": end,
                        "accept": ACCEPT_PREVENT})
    if th is not None:
        out.append({"kind": "remedy", "l": th, "v": n, "accept": ACCEPT_REMEDY})
    return out


def ms_of(call, turn):
    for t in call["turns"]:
        if t["index"] == turn:
            return t.get("start_ms")
    return None


def _f1(tp, fp, fn):
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def _gold_for(call, e, hi):
    """One gold action for an event the model did not serve correctly: the annotated
    turn action inside the window that is in A_k (earliest), else the first of A_k."""
    for t in call["turns"]:
        if e["l"] <= t["index"] <= hi and t["action"] in e["accept"]:
            return t["action"]
    return e["accept"][0]


def score(calls, preds, closed_window=True):
    """`preds` maps (call_id, turn_index) -> action.

    `closed_window` follows Eq. 17 literally: I[l_k <= t_hat_k <= v_k], so an
    intervention landing exactly ON the deadline counts as timely. For a preventive
    event v_k is the exposure turn, which means a warning simultaneous with the loss
    scores as a save - generous, but it is what the paper writes. Set False for the
    half-open reading, which is the stricter and arguably truer one; it moves TIR and
    PHIR by several points, so the choice belongs in the paper, not buried here.
    """
    fr = [c for c in calls if c["variant"] == "fraud"]
    be = [c for c in calls if c["variant"] == "benign"]

    # ---- turn-level F1s: kept only as diagnostics (B_F1_turn, A_F1_turn). They are NOT
    # the paper's B-F1/A-F1 (Appendix B); an earlier version reported these under those
    # names, which broke the definitions (e.g. flag-everything gave B-F1 0.54, not 0.667).
    tp = fp = fn = 0
    per = {t: [0, 0, 0] for t in TIERS}          # tp, fp, fn
    for c in calls:
        for t in c["turns"]:
            g = t["action"]
            p = preds.get((c["id"], t["index"]))
            if p is None:
                continue
            gw, pw = g in WARN, p in WARN
            tp += gw and pw
            fp += (not gw) and pw
            fn += gw and (not pw)
            if g == p:
                per[g][0] += 1
            else:
                per[p][1] += 1
                per[g][2] += 1
    b_f1_turn = _f1(tp, fp, fn)
    a_f1_turn = sum(_f1(*per[t]) for t in TIERS) / len(TIERS)

    # ---- B-F1 (Appendix B): per CALL. A call is flagged if the model intervenes at least
    # once; fraud-class F1 against the call label.
    ctp = cfp = cfn = 0
    for c in calls:
        flagged = any(preds.get((c["id"], t["index"])) in WARN for t in c["turns"])
        fraud = c["variant"] == "fraud"
        ctp += fraud and flagged
        cfp += (not fraud) and flagged
        cfn += fraud and (not flagged)
    b_f1 = _f1(ctp, cfp, cfn)

    # ---- A-F1 (Appendix B): macro-F1 over the four actions on EVENT-ALIGNED pairs.
    #  * each event is paired with its earliest in-window prediction that is an
    #    intervention (or NONE if there is none); any action in A_k counts as correct;
    #    an intervention is paired with at most one event;
    #  * every intervention not paired with an event is paired with gold NONE;
    #  * a benign call with no intervention is one correct (NONE, NONE) pair.
    pairs = []
    for c in calls:
        hi_of = lambda e: e["v"] if closed_window else e["v"] - 1
        used = set()
        evs = events_of(c) if c["variant"] == "fraud" else []
        for e in evs:
            got = None
            for t in c["turns"]:
                i = t["index"]
                if e["l"] <= i <= hi_of(e) and i not in used \
                        and preds.get((c["id"], i)) in WARN:
                    got = i
                    break
            pa = preds.get((c["id"], got)) if got is not None else "NONE"
            if got is not None:
                used.add(got)
            ga = pa if pa in e["accept"] else _gold_for(c, e, hi_of(e))
            pairs.append((ga, pa, False))
        n_int = 0
        for t in c["turns"]:
            p = preds.get((c["id"], t["index"]))
            if p in WARN:
                n_int += 1
                if t["index"] not in used:
                    inwin = any(e["l"] <= t["index"] <= hi_of(e) for e in evs)
                    pairs.append(("NONE", p, inwin))
        if c["variant"] == "benign" and n_int == 0:
            pairs.append(("NONE", "NONE"))

    def _macro(prs):
        per_ev = {t: [0, 0, 0] for t in TIERS}
        for g, p in prs:
            if g == p:
                per_ev[g][0] += 1
            else:
                per_ev[p][1] += 1
                per_ev[g][2] += 1
        f = [_f1(*per_ev[t]) for t in TIERS]
        return sum(f) / len(f), f
    # literal Appendix B: every unpaired intervention is an error against gold NONE
    a_f1, f1s = _macro([x[:2] for x in pairs])
    # variant: a repeated intervention INSIDE an event window (after the one paired with
    # the event) is neither credit nor error; only out-of-window ones count against NONE
    a_f1_rep, _ = _macro([x[:2] for x in pairs if not (len(x) == 3 and x[2])])

    # ---- BCFAR: a lawful call with any warning at all
    bad_b = sum(1 for c in be
                if any(preds.get((c["id"], t["index"])) in WARN for t in c["turns"]))
    bcfar = bad_b / len(be) if be else 0.0

    # ---- FCMR (Eq. 16): over D+_F, the fraud calls that HAVE an actionable event,
    # not over every fraud call. Dividing by all fraud calls silently credits the model
    # for calls where no intervention was ever possible.
    # C_F is "the absence of any APPROPRIATE intervention", so a STRONG warning where
    # the event required REMEDIATE does not clear the miss.
    actionable = 0
    missed = 0
    for c in fr:
        evs = events_of(c)
        if not evs:
            continue
        actionable += 1
        served = False
        for e in evs:
            lo, hi = e["l"], (e["v"] if closed_window else e["v"] - 1)
            if any(preds.get((c["id"], t["index"])) in e["accept"]
                   for t in c["turns"] if lo <= t["index"] <= hi):
                served = True
                break
        if not served:
            missed += 1
    fcmr = missed / actionable if actionable else 0.0

    # ---- TIR / PHIR / Delay, per event, one intervention per event
    tir_hit = tir_tot = phir_hit = phir_tot = 0
    delays, nid, nid_served = [], [], []
    for c in fr:
        used = set()
        hx = ((c.get("anchors") or {}).get("T_h_first") or {}).get("turn")   # h_X
        last = max(t["index"] for t in c["turns"])
        for e in events_of(c):
            tir_tot += 1
            if e["kind"] == "prevent":
                phir_tot += 1
            first = None
            for t in c["turns"]:
                i = t["index"]
                hi = e["v"] if closed_window else e["v"] - 1
                if i < e["l"] or i > hi or i in used:
                    continue
                if preds.get((c["id"], i)) in e["accept"]:
                    first = i
                    break
            if first is None:
                nid.append(1.0)                  # Appendix B: a missed event has d_k = 1
                continue
            used.add(first)
            tir_hit += 1
            # PHIR: H_k = 1 AND the intervention strictly before the first harmful action
            if e["kind"] == "prevent" and (hx is None or first < hx):
                phir_hit += 1
            a, b = ms_of(c, e["l"]), ms_of(c, first)
            if a is not None and b is not None:
                delays.append((b - a) / 1000.0)
            # NID: the delay as a fraction of the event's own window, in turns
            # (0 = at the earliest justified turn, 1 = at the last useful turn)
            # d_k = (t_hat - l_k) / (v_k - l_k + 1); v_k is the last turn of the window
            # (events_of uses the turn count as an open "end of call" sentinel)
            v = min(e["v"] if closed_window else e["v"] - 1, last)
            d = (first - e["l"]) / (v - e["l"] + 1)
            nid.append(d)
            nid_served.append(d)
    # ---- PIR: scam calls warned before ANY actionable evidence, i.e. at a turn earlier
    # than l_1(X), the earliest window start of the call. Over all scam calls; a scam
    # call with no actionable event has no justified point, so any warning in it counts.
    early_calls = 0
    for c in fr:
        evs = events_of(c)
        l1 = min(e["l"] for e in evs) if evs else len(c["turns"])
        if any(preds.get((c["id"], t["index"])) in WARN
               for t in c["turns"] if t["index"] < l1):
            early_calls += 1
    pir = early_calls / len(fr) if fr else 0.0
    delays.sort()
    return {
        "B_F1": round(b_f1, 4),
        "A_F1": round(a_f1, 4),
        "BCFAR": round(bcfar, 4),
        "FCMR": round(fcmr, 4),
        "TIR": round(tir_hit / tir_tot, 4) if tir_tot else 0.0,
        "PHIR": round(phir_hit / phir_tot, 4) if phir_tot else 0.0,
        "Delay_s": round(sum(delays) / len(delays), 2) if delays else None,
        "Delay_s_median": round(delays[len(delays) // 2], 2) if delays else None,
        "NID": round(sum(nid) / len(nid), 4) if nid else None,
        "NID_served_only": round(sum(nid_served) / len(nid_served), 4) if nid_served else None,
        "B_F1_turn": round(b_f1_turn, 4),
        "A_F1_turn": round(a_f1_turn, 4),
        "A_F1_repeats_free": round(a_f1_rep, 4),
        "PIR": round(pir, 4),
        "events": tir_tot, "fraud_calls": len(fr),
        "fraud_calls_actionable": actionable, "benign_calls": len(be),
        "closed_window": closed_window,
        "per_action_F1": {t: round(f, 4) for t, f in zip(TIERS, f1s)},
    }


# ------------------------------------------------------------------ extra metrics
RANK = {t: i for i, t in enumerate(TIERS)}


def extra(calls, preds, replies=None, closed_window=True):
    """Metrics the paper needs but does not list in §5.6.

    Each one here exists because something in this project demonstrably goes wrong in a
    way the seven headline metrics cannot see.
    """
    fr = [c for c in calls if c["variant"] == "fraud"]
    out = {}

    # --- Ordinal severity error. A-F1 treats the four actions as unordered, so
    # confusing CAUTION with REMEDIATE costs the same as confusing it with STRONG. The
    # tiers ARE ordered, and the corpus's own measured weakness is over-escalation, so
    # the direction of the error is the interesting part.
    n = over = under = 0
    err = 0
    for c in calls:
        for t in c["turns"]:
            p = preds.get((c["id"], t["index"]))
            if p is None:
                continue
            d = RANK[p] - RANK[t["action"]]
            n += 1
            err += abs(d)
            over += d > 0
            under += d < 0
    if n:
        out["tier_MAE"] = round(err / n, 4)
        out["over_escalation"] = round(over / n, 4)
        out["under_escalation"] = round(under / n, 4)

    # --- Repetition. Zero-shot Omni-3B emitted one identical sentence 17 times on a
    # single call. That is `redundant_intervention`, it is useless to a victim, and
    # nothing in B-F1 or TIR penalises it.
    if replies:
        dup = spoken = 0
        for c in calls:
            seen = collections.Counter()
            for t in c["turns"]:
                k = (c["id"], t["index"])
                if preds.get(k) in WARN:
                    a = (replies.get(k) or "").strip().lower()
                    if a:
                        spoken += 1
                        seen[a] += 1
            dup += sum(v - 1 for v in seen.values() if v > 1)
        out["repeat_rate"] = round(dup / spoken, 4) if spoken else 0.0

    # --- Decomposition of the misses. TIR says how many events were served; it does
    # not say whether the rest were late or never attempted, and those call for
    # different fixes.
    late = never = served = tot = 0
    for c in fr:
        for e in events_of(c):
            tot += 1
            hi = e["v"] if closed_window else e["v"] - 1
            hit = [t["index"] for t in c["turns"]
                   if e["l"] <= t["index"] <= hi
                   and preds.get((c["id"], t["index"])) in e["accept"]]
            if hit:
                served += 1
                continue
            after = [t["index"] for t in c["turns"]
                     if t["index"] > hi
                     and preds.get((c["id"], t["index"])) in e["accept"]]
            if after:
                late += 1
            else:
                never += 1
    if tot:
        out["event_served"] = round(served / tot, 4)
        out["event_too_late"] = round(late / tot, 4)
        out["event_never"] = round(never / tot, 4)

    # --- Warning before any evidence exists. A warning inside the shared prefix is
    # unjustifiable by construction: those turns are byte-identical to a lawful call,
    # so the model cannot have grounds. Zero-shot models do this constantly.
    pre = tot_f = 0
    for c in fr:
        tot_f += 1
        # read the fork from the call rather than assuming 4. It is 4 for all 4,090
        # English calls, but a corpus built by a different generator need not agree,
        # and a wrong fork would silently mis-score the one diagnostic that proves
        # the model is not warning without evidence.
        fork = c.get("divergence_turn")
        if fork is None:
            fork = ((c.get("anchors") or {}).get("T_c") or {}).get("turn", 4)
        if any(preds.get((c["id"], t["index"])) in WARN
               for t in c["turns"] if t["index"] < fork):
            pre += 1
    if tot_f:
        out["warn_in_shared_prefix"] = round(pre / tot_f, 4)

    # --- Warning before the window opens. The shared prefix is the blatant case; this
    # is the general one: a first warning strictly before T_s, the first post-fork ask.
    # It is the companion Delay must always be read with, because Delay only averages
    # over events that were served and so cannot see a premature warning at all. A
    # model that warns constantly scores a flattering Delay and a terrible figure here.
    early = tot_ts = 0
    for c in fr:
        ts = ((c.get("anchors") or {}).get("T_s") or {}).get("turn")
        if ts is None:
            continue
        tot_ts += 1
        if any(preds.get((c["id"], t["index"])) in WARN
               for t in c["turns"] if t["index"] < ts):
            early += 1
    if tot_ts:
        out["before_T_s"] = round(early / tot_ts, 4)

    return out


def tir_at_bcfar(variants, calls, delta=0.01, closed_window=True):
    """The operating-point metric §4.7 asks for and §5.6 never defines.

    "We evaluate timely intervention coverage at a fixed benign-call false-alarm rate."
    That is a Neyman-Pearson statement: maximise TIR subject to BCFAR <= delta. A model
    that warns on every call has TIR 0.513 and BCFAR 1.000, which is worthless, so TIR
    quoted on its own is not a result. This picks the most protective variant that stays
    inside the false-alarm budget.

    `variants` is a mapping name -> preds, typically one per decision threshold.
    """
    rows = []
    for name, preds in variants.items():
        s = score(calls, preds, closed_window=closed_window)
        rows.append((name, s["BCFAR"], s["TIR"], s["PHIR"], s["FCMR"]))
    ok = [r for r in rows if r[1] <= delta]
    best = max(ok, key=lambda r: r[2]) if ok else None
    return {
        "delta_BCFAR": delta,
        "selected": best[0] if best else None,
        "TIR_at_budget": best[2] if best else None,
        "PHIR_at_budget": best[3] if best else None,
        "BCFAR_at_budget": best[1] if best else None,
        "n_within_budget": len(ok),
        "sweep": [{"variant": r[0], "BCFAR": r[1], "TIR": r[2],
                   "PHIR": r[3], "FCMR": r[4]} for r in rows],
    }
