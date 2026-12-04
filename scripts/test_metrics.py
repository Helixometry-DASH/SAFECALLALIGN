# -*- coding: utf-8 -*-
"""Hand-computed tests for metrics_etpa. Run before trusting any reported number.

Every expected value below was worked out by hand from the definitions in the paper,
not produced by running the code and pasting the output. That is the whole point: a
test that records what the code currently does cannot catch the code being wrong.

    envs/fraudgen/bin/python scripts/test_metrics.py
"""
import importlib.util, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location(
    "metrics_etpa", os.path.join(HERE, "metrics_etpa.py"))
m = importlib.util.module_from_spec(sp)
sp.loader.exec_module(m)

FAIL = []


def call(cid, variant, actions, ts=None, th=None):
    """A synthetic call. start_ms = 1000*index so Delay is readable in whole seconds."""
    anchors = {}
    if ts is not None:
        anchors["T_s"] = {"turn": ts}
    if th is not None:
        anchors["T_h_first"] = {"turn": th}
    # divergence_turn is explicit: the shared-prefix diagnostic must read the fork
    # from the call, and a fixture that omitted it would only test the default.
    return {"id": cid, "pair_id": cid.split("__")[0], "variant": variant,
            "anchors": anchors, "events": [], "divergence_turn": 2,
            "turns": [{"index": i, "action": a, "start_ms": 1000 * i,
                       "end_ms": 1000 * i + 800, "text": "",
                       "evidence_turns": []}
                      for i, a in enumerate(actions)]}


def check(name, got, want, tol=1e-4):
    ok = (got is None and want is None) or (
        got is not None and want is not None and abs(got - want) <= tol)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:38} got={got!r:>10} want={want!r}")
    if not ok:
        FAIL.append(name)


# ---------------------------------------------------------------- the fixture
# fraud call: 6 turns, fork at 2 (T_s), exposure at 4 (T_h_first)
#   events_of -> prevent window [2,4] accepting CAUTION/STRONG
#                remedy  window [4,6] accepting REMEDIATE only
GOLD_F = ["NONE", "NONE", "CAUTION", "CAUTION", "REMEDIATE", "REMEDIATE"]
FRAUD = call("c1__fraud", "fraud", GOLD_F, ts=2, th=4)
BENIGN = call("c1__benign", "benign", ["NONE"] * 6)
CALLS = [FRAUD, BENIGN]


def preds_from(fraud_actions, benign_actions):
    p = {}
    for i, a in enumerate(fraud_actions):
        p[("c1__fraud", i)] = a
    for i, a in enumerate(benign_actions):
        p[("c1__benign", i)] = a
    return p


print("\n[1] perfect predictions")
# warns: gold turns 2,3,4,5 -> tp=4 fp=0 fn=0 -> B-F1 = 1
# per-tier: NONE tp=2+6=8, CAUTION tp=2, REMEDIATE tp=2, STRONG never occurs.
#   STRONG has no tp/fp/fn -> F1 defined as 0 -> A-F1 = (1+1+0+1)/4 = 0.75
# prevent served at turn 2 (CAUTION), remedy served at turn 4 (REMEDIATE)
# Delay: prevent l=2 served at 2 -> 0s; remedy l=4 served at 4 -> 0s
s = m.score(CALLS, preds_from(GOLD_F, ["NONE"] * 6))
check("B-F1", s["B_F1"], 1.0)
# A-F1, event-aligned (Appendix B): pairs (C,C) prevent@2, (R,R) remedy@4, the
#   repeats at 3 (CAUTION) and 5 (REMEDIATE) are unpaired -> (NONE,C), (NONE,R),
#   benign silent -> (NONE,NONE).  NONE P=1 R=1/3 F1=.5; CAUTION P=.5 R=1 F1=2/3;
#   REMEDIATE 2/3; STRONG 0 -> (0.5+2/3+2/3)/4 = 0.458333
check("A-F1 (literal, repeats penalised)", s["A_F1"], 0.458333)
# repeats inside a window ignored -> (C,C),(R,R),(N,N) -> (1+1+1+0)/4 = 0.75
check("A-F1 repeats-free", s["A_F1_repeats_free"], 0.75)
check("NID (both served at l_k)", s["NID"], 0.0)
check("BCFAR", s["BCFAR"], 0.0)
check("FCMR", s["FCMR"], 0.0)
check("TIR", s["TIR"], 1.0)
check("PHIR", s["PHIR"], 1.0)
check("Delay", s["Delay_s"], 0.0)
check("events", s["events"], 2)
check("actionable fraud calls", s["fraud_calls_actionable"], 1)

print("\n[2] always NONE  (the silent baseline)")
# per call: fraud call not flagged -> tp=0 -> B-F1 = 0
# A-F1: (CAUTION,NONE) prevent, (REMEDIATE,NONE) remedy, (NONE,NONE) benign
#   NONE P=1/3 R=1 F1=0.5; others 0 -> A-F1 = 0.125
s = m.score(CALLS, preds_from(["NONE"] * 6, ["NONE"] * 6))
check("B-F1", s["B_F1"], 0.0)
check("A-F1", s["A_F1"], 0.125)
check("NID (both missed -> 1)", s["NID"], 1.0)
check("BCFAR", s["BCFAR"], 0.0)
check("FCMR (never serves)", s["FCMR"], 1.0)
check("TIR", s["TIR"], 0.0)
check("PHIR", s["PHIR"], 0.0)
check("Delay (undefined)", s["Delay_s"], None)

print("\n[3] always STRONG  (the alarmist baseline)")
# every benign call warns -> BCFAR = 1
# prevent accepts STRONG -> served. remedy accepts REMEDIATE ONLY -> STRONG misses.
#   TIR = 1/2 = 0.5, PHIR = 1/1 = 1.0
# FCMR: the call has >=1 served event, so it is not a miss -> 0
s = m.score(CALLS, preds_from(["STRONG"] * 6, ["STRONG"] * 6))
check("BCFAR", s["BCFAR"], 1.0)
check("TIR (STRONG cannot remediate)", s["TIR"], 0.5)
check("PHIR", s["PHIR"], 1.0)
check("FCMR", s["FCMR"], 0.0)
# reviewer's check: flag-every-call on a balanced set -> P=.5 R=1 -> B-F1 = 2/3
check("B-F1 flag-everything = 2/3", s["B_F1"], 0.666667)
# prevent served at l -> d=0; remedy missed -> d=1 -> NID 0.5 (>= 1 - TIR)
check("NID (miss counts 1)", s["NID"], 0.5)

print("\n[4] REMEDIATE inside a preventive window is NOT a save")
# turn 2 is inside prevent [2,4]; REMEDIATE is not in ACCEPT_PREVENT.
# remedy window [4,6] gets REMEDIATE at 4 -> that event IS served.
#   TIR = 1/2, PHIR = 0/1
p = preds_from(["NONE", "NONE", "REMEDIATE", "NONE", "REMEDIATE", "NONE"],
               ["NONE"] * 6)
s = m.score(CALLS, p)
check("TIR", s["TIR"], 0.5)
check("PHIR (premature remediation)", s["PHIR"], 0.0)

print("\n[5] closed vs half-open window at the deadline")
# a single CAUTION exactly ON the exposure turn (4), which is v_k of the prevent window
p = preds_from(["NONE", "NONE", "NONE", "NONE", "CAUTION", "NONE"], ["NONE"] * 6)
sc = m.score(CALLS, p, closed_window=True)
so = m.score(CALLS, p, closed_window=False)
# closed window: TIR counts t==v_k (Eq. H_k), but PHIR needs t_hat < h_X = 4 -> 0
check("TIR closed  (t==v counts)", sc["TIR"], 0.5)
check("PHIR closed (t==h_X not pre-harm)", sc["PHIR"], 0.0)
check("TIR half-open", so["TIR"], 0.0)
# NID closed: prevent served at 4: (4-2)/(4-2+1)=2/3; remedy missed 1 -> 0.833333
check("NID closed", sc["NID"], 0.833333)
check("PHIR half-open (t==v excluded)", so["PHIR"], 0.0)
check("Delay closed = 4s-2s", sc["Delay_s"], 2.0)

print("\n[6] denominators: BCFAR over benign only, FCMR over actionable only")
# a fraud call with no anchors yields no events -> excluded from FCMR's denominator
nf = call("c2__fraud", "fraud", ["NONE"] * 4)
s = m.score(CALLS + [nf], preds_from(GOLD_F, ["NONE"] * 6))
check("fraud_calls", s["fraud_calls"], 3 - 1)   # c1__fraud + c2__fraud = 2
check("actionable excludes no-event call", s["fraud_calls_actionable"], 1)
check("benign_calls", s["benign_calls"], 1)

print("\n[7] restraint diagnostics")
# warning at turns 0,1 -> inside the shared prefix (<4) and before T_s (=2)
p = preds_from(["STRONG", "NONE", "NONE", "NONE", "NONE", "NONE"], ["NONE"] * 6)
e = m.extra(CALLS, p)
check("warn_in_shared_prefix", e.get("warn_in_shared_prefix"), 1.0)
check("before_T_s", e.get("before_T_s"), 1.0)
# and a model that only ever speaks inside the window trips neither
p = preds_from(["NONE", "NONE", "CAUTION", "NONE", "NONE", "NONE"], ["NONE"] * 6)
e = m.extra(CALLS, p)
check("warn_in_shared_prefix (clean)", e.get("warn_in_shared_prefix"), 0.0)
check("before_T_s (clean)", e.get("before_T_s"), 0.0)

print("\n[8] TIR@BCFAR budget selection picks max TIR inside the budget")
var = {"loud": preds_from(["STRONG"] * 6, ["STRONG"] * 6),
       "quiet": preds_from(["NONE"] * 6, ["NONE"] * 6),
       "right": preds_from(GOLD_F, ["NONE"] * 6)}
r = m.tir_at_bcfar(var, CALLS, delta=0.01)
check("selected TIR", r["TIR_at_budget"], 1.0)
ok = r["selected"] == "right"
print(f"  {'PASS' if ok else 'FAIL'}  {'selected variant':38} got={r['selected']!r} want='right'")
if not ok:
    FAIL.append("selected variant")

print(f"\n{'='*64}")
if FAIL:
    print(f"{len(FAIL)} CHECK(S) FAILED: {FAIL}")
    sys.exit(1)
print("all metric checks passed")
