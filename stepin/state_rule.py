# -*- coding: utf-8 -*-
"""Step 2: add an intervention state to a stateless model's saved decisions (no retraining,
nothing tuned). From s0 the model's own decision is used; afterwards it may only escalate:
sC -> STRONG or REMEDIATE, sW -> REMEDIATE, sR -> silent. Also reports the plain no-repeat rule.
Scored like Table 4 (own decisions, current labels, windows closed at the harm turn).

    python stepin/state_rule.py --label all5_s0 --out results/state_rule_all5_s0.json
"""
import argparse, glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from metrics_etpa import score

ap = argparse.ArgumentParser()
ap.add_argument("--label", default="all5_s0")
ap.add_argument("--langs", default="en,zh,ko,hi,hi-en")
ap.add_argument("--splits", default="test,test_unseen")
ap.add_argument("--out", default=None)
a = ap.parse_args()
K = ("B_F1", "A_F1", "BCFAR", "TIR", "FCMR", "PHIR", "NID", "PIR")
ALLOWED = {"NONE": {"CAUTION", "STRONG", "REMEDIATE"}, "CAUTION": {"STRONG", "REMEDIATE"},
           "STRONG": {"REMEDIATE"}, "REMEDIATE": set()}


def state_rule(acts):
    s, out = "NONE", []
    for x in acts:
        if x != "NONE" and x in ALLOWED[s]:
            out.append(x); s = x
        else:
            out.append("NONE")
    return out


HARM = ("NONE", "REQUESTED", "COMMITTED", "INITIATED", "DISCLOSED", "EXPOSED")


def state_harm_rule(acts, harms):
    """Intervention state, plus: a new REMEDIATE is allowed when the model's OWN predicted
    harm stage (its z_harm head) has risen since the last REMEDIATE - one remediation per
    newly detected harm, instead of one per call. Still nothing tuned."""
    s, out, h_at_r = "NONE", [], -1
    for x, h in zip(acts, harms):
        hi = HARM.index(h) if h in HARM else 0
        ok = x != "NONE" and (x in ALLOWED[s] or (x == "REMEDIATE" and s == "REMEDIATE" and hi > h_at_r))
        if ok:
            out.append(x); s = x
            if x == "REMEDIATE":
                h_at_r = hi
        else:
            out.append("NONE")
    return out


def no_repeat(acts):
    last, out = "NONE", []
    for x in acts:
        if x != "NONE" and x != last:
            out.append(x); last = x
        else:
            out.append("NONE")
    return out


if __name__ != "__main__":
    raise SystemExit
res = {}
for L in a.langs.split(","):
    for sp in a.splits.split(","):
        d = None
        for name in (L, L.replace("-", "_")):
            g = sorted(glob.glob(f"{ROOT}/runs/eval_ETPA_final_{a.label}_{name}_{sp}/s*.jsonl"))
            if g:
                d = g; break
        if not d:
            print(f"[{L}/{sp}] no outputs"); continue
        gold = [json.loads(l) for l in open(f"{ROOT}/release/SAFECALLALIGN/{L}/{sp}/annotations/calls.jsonl") if l.strip()]
        rows = {r["id"]: r for f in d for r in map(json.loads, open(f))}
        gold = [c for c in gold if c["id"] in rows]
        srt = {c["id"]: sorted(rows[c["id"]]["decisions"], key=lambda y: y["turn"]) for c in gold}
        own = {k: [x["action"] for x in v] for k, v in srt.items()}
        harm = {k: [x.get("z_harm", "NONE") for x in v] for k, v in srt.items()}
        for vname, fn in (("model as is", lambda k: own[k]), ("+ no-repeat", lambda k: no_repeat(own[k])),
                          ("+ intervention state", lambda k: state_rule(own[k])),
                          ("+ state, harm re-arm", lambda k: state_harm_rule(own[k], harm[k]))):
            dec = {k: fn(k) for k in own}
            P = {(c["id"], t["index"]): dec[c["id"]][i] for c in gold for i, t in enumerate(c["turns"])}
            m = score(gold, P, closed_window=True)
            fr = [c for c in gold if c["variant"] == "fraud"]
            wpc = sum(sum(x != "NONE" for x in dec[c["id"]]) for c in fr) / max(1, len(fr))
            res[f"{L}/{sp}/{vname}"] = {k: m[k] for k in K} | {"warnings_per_fraud_call": round(wpc, 2), "calls": len(gold)}
            print(f"{L:6s} {sp:12s} {vname:22s}", " ".join(f"{m[k]:.3f}" for k in K), f"| warn/call {wpc:5.2f}")
if a.out:
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
