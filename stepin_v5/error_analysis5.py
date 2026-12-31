# Error analysis of a STEP-IN v5 policy: where do the remaining mistakes come from?
# Splits every fraud-call intervention and every protective event by language, fraud type and kind:
#   interventions: credited | repeat (event already answered) | wrong type (an event is open, action not accepted)
#                  | premature (before the first event opens) | between/after windows
#   events:        hit | missed with a wrong action in the window | missed with nothing in the window
#   benign:        false-alarm calls
# plus the action confusion (gold tier vs predicted tier, as A-F1 counts it).
#   python stepin_v5/error_analysis5.py --run runs/stepin_v5_all5/tipo_opt/tc_u1.0 --rule uncalibrated --out <json>
import argparse, collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "stepin_v3"))
from common4 import load_split, lang_of
from metrics_v2 import events_v2, call_detail, _match, WARN, TIERS
from metrics_tip import agg

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--rule", default="uncalibrated")
ap.add_argument("--out", required=True)
A = ap.parse_args()


def analyse(split):
    calls = {c["id"]: c for c in load_split(split)}
    dec = {}
    for l in open(f"{A.run}/decisions_{split}.jsonl"):
        d = json.loads(l); dec[d["id"]] = d[A.rule]
    G = collections.defaultdict(lambda: collections.Counter())          # (group) -> counter
    dets_by = collections.defaultdict(list)
    conf = collections.defaultdict(collections.Counter)                 # lang -> (gold, pred)
    for cid, c in calls.items():
        acts = dec[cid]; L = lang_of(c); ft = c["fraud_type"]
        preds = {(cid, t["index"]): a for t, a in zip(c["turns"], acts)}
        evs = events_v2(c) if c["variant"] == "fraud" else []
        det = call_detail(c, preds, evs if c["variant"] == "fraud" else None)
        for key in (("all",), ("lang", L), ("type", ft), ("lang_type", L, ft)):
            dets_by[key].append(det)
        for g, p in det["pairs"]:
            conf[L][(g, p)] += 1; conf["all"][(g, p)] += 1
        keys = [("all",), ("lang", L), ("type", ft)]
        if c["variant"] != "fraud":
            for k in keys:
                G[k]["benign_calls"] += 1; G[k]["benign_flagged"] += det["flagged"]
                G[k]["benign_warnings"] += det["n_int"]
            continue
        ints = [(t, a) for t, a in enumerate(acts) if a in WARN]
        served = _match(evs, ints); used = {t for t, _ in served.values()}
        l1 = min((e["l"] for e in evs), default=len(acts))
        for k in keys:
            G[k]["fraud_calls"] += 1; G[k]["events"] += len(evs); G[k]["interventions"] += len(ints)
            G[k]["hit"] += len(served)
        for t, a in ints:
            if t in used:
                kind = "credited"
            elif any(e["l"] <= t <= e["v"] and a in e["accept"] for e in evs):
                kind = "repeat"
            elif any(e["l"] <= t <= e["v"] for e in evs):
                kind = "wrong_type"
            elif t < l1:
                kind = "premature"
            else:
                kind = "between_after"
            for k in keys:
                G[k]["int_" + kind] += 1
        for i, e in enumerate(evs):
            if i in served:
                kind = "hit"
            elif any(e["l"] <= t <= e["v"] for t, _ in ints):
                kind = "miss_wrong_action"
            else:
                kind = "miss_silent"
            for k in keys:
                G[k]["ev_" + kind] += 1; G[k][f"ev_{e['kind']}_{kind}"] += 1
    out = {}
    for k, cnt in G.items():
        m = agg(dets_by[k]) if dets_by[k] else {}
        out["|".join(k)] = {"counts": dict(cnt), "metrics": {x: round(100 * v, 2) for x, v in m.items()}}
    out["confusion"] = {L: {f"{g}->{p}": n for (g, p), n in sorted(cc.items())} for L, cc in conf.items()}
    return out


res = {"run": A.run, "rule": A.rule, "test": analyse("test"), "test_unseen": analyse("test_unseen")}
json.dump(res, open(A.out, "w"), indent=1, ensure_ascii=False)
print("written", A.out)
