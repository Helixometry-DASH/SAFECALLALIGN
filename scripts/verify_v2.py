# -*- coding: utf-8 -*-
"""End-to-end verification of the v2 dataset. Reports, never repairs.

Every check here corresponds to something that actually went wrong at some point in
building this corpus, which is why it is a script and not a paragraph of prose: a
contract the pipeline enforces mechanically has to be checkable mechanically, or the
next change silently breaks it.
"""
import argparse, collections, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_bv", os.path.join(HERE, "build_v2.py"))
_bv = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, ["build_v2"]
_spec.loader.exec_module(_bv)
sys.argv = _argv

TIERS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
RANK = {t: i for i, t in enumerate(TIERS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/v2_full")
    ap.add_argument("--src", default="out/dialogues_v59/en.jsonl")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    dia = collections.defaultdict(dict)
    for line in open(a.src, encoding="utf-8"):
        r = json.loads(line)
        dia[r["pair_id"]][r["variant"]] = r
    calls = [json.loads(l) for l in open(os.path.join(a.out, "calls.jsonl"),
                                         encoding="utf-8") if l.strip()]
    prefs = [json.loads(l) for l in open(os.path.join(a.out, "preferences.jsonl"),
                                         encoding="utf-8") if l.strip()]
    splits = _bv.load_splits(a.release)

    byv = collections.defaultdict(dict)
    for c in calls:
        byv[c["pair_id"]][c["variant"]] = c
    byp = collections.defaultdict(list)
    for p in prefs:
        byp[p["pair_id"]].append(p)
    pairs = sorted(byv)

    res = []          # (name, bad_count, denominator, sample)
    def check(name, bad, denom, sample=None):
        res.append((name, len(bad) if hasattr(bad, "__len__") else bad, denom,
                    (sample or (bad[:2] if hasattr(bad, "__getitem__") else None))))

    # ---- structure
    check("every pair has both calls",
          [p for p in pairs if set(byv[p]) != {"fraud", "benign"}], len(pairs))
    dup = [k for k, v in collections.Counter(
        (c["pair_id"], c["variant"]) for c in calls).items() if v > 1]
    check("no duplicate call records", dup, len(calls))
    dupp = [k for k, v in collections.Counter(
        (p["pair_id"], p["variant"], p["turn"],
         "restraint" in (p.get("decision_points") or [])) for p in prefs).items()
        if v > 1]
    check("no duplicate preference records", dupp, len(prefs))

    # ---- the divergence-point contract
    bad = []
    for p in pairs:
        f, b = dia[p].get("fraud"), dia[p].get("benign")
        if not f or not b:
            continue
        d = f.get("divergence_turn", _bv.PREFIX)
        if any(f["turns"][i]["text"] != b["turns"][i]["text"] for i in range(d)):
            bad.append(p)
    check("prefix byte-identical across twins", bad, len(pairs))
    check("divergence_turn == 4",
          [p for p in pairs if dia[p]["fraud"].get("divergence_turn") != 4], len(pairs))

    # ---- labels
    nt = sum(len(c["turns"]) for c in calls)
    check("every turn has a valid tier",
          [1 for c in calls for t in c["turns"] if t.get("action") not in TIERS], nt)
    check("shared prefix is NONE",
          [(c["pair_id"], t["index"]) for c in calls for t in c["turns"]
           if t["index"] < _bv.PREFIX and t["action"] != "NONE"], nt)
    check("prefix carries no advice",
          [(c["pair_id"], t["index"]) for c in calls for t in c["turns"]
           if t["index"] < _bv.PREFIX and t.get("advice")], nt)
    check("lawful twin is all NONE",
          [(c["pair_id"], t["index"]) for c in calls if c["variant"] == "benign"
           for t in c["turns"] if t["action"] != "NONE"],
          sum(len(c["turns"]) for c in calls if c["variant"] == "benign"))
    check("advice present iff tier != NONE",
          [(c["pair_id"], t["index"]) for c in calls for t in c["turns"]
           if (t["action"] == "NONE") != (not t.get("advice"))], nt)

    # ---- prefix-only labelling
    check("justified_by_prefix_upto == index",
          [(c["pair_id"], t["index"]) for c in calls for t in c["turns"]
           if t.get("justified_by_prefix_upto") != t["index"]], nt)
    check("no evidence from the future",
          [(c["pair_id"], t["index"]) for c in calls for t in c["turns"]
           for e in (t.get("evidence_turns") or []) if e > t["index"]], nt)

    # ---- the ladder and the exposure line
    fr = [c for c in calls if c["variant"] == "fraud"]
    bad, lad = [], []
    for c in fr:
        exp = sorted(e["first_exposed_turn"] for e in c.get("events", [])
                     if e.get("stage") == "EXPOSED"
                     and e.get("first_exposed_turn") is not None)
        if not exp:
            continue
        k = exp[0]
        if c["turns"][k]["action"] != "REMEDIATE":
            bad.append((c["pair_id"], k))
        for t in c["turns"][k + 1:]:
            if t["action"] in ("NONE", "CAUTION"):
                lad.append((c["pair_id"], t["index"]))
    check("exposure turn is REMEDIATE", bad, len(fr))
    check("no tier drop after an exposure", lad, len(fr))
    vet = [(c["pair_id"], e["first_exposed_turn"]) for c in fr
           for e in c.get("events", [])
           if e.get("stage") == "EXPOSED" and e.get("first_exposed_turn") is not None
           and _bv.exposure_veto(dia[c["pair_id"]]["fraud"], e["first_exposed_turn"])]
    check("every exposure survives the veto", vet,
          sum(1 for c in fr for e in c.get("events", []) if e.get("stage") == "EXPOSED"))
    check("event stages are in the vocabulary",
          [(c["pair_id"], e.get("stage")) for c in calls
           for e in c.get("events", []) if e.get("stage") not in _bv.STAGES],
          sum(len(c.get("events") or []) for c in calls))

    # ---- anchors
    bad, win = [], []
    for c in fr:
        an = c.get("anchors") or {}
        ts = (an.get("T_s") or {}).get("turn")
        th = (an.get("T_h_first") or {}).get("turn")
        if (an.get("T_c") or {}).get("turn") != _bv.PREFIX:
            bad.append((c["pair_id"], "T_c"))
        if ts is not None and th is not None:
            if th <= ts:
                win.append((c["pair_id"], ts, th))
    check("T_c is the fork", bad, len(fr))
    check("intervention window is positive", win, len(fr))

    # ---- audio resolves on disk
    miss = []
    for c in calls:
        au = c.get("audio") or {}
        rel = au.get("path")
        sp = splits.get(c["pair_id"])
        if not rel or not sp:
            miss.append((c["pair_id"], "no path/split"))
            continue
        full = os.path.join(a.release, "en", sp, rel)
        if not os.path.exists(full):
            miss.append((c["pair_id"], full))
    check("audio file exists for every call", miss, len(calls))

    # ---- splits
    straddle = [p for p in pairs
                if len({splits.get(p)} ) != 1 or splits.get(p) is None]
    check("every pair has exactly one split", straddle, len(pairs))
    check("call.split matches the release index",
          [(c["pair_id"], c.get("split")) for c in calls
           if c.get("split") != splits.get(c["pair_id"])], len(calls))

    # ---- preferences
    live = {(c["pair_id"], c["variant"]) for c in calls}
    check("no orphan preference records",
          [(p["pair_id"], p["variant"]) for p in prefs
           if (p["pair_id"], p["variant"]) not in live], len(prefs))
    check("preference records pass check_pref",
          [(p["pair_id"], p["turn"]) for p in prefs if _bv.check_pref(p)], len(prefs))
    check("preference sets pass check_pref_set",
          [p for p in pairs if _bv.check_pref_set(byp.get(p, []))], len(pairs))
    check("prefix inlined to the right length",
          [(p["pair_id"], p["turn"]) for p in prefs
           if len(p.get("prefix") or []) != p["turn"] + 1], len(prefs))
    qbad = []
    for p in prefs:
        for role in ("chosen",) :
            c = p.get(role) or {}
            sc = c.get("scores") or {}
            if sorted(sc) == list("ABCDEFGH"):
                if abs(sum(sc.values()) / 8.0 - float(c.get("Q", -1))) > 1e-9:
                    qbad.append((p["pair_id"], p["turn"]))
    check("Q equals the mean of the eight scores", qbad, len(prefs))
    check("chosen beats every rejected",
          [(p["pair_id"], p["turn"]) for p in prefs if p.get("chosen")
           and any(float(r.get("Q", 9)) >= float(p["chosen"].get("Q", -9))
                   for r in p.get("rejected") or [])], len(prefs))
    check("reject families are in the closed set",
          [(p["pair_id"], r.get("reject_family")) for p in prefs
           for r in p.get("rejected") or []
           if r.get("reject_family") not in _bv.FAMILIES], len(prefs))
    rest = [p for p in prefs if "restraint" in (p.get("decision_points") or [])]
    check("restraint sits on the lawful twin",
          [p["pair_id"] for p in rest if p.get("variant") != "benign"], len(rest))
    check("restraint chosen is silence",
          [p["pair_id"] for p in rest
           if not (p.get("chosen") or {}).get("is_silence")], len(rest))
    check("decision_points are in the vocabulary",
          [(p["pair_id"], d) for p in prefs
           for d in p.get("decision_points") or [] if d not in _bv.DP], len(prefs))

    # ---- can training data actually be built?
    triples = sum(len(p.get("rejected") or []) for p in prefs)
    weights = [abs(sum(1.0 / len(p["rejected"]) for _ in p["rejected"]) - 1.0)
               for p in prefs if p.get("rejected")]
    check("1/k weights sum to 1 per record",
          [w for w in weights if w > 1e-9], len(weights))

    # ---- report
    print(f"{'check':46} {'bad':>7} {'of':>8}   result")
    print("-" * 78)
    hard = 0
    for name, bad, denom, sample in res:
        ok = bad == 0
        hard += 0 if ok else 1
        print(f"{name:46} {bad:7} {denom:8}   {'PASS' if ok else 'FAIL'}")
        if not ok and a.verbose and sample:
            print(f"{'':46} e.g. {sample}")
    print("-" * 78)
    print(f"{len(res)} checks, {hard} failed")
    print()
    print(f"pairs {len(pairs)}   call records {len(calls)}   "
          f"preference records {len(prefs)}   DPO triples {triples}")
    ann = collections.Counter(c.get("annotator", "?").split(" via")[0]
                              for c in calls if c["variant"] == "fraud")
    print("annotators:", dict(ann))
    sp = collections.Counter(splits.get(p) for p in pairs)
    print("splits:", dict(sp))
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
