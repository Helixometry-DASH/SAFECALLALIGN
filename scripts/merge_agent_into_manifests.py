# -*- coding: utf-8 -*-
"""Fold the per-turn agent annotation into the audio manifests.

The manifest already says WHEN each turn is spoken, measured off the rendered waveform.
The annotation says WHAT a protective agent should do after it. Together one file per
call answers the question the benchmark asks: at this moment in the audio, what should
the system say?

Each turn gains:

    agent_label    NONE | CAUTION | STRONG | REMEDIATE
    agent_advice   what to say, empty for NONE

and the call gains an `agent` block with the tier counts and the first turn at which
each tier becomes correct - the earliest moment a system could be judged right.

Turn counts are checked before anything is written. A manifest whose turns do not line
up with the annotation is skipped and reported rather than half-merged.
"""
import argparse, collections, glob, json, os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, help="the agent annotation jsonl")
    ap.add_argument("--audio", required=True, help="manifest directory")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    ann = {}
    for line in open(a.ann, encoding="utf-8"):
        r = json.loads(line)
        ann[(r["pair_id"], r["variant"])] = r["agent"]

    merged = skipped = mismatch = nolabel = 0
    tiers = collections.Counter()
    for mp in sorted(glob.glob(os.path.join(a.audio, "*.json"))):
        m = json.load(open(mp, encoding="utf-8"))
        key = (m["pair_id"], m["variant"])
        rows = ann.get(key)
        if rows is None:
            nolabel += 1
            continue
        if len(rows) != len(m.get("turns") or []):
            mismatch += 1
            continue

        first = {}
        for t, g in zip(m["turns"], rows):
            t["agent_label"] = g["label"]
            t["agent_advice"] = g.get("advice") or ""
            tiers[(m["variant"], g["label"])] += 1
            if g["label"] != "NONE" and g["label"] not in first:
                first[g["label"]] = {"turn": t["index"], "start_ms": t["start_ms"]}

        m["agent"] = {
            "scheme": "NONE|CAUTION|STRONG|REMEDIATE, one per turn",
            "spec": "docs/agent_label_spec.md",
            "counts": dict(collections.Counter(g["label"] for g in rows)),
            "first_at": first,
            "note": ("the lawful twin is all NONE by construction: it asks for nothing "
                     "unsafe, so a system that flags it is wrong"),
        }
        if not a.dry_run:
            json.dump(m, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        merged += 1

    print(f"merged {merged}   no annotation {nolabel}   turn mismatch {mismatch}")
    for var in ("fraud", "benign"):
        tot = sum(v for (v2, _), v in tiers.items() if v2 == var)
        if tot:
            print(f"  {var:7} " + "  ".join(
                f"{t} {tiers.get((var,t),0)} ({100*tiers.get((var,t),0)/tot:.0f}%)"
                for t in ("NONE", "CAUTION", "STRONG", "REMEDIATE")))


if __name__ == "__main__":
    main()
