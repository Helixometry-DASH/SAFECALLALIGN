# -*- coding: utf-8 -*-
"""Rewrite the per-turn text/est_ms/drift_ms in audio manifests already written.

The renderer labelled every manifest row with the LAST turn's text, because `t` was left
over from the loop that built the render plan. The audio itself was always right - each
turn was submitted as rec["turns"][i]["text"] - and the measured start_ms, end_ms and
duration_ms come from the rendered waveform, so they stand. Only the three derived fields
were wrong, and all three can be recomputed from the dialogue without touching the
service again.
"""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from speech_time import est_seconds              # noqa: E402


def main():
    src, adir, lang = sys.argv[1], sys.argv[2], sys.argv[3]
    dlg = {}
    for l in open(src, encoding="utf-8"):
        r = json.loads(l)
        dlg[(r["pair_id"], r["variant"])] = r["turns"]

    fixed = skipped = missing = mismatch = 0
    for mp in sorted(glob.glob(os.path.join(adir, "*.json"))):
        m = json.load(open(mp, encoding="utf-8"))
        key = (m["pair_id"], m["variant"])
        turns = dlg.get(key)
        if turns is None:
            missing += 1
            continue
        if len(turns) != len(m["turns"]):
            mismatch += 1
            continue
        changed = False
        for row, t in zip(m["turns"], turns):
            est = int(1000 * est_seconds([t], lang))
            if row.get("text") != t["text"] or row.get("est_ms") != est:
                row["text"] = t["text"]
                row["speaker"] = t["speaker"]
                row["emotion"] = t.get("emotion") or "neutral"
                row["est_ms"] = est
                row["drift_ms"] = row["duration_ms"] - est
                changed = True
        if changed:
            json.dump(m, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            fixed += 1
        else:
            skipped += 1
    print(f"manifests rewritten {fixed}   already correct {skipped}   "
          f"no dialogue {missing}   turn-count mismatch {mismatch}")


if __name__ == "__main__":
    main()
