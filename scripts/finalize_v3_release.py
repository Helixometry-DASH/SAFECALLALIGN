# -*- coding: utf-8 -*-
"""Write annotations/calls.jsonl + preferences.jsonl for one language from its v2 out dir
into the release (per split, only pairs in that split's index), backing up the current
files to release_backup/v3_final/<lang>/<split>/ first. Never touches v1_deprecated/ or
audio. Without --apply: report only (and whether it would change anything).
    python scripts/finalize_v3_release.py --lang en --src out/v2_full [--apply]"""
import argparse, collections, json, os, shutil
ap = argparse.ArgumentParser()
ap.add_argument("--lang", required=True); ap.add_argument("--src", required=True)
ap.add_argument("--release", default="release/SAFECALLALIGN"); ap.add_argument("--apply", action="store_true")
a = ap.parse_args()
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
calls, prefs = rd(f"{a.src}/calls.jsonl"), rd(f"{a.src}/preferences.jsonl")
# Codex sometimes writes a preference's call id wrongly (x__lawful, x__restraint, a hyphen
# typo in the pair id), which crashes DPO (KeyError in end_ms_of). Rebuild the id from the
# record's own pair_id + variant when that call exists; otherwise set the record aside.
cid = {c["id"] for c in calls}
fixed, orphan, keep = 0, [], []
for r in prefs:
    if r["id"] not in cid:
        new = f"{r.get('pair_id')}__{r.get('variant')}"
        if new in cid:
            r["record_id"] = str(r.get("record_id", "")).replace(r["id"] + "::", new + "::")
            r["id"] = new; fixed += 1
        else:
            orphan.append(r); continue
    keep.append(r)
prefs = keep
print(f"[{a.lang}] preference ids repaired {fixed}, set aside (no matching call) {len(orphan)}")
if a.apply and orphan:
    with open(f"{a.src}/v3_orphan_preferences.jsonl", "a", encoding="utf-8") as fh:
        for r in orphan: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
for sp in ("train", "val", "test", "test_unseen"):
    root = f"{a.release}/{a.lang}/{sp}"
    idx = {r["pair_id"] for r in rd(f"{root}/index.jsonl")}
    c = [r for r in calls if r["pair_id"] in idx]; p = [r for r in prefs if r["pair_id"] in idx]
    wrong = sum(1 for r in c if r.get("split") not in (None, sp))
    lab = {r["pair_id"] for r in c}
    same = all(os.path.exists(f"{root}/annotations/{n}.jsonl") and
               rd(f"{root}/annotations/{n}.jsonl") == rows for n, rows in (("calls", c), ("preferences", p)))
    print(f"[{a.lang}/{sp}] pairs {len(idx)} labelled {len(lab)} missing {len(idx-lab)} | calls {len(c)} prefs {len(p)}"
          f" | split mismatch {wrong} | identical to release: {same}")
    if a.apply and not same:
        bak = f"release_backup/v3_final/{a.lang}/{sp}"; os.makedirs(bak, exist_ok=True)
        for n, rows in (("calls", c), ("preferences", p)):
            f = f"{root}/annotations/{n}.jsonl"
            if os.path.exists(f) and not os.path.exists(f"{bak}/{n}.jsonl"):
                shutil.copy2(f, f"{bak}/{n}.jsonl")
            with open(f + ".tmp", "w", encoding="utf-8") as fh:
                for r in rows: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(f + ".tmp", f)
        t = f"{root}/annotations/trajectories.jsonl"
        if os.path.exists(t) and not os.path.exists(f"{bak}/trajectories.jsonl"):
            shutil.copy2(t, f"{bak}/trajectories.jsonl")
