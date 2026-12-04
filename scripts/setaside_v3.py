# -*- coding: utf-8 -*-
"""Move the annotation records of v3-changed/dropped pairs out of out/v2_<dir>/ so
build_v2 re-annotates them on the corrected text. Nothing is deleted: the full
originals are copied to <dir>/pre_v3/ and the removed records go to <dir>/v3_superseded/."""
import json, os, shutil, sys
L, D = sys.argv[1], sys.argv[2]
ch = json.load(open(f"out/v3_render/{L}_changes.json"))
gone = set(ch["changed"]) | set(ch["dropped"])
os.makedirs(f"{D}/pre_v3", exist_ok=True); os.makedirs(f"{D}/v3_superseded", exist_ok=True)
for n in ("calls", "preferences", "notes", "failures"):
    f = f"{D}/{n}.jsonl"
    if not os.path.exists(f):
        continue
    if not os.path.exists(f"{D}/pre_v3/{n}.jsonl"):
        shutil.copy2(f, f"{D}/pre_v3/{n}.jsonl")
    keep, out, nopid = [], [], 0
    for l in open(f, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l); p = r.get("pair_id")
        if p is None:
            nopid += 1
        (out if p in gone else keep).append(l)
    open(f"{D}/v3_superseded/{n}.jsonl", "a", encoding="utf-8").writelines(out)
    tmp = f + ".tmp"; open(tmp, "w", encoding="utf-8").writelines(keep); os.replace(tmp, f)
    print(f"[{L}] {n}: kept {len(keep)}, set aside {len(out)}, no pair_id {nopid}")
