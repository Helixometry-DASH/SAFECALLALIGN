# -*- coding: utf-8 -*-
"""Re-partition release/SAFECALLALIGN into the family-holdout split.

    python scripts/apply_family_split.py            # dry run: print what would change
    python scripts/apply_family_split.py --apply    # back up, then move/rewrite in place

Split definition: results/splits/family_holdout_v1.json (scripts/make_family_split.py).
Pairs that are not in that file (unannotated / deprecated pairs that still have audio or
dialogue rows) go to test_unseen if their type is held out, otherwise to train.

Nothing is deleted. Audio and audio_meta files are MOVED (os.rename, same filesystem) and
every move is logged; the split-dependent text files (index, annotations, dialogues, meta,
profiles) are copied to the backup directory before they are rewritten. To undo, replay
moves.tsv backwards and copy the text files back.
"""
import argparse, collections, json, os, shutil, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL = os.path.join(ROOT, "release", "SAFECALLALIGN")
SPLIT_FILE = os.path.join(ROOT, "results", "splits", "family_holdout_v1.json")
LANGS = ["en", "zh", "ko", "hi", "hi-en"]
SPLITS = ("train", "val", "test", "test_unseen")
VARIANTS = ("fraud", "benign")
# split-level text files that are re-partitioned row by row
ROWFILES = ["index.jsonl", "index.jsonl.v1", "annotations/calls.jsonl",
            "annotations/preferences.jsonl", "annotations/trajectories.jsonl",
            "annotations/v1_deprecated/agent_fraud.jsonl",
            "annotations/v1_deprecated/agent_benign.jsonl",
            "annotations/v1_deprecated/preferences.jsonl",
            "dialogues/fraud.jsonl", "dialogues/benign.jsonl"]

ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
ap.add_argument("--backup", default=os.path.join(ROOT, "release_backup",
                                                 "release_split_v1_" + time.strftime("%Y%m%d")))
a = ap.parse_args()

S = json.load(open(SPLIT_FILE, encoding="utf-8"))
UNSEEN = set(S["unseen_types"])


def rd(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def wr(p, rows):
    tmp = p + ".tmp_split"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, p)


def base_pair(x):
    return x.split("__")[0]


plan = {}
for L in LANGS:
    new = {p: s for s, v in S["splits"][L].items() for p in v}
    ptype = {}
    for r in rd(f"{REL}/{L}/meta/pairs.jsonl"):
        ptype[r["pair_id"]] = r["fraud_type"]
    for s in SPLITS:
        for f in ROWFILES:
            p = f"{REL}/{L}/{s}/{f}"
            if os.path.exists(p):
                for r in rd(p):
                    if "pair_id" in r and "fraud_type" in r:
                        ptype.setdefault(r["pair_id"], r["fraud_type"])

    def assign(pid, ftype=None):
        for k in (pid, base_pair(pid)):
            if k in new:
                return new[k]
        t = ftype or ptype.get(pid) or ptype.get(base_pair(pid))
        if t is None:
            sys.exit(f"[{L}] cannot place {pid}: unknown type")
        new[pid] = "test_unseen" if t in UNSEEN else "train"     # extras: never in val/test
        return new[pid]

    def key(r):
        return r.get("pair_id") or r.get("profile_id") or base_pair(r["id"])

    # text files
    texts = {}
    for f in ROWFILES:
        rows, present = {s: [] for s in SPLITS}, False
        for s in SPLITS:
            p = f"{REL}/{L}/{s}/{f}"
            if not os.path.exists(p):
                continue
            present = True
            for r in rd(p):
                ns = assign(key(r), r.get("fraud_type"))
                if "split" in r:
                    r["split"] = ns
                for k in ("audio", "audio_meta"):
                    if isinstance(r.get(k), str) and r[k].startswith(f"{L}/{s}/"):
                        r[k] = f"{L}/{ns}/" + r[k][len(f"{L}/{s}/"):]
                rows[ns].append(r)
        if present:
            texts[f] = rows
    # audio moves
    moves = []
    for s in SPLITS:
        for v in VARIANTS:
            for sub in ("audio", "audio_meta"):
                d = f"{REL}/{L}/{s}/{v}/{sub}"
                if not os.path.isdir(d):
                    continue
                for fn in sorted(os.listdir(d)):
                    ns = assign(fn.split(".")[0])
                    if ns != s:
                        moves.append((f"{d}/{fn}", f"{REL}/{L}/{ns}/{v}/{sub}/{fn}"))
    meta_rows = {}
    for f in ("meta/pairs.jsonl", "profiles/profiles.jsonl"):
        rs = rd(f"{REL}/{L}/{f}")
        for r in rs:
            r["split"] = assign(key(r), r.get("fraud_type"))
        meta_rows[f] = rs
    plan[L] = dict(new=new, texts=texts, moves=moves, meta=meta_rows)
    cnt = collections.Counter(new[p] for p in S["splits"][L]["train"] + S["splits"][L]["val"]
                              + S["splits"][L]["test"] + S["splits"][L]["test_unseen"])
    extra = {p: s for p, s in new.items() if all(p not in v for v in S["splits"][L].values())}
    print(f"[{L}] annotated pairs {dict(cnt)} | extras placed {collections.Counter(extra.values())}"
          f" | files to move {len(moves)} | calls rows per split "
          f"{ {s: len(texts['annotations/calls.jsonl'][s]) for s in SPLITS} }")

if not a.apply:
    print("dry run - nothing changed. Re-run with --apply.")
    sys.exit(0)

# ---------------------------------------------------------------- backup
os.makedirs(a.backup, exist_ok=False)
for L in LANGS:
    for s in SPLITS:
        for f in ROWFILES:
            p = f"{REL}/{L}/{s}/{f}"
            if os.path.exists(p):
                os.makedirs(os.path.dirname(f"{a.backup}/{L}/{s}/{f}"), exist_ok=True)
                shutil.copy2(p, f"{a.backup}/{L}/{s}/{f}")
    for f in ("meta/pairs.jsonl", "meta/splits.json", "meta/stats.json", "profiles/profiles.jsonl"):
        os.makedirs(os.path.dirname(f"{a.backup}/{L}/{f}"), exist_ok=True)
        shutil.copy2(f"{REL}/{L}/{f}", f"{a.backup}/{L}/{f}")
for f in ("README.md", "DATASHEET.md", "SCHEMA.md"):
    shutil.copy2(f"{REL}/{f}", f"{a.backup}/{f}")
with open(f"{a.backup}/moves.tsv", "w", encoding="utf-8") as fo:
    for L in LANGS:
        for src, dst in plan[L]["moves"]:
            fo.write(f"{os.path.relpath(src, ROOT)}\t{os.path.relpath(dst, ROOT)}\n")
print("backup ->", a.backup)

# ---------------------------------------------------------------- apply
for L in LANGS:
    P = plan[L]
    for src, dst in P["moves"]:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst):
            sys.exit(f"refusing to overwrite {dst}")
        os.rename(src, dst)
    for f, rows in P["texts"].items():
        for s in SPLITS:
            p = f"{REL}/{L}/{s}/{f}"
            os.makedirs(os.path.dirname(p), exist_ok=True)
            wr(p, rows[s])
    for f, rs in P["meta"].items():
        wr(f"{REL}/{L}/{f}", rs)
    sp = json.load(open(f"{REL}/{L}/meta/splits.json", encoding="utf-8"))
    sp["recipe"] = {
        "version": S["version"],
        "unit": "pair_id - both branches always share a split, because they hold a byte-identical four-turn prefix",
        "test_unseen": "every pair of 8 held-out fraud types, chosen as 5 whole mechanism families "
                       "with the lowest caller-text similarity to any training type",
        "unseen_families": S["unseen_families"],
        "held_out_types": S["unseen_types"],
        "seen_types": "each seen type split per type ~60/20/20 into train/val/test",
        "calibration": "100 benign calls of val (round-robin over types), listed in calibration_benign",
        "seed": S["seed"],
        "definition": "results/splits/family_holdout_v1.json (scripts/make_family_split.py)",
    }
    sp["assignment"] = dict(sorted(P["new"].items()))
    sp["calibration_benign"] = S["calibration_benign"][L]
    json.dump(sp, open(f"{REL}/{L}/meta/splits.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    st = json.load(open(f"{REL}/{L}/meta/stats.json", encoding="utf-8"))
    st["splits"] = {s: {"pairs": len(S["splits"][L][s]), "calls": 2 * len(S["splits"][L][s])} for s in SPLITS}
    st["held_out_types"] = S["unseen_types"]
    st["split_version"] = S["version"]
    json.dump(st, open(f"{REL}/{L}/meta/stats.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# ---------------------------------------------------------------- verify
bad = 0
for L in LANGS:
    for s in SPLITS:
        got = {r["pair_id"] for r in rd(f"{REL}/{L}/{s}/annotations/calls.jsonl")}
        if got != set(S["splits"][L][s]):
            print("MISMATCH", L, s); bad += 1
        types = {r["fraud_type"] for r in rd(f"{REL}/{L}/{s}/index.jsonl")}
        if (s == "test_unseen") != (types <= UNSEEN) or (s != "test_unseen" and types & UNSEEN):
            print("TYPE LEAK", L, s); bad += 1
        for r in rd(f"{REL}/{L}/{s}/index.jsonl"):
            for k in ("audio", "audio_meta"):
                if not os.path.exists(f"{REL}/{r[k]}"):
                    print("MISSING", r[k]); bad += 1
        for c in rd(f"{REL}/{L}/{s}/annotations/calls.jsonl"):
            if not os.path.exists(f"{REL}/{L}/{s}/{c['audio']['path']}"):
                print("MISSING", L, s, c["audio"]["path"]); bad += 1
print("verify:", "OK" if not bad else f"{bad} problems")
