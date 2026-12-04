# -*- coding: utf-8 -*-
"""Mirror the family-holdout re-split of release/SAFECALLALIGN to the HF dataset.

    HF_TOKEN=... python scripts/hf_push_family_split.py --moves release_backup/release_split_v1_YYYYMMDD/moves.tsv

1. Moves, in chunked commits: .flac (LFS) are copied server-side, small .json audio_meta are
   uploaded from their new local path; the old path is removed in the same commit.
   Idempotent: moves whose destination already exists on the hub are skipped.
2. One final commit uploads every split-dependent text file + docs (README from docs/HF_README.md).
Previous versions stay in the repo's git history.
"""
import argparse, os, time
from huggingface_hub import HfApi, CommitOperationAdd, CommitOperationCopy, CommitOperationDelete

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL = os.path.join(ROOT, "release", "SAFECALLALIGN")
REPO = "ggirishg/SafeCallAlign"
LANGS = ["en", "zh", "ko", "hi", "hi-en"]
SPLITS = ("train", "val", "test", "test_unseen")
TEXT = ["index.jsonl", "annotations/calls.jsonl", "annotations/preferences.jsonl",
        "annotations/trajectories.jsonl", "dialogues/fraud.jsonl", "dialogues/benign.jsonl"]

ap = argparse.ArgumentParser()
ap.add_argument("--moves", required=True)
ap.add_argument("--chunk", type=int, default=1500)
a = ap.parse_args()
api = HfApi(token=os.environ["HF_TOKEN"])
assert api.whoami()["name"] == "ggirishg"
rel = lambda p: os.path.relpath(os.path.join(ROOT, p), REL)

hub = set(api.list_repo_files(REPO, repo_type="dataset"))
moves = []
for line in open(a.moves, encoding="utf-8"):
    s, d = line.rstrip("\n").split("\t")
    s, d = rel(s), rel(d)
    if s.endswith(".v1"):
        continue                                    # never published
    if d in hub and s not in hub:
        continue                                    # already done
    if s not in hub:
        raise SystemExit(f"source not on hub: {s}")
    moves.append((s, d))
print(f"{len(moves)} moves to do", flush=True)

for i in range(0, len(moves), a.chunk):
    ops = []
    for s, d in moves[i:i + a.chunk]:
        if s.endswith(".flac"):
            ops.append(CommitOperationCopy(src_path_in_repo=s, path_in_repo=d))
        else:
            ops.append(CommitOperationAdd(path_in_repo=d, path_or_fileobj=os.path.join(REL, d)))
        ops.append(CommitOperationDelete(path_in_repo=s))
    for t in range(5):
        try:
            api.create_commit(REPO, repo_type="dataset", operations=ops,
                              commit_message=f"Family-holdout split: move files {i}-{i + len(ops) // 2}")
            break
        except Exception as e:                          # transient hub errors
            print("retry", t, repr(e)[:300], flush=True); time.sleep(30 * (t + 1))
    else:
        raise SystemExit("commit failed")
    print(f"moved {min(i + a.chunk, len(moves))}/{len(moves)}", flush=True)

ops = []
for L in LANGS:
    for s in SPLITS:
        for f in TEXT:
            ops.append(CommitOperationAdd(f"{L}/{s}/{f}", os.path.join(REL, L, s, f)))
    for f in ("meta/pairs.jsonl", "meta/splits.json", "meta/stats.json", "profiles/profiles.jsonl"):
        ops.append(CommitOperationAdd(f"{L}/{f}", os.path.join(REL, L, f)))
ops.append(CommitOperationAdd("README.md", os.path.join(ROOT, "docs", "HF_README.md")))
for f in ("DATASHEET.md", "SCHEMA.md"):
    ops.append(CommitOperationAdd(f, os.path.join(REL, f)))
api.create_commit(REPO, repo_type="dataset", operations=ops,
                  commit_message="Family-holdout split: unseen = 5 whole fraud families (8 types); "
                                 "re-partitioned annotations, index, meta and docs")
print("text files + docs committed", flush=True)

# check: hub audio layout == local audio layout
hub = set(api.list_repo_files(REPO, repo_type="dataset"))
loc = set()
for d, _, fs in os.walk(REL):
    if ".cache" in d:
        continue
    for f in fs:
        r = os.path.relpath(os.path.join(d, f), REL)
        if "/audio" in r and not r.endswith(".v1"):
            loc.add(r)
hubaudio = {x for x in hub if "/audio" in x}
print("hub audio == local audio:", hubaudio == loc, len(hubaudio), len(loc))
