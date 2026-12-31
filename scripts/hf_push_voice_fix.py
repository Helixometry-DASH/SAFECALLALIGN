# -*- coding: utf-8 -*-
"""Push the same-voice fix (scripts/fix_same_voice.py) to the HF dataset.

    HF_TOKEN=$(cat /home/girish/hf_cache/token) python scripts/hf_push_voice_fix.py

1. The re-voiced calls (flac + audio_meta, every audio_meta carrying "voice_fix"), in chunked
   commits. Idempotent: a chunk whose files already match the hub (by size / LFS sha256)
   is skipped, so a broken run is resumed by running it again.
2. One commit with every per-split text file, meta/stats.json and DATASHEET.md.
Previous versions stay in the repo's git history. _backup_same_voice/ is never uploaded.
"""
import argparse, glob, hashlib, json, os, time
from huggingface_hub import HfApi, CommitOperationAdd

REL = "/media/mainNAS/DATASET/SAFECallAlign"
REPO = "ggirishg/SafeCallAlign"
LANGS = ["en", "zh", "ko", "hi", "hi-en"]
SPLITS = ("train", "val", "test", "test_unseen")
TEXT = ["index.jsonl", "annotations/calls.jsonl"]

ap = argparse.ArgumentParser()
ap.add_argument("--chunk", type=int, default=400, help="calls per commit (2 files each)")
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()
api = HfApi(token=os.environ["HF_TOKEN"])
assert api.whoami()["name"] == "ggirishg"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


calls = []
for L in LANGS:
    for p in sorted(glob.glob(f"{REL}/{L}/*/*/audio_meta/*.json")):
        with open(p, encoding="utf-8") as f:
            m = json.load(f)
            if "voice_fix" not in m and "turn_repair" not in m:   # re-voiced or re-rendered turn
                continue
        flac = p.replace("/audio_meta/", "/audio/")[:-5] + ".flac"
        assert os.path.exists(flac), flac
        calls.append((os.path.relpath(flac, REL), os.path.relpath(p, REL)))
print(f"{len(calls)} re-voiced calls", flush=True)

for i in range(0, len(calls), a.chunk):
    part = calls[i:i + a.chunk]
    # skip a chunk already pushed: compare the flac sha256 with the hub's LFS pointer
    infos = {x.path: x for x in api.get_paths_info(REPO, [f for c in part for f in c], repo_type="dataset")}
    todo = []
    for flac, meta in part:
        fi, mi = infos.get(flac), infos.get(meta)
        same_f = fi is not None and fi.lfs is not None and fi.lfs.sha256 == sha256(os.path.join(REL, flac))
        same_m = mi is not None and mi.size == os.path.getsize(os.path.join(REL, meta))
        if not (same_f and same_m):
            todo.append((flac, meta))
    if not todo:
        print(f"chunk {i}: already on the hub", flush=True)
        continue
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=os.path.join(REL, f)) for c in todo for f in c]
    if a.dry:
        print(f"chunk {i}: would upload {len(ops)} files", flush=True)
        continue
    for t in range(6):
        try:
            api.create_commit(REPO, repo_type="dataset", operations=ops,
                              commit_message=f"Different voices for caller and callee: re-voiced callee, "
                                             f"calls {i + 1}-{i + len(part)} of {len(calls)}")
            break
        except Exception as e:                       # transient hub errors
            print("retry", t, repr(e)[:300], flush=True)
            time.sleep(30 * (t + 1))
    else:
        raise SystemExit("commit failed")
    print(f"pushed {min(i + a.chunk, len(calls))}/{len(calls)} ({len(todo)} calls in this commit)", flush=True)

ops = []
for L in LANGS:
    for s in SPLITS:
        for f in TEXT:
            ops.append(CommitOperationAdd(f"{L}/{s}/{f}", os.path.join(REL, L, s, f)))
    ops.append(CommitOperationAdd(f"{L}/meta/stats.json", os.path.join(REL, L, "meta", "stats.json")))
ops.append(CommitOperationAdd("DATASHEET.md", os.path.join(REL, "DATASHEET.md")))
if a.dry:
    print(f"text commit: would upload {len(ops)} files")
else:
    api.create_commit(REPO, repo_type="dataset", operations=ops,
                      commit_message="Different voices for caller and callee: updated index, calls, "
                                     "stats (timings re-measured) and datasheet")
    print("text files committed", flush=True)
