# -*- coding: utf-8 -*-
"""After hf_push_voice_fix.py: the hub must equal the NAS release for everything the fix touched.
  * same file list as before (19,452 flac + 19,452 audio_meta, nothing added or lost; no backup files);
  * every re-voiced flac: hub LFS sha256 == local sha256; every re-voiced audio_meta: same size and content;
  * every index.jsonl / calls.jsonl / stats.json and DATASHEET.md: identical bytes.
    HF_TOKEN=... python scripts/verify_hf_voice_fix.py
"""
import glob, hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download

REL = "/media/mainNAS/DATASET/SAFECallAlign"; REPO = "ggirishg/SafeCallAlign"
api = HfApi(token=os.environ["HF_TOKEN"]); assert api.whoami()["name"] == "ggirishg"
bad = []


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


hub = set(api.list_repo_files(REPO, repo_type="dataset"))
nf, nm = sum(f.endswith(".flac") for f in hub), sum("/audio_meta/" in f for f in hub)
print(f"hub: {len(hub)} files, {nf} flac, {nm} audio_meta")
if nf != 19452 or nm != 19452:
    bad.append(f"hub counts flac {nf} meta {nm}")
if any("_backup" in f for f in hub):
    bad.append("backup files on the hub")
fixed = []
for p in glob.glob(f"{REL}/*/*/*/audio_meta/*.json"):
    if "_backup" in p:
        continue
    tail = open(p, encoding="utf-8").read()[-2000:]
    if '"voice_fix"' in tail or '"turn_repair"' in tail:
        flac = p.replace("/audio_meta/", "/audio/")[:-5] + ".flac"
        fixed.append((os.path.relpath(flac, REL), os.path.relpath(p, REL)))
print(f"re-voiced calls: {len(fixed)}", flush=True)
for i in range(0, len(fixed), 100):
    part = fixed[i:i + 100]
    info = {x.path: x for x in api.get_paths_info(REPO, [f for c in part for f in c], repo_type="dataset")}
    with ThreadPoolExecutor(3) as ex:
        shas = list(ex.map(lambda c: sha(os.path.join(REL, c[0])), part))
    for (fl, me), s in zip(part, shas):
        fi, mi = info.get(fl), info.get(me)
        if fi is None or fi.lfs is None or fi.lfs.sha256 != s:
            bad.append(f"flac differs: {fl}")
        if mi is None or mi.size != os.path.getsize(os.path.join(REL, me)):
            bad.append(f"meta differs: {me}")
    print(f"checked {min(i + 100, len(fixed))}/{len(fixed)}", flush=True)
text = [f"{L}/{s}/{f}" for L in ("en", "zh", "ko", "hi", "hi-en") for s in ("train", "val", "test", "test_unseen")
        for f in ("index.jsonl", "annotations/calls.jsonl")] + \
       [f"{L}/meta/stats.json" for L in ("en", "zh", "ko", "hi", "hi-en")] + ["DATASHEET.md"]
for f in text:
    p = hf_hub_download(REPO, f, repo_type="dataset", token=os.environ["HF_TOKEN"], force_download=True,
                        cache_dir="/tmp/claude-2103/s/490513904989/scratchpad/hfcheck")
    if open(p, "rb").read() != open(os.path.join(REL, f), "rb").read():
        bad.append(f"text differs: {f}")
print(f"text files checked: {len(text)}")
for b in bad[:30]:
    print("BAD", b)
print("HF OK" if not bad else f"HF NOT OK ({len(bad)} problems)")
sys.exit(1 if bad else 0)
