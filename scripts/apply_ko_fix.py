# -*- coding: utf-8 -*-
"""Apply out/fix_ko/fixed.json (scripts/fix_ko_text.py) to the Korean corpus.

    envs/fraudgen/bin/python scripts/apply_ko_fix.py render   # 1. new audio for changed calls
    envs/fraudgen/bin/python scripts/apply_ko_fix.py text     # 2. dialogue files (backed up)
    envs/fraudgen/bin/python scripts/apply_ko_fix.py stage    # 3. release audio -> staging, new renders in
    (then build_release.py --lang ko --move, and `verify`)
    envs/fraudgen/bin/python scripts/apply_ko_fix.py verify   # 4. splits unchanged, text + audio consistent

Nothing is deleted: every file replaced is first moved to out/fix_ko/backup/.
The pair set is unchanged, so build_release's seeded split assignment reproduces the
same splits; `verify` checks that against the saved splits.json.
"""
import json, os, random, shutil, sys, glob, collections

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "out/fix_ko")
BK = os.path.join(FIX, "backup")
REL = os.path.join(ROOT, "release/SAFECALLALIGN/ko")
STAGE = os.path.join(ROOT, "out/verification/audio/ko")
EXCL = {"ko_kidnapping_0051", "ko_card_pickup_courier_0052"}


def fixed_records(path):
    fixed = json.load(open(os.path.join(FIX, "fixed.json"), encoding="utf-8"))
    out, changed = [], set()
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        for i, t in enumerate(r["turns"]):
            k = f"{r['id']}#{i}"
            if k in fixed and fixed[k] != t["text"]:
                t["text"] = fixed[k]
                changed.add((r["pair_id"], r["variant"]))
        out.append(r)
    return out, changed


def backup(path):
    rel = os.path.relpath(path, ROOT)
    dst = os.path.join(BK, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        shutil.copy2(path, dst)


def render():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import synth_audio as S
    recs, changed = fixed_records(os.path.join(ROOT, "out/dialogues_v59/ko.jsonl"))
    out = os.path.join(FIX, "audio")
    os.makedirs(out, exist_ok=True)
    todo = [r for r in recs if (r["pair_id"], r["variant"]) in changed
            and r["pair_id"] not in EXCL
            and not os.path.exists(os.path.join(out, f"{r['pair_id']}__{r['variant']}.flac"))]
    print(f"[render] {len(changed)} calls changed, {len(todo)} still to render", flush=True)
    import concurrent.futures as cf, time
    def one(r):
        rng = random.Random(f"0:ko:{r['pair_id']}:{r['variant']}")   # same seed as the original
        for attempt in range(4):
            try:
                return S.render(r, "ko", out, rng)
            except Exception as e:                           # noqa: BLE001
                err = e
                time.sleep(5 * (attempt + 1))
                rng = random.Random(f"0:ko:{r['pair_id']}:{r['variant']}")
        raise err
    bad = 0
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(one, r): r for r in todo}
        for f in cf.as_completed(futs):
            try:
                f.result()
            except Exception as e:                           # noqa: BLE001
                bad += 1
                print(f"[render] FAILED {futs[f]['id']}: {e}", flush=True)
    print(f"[render] done, {bad} failed")


def text():
    for p in ("out/dialogues_v59/ko.jsonl", "out/verification/ko.jsonl"):
        path = os.path.join(ROOT, p)
        recs, changed = fixed_records(path)
        backup(path)
        with open(path, "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[text] {p}: {len(changed)} calls updated (backup in {BK})")


def stage():
    """Release audio back to staging; changed calls take the new render."""
    new = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(FIX, "audio", "*.flac"))}
    moved = replaced = 0
    for sp in ("train", "val", "test", "test_unseen"):
        for var in ("fraud", "benign"):
            for fl in glob.glob(os.path.join(REL, sp, var, "audio", "*.flac")):
                pid = os.path.basename(fl)[:-5]
                stem = f"{pid}__{var}"
                meta = os.path.join(REL, sp, var, "audio_meta", f"{pid}.json")
                if stem in new:
                    for src in (fl, meta):          # old render kept in the backup
                        dst = os.path.join(BK, "old_audio", os.path.basename(src)
                                           .replace(pid, stem, 1))
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        shutil.move(src, dst)
                    for ext in (".flac", ".json"):
                        shutil.move(os.path.join(FIX, "audio", stem + ext),
                                    os.path.join(STAGE, stem + ext))
                    replaced += 1
                else:
                    shutil.move(fl, os.path.join(STAGE, stem + ".flac"))
                    shutil.move(meta, os.path.join(STAGE, stem + ".json"))
                    moved += 1
    print(f"[stage] {moved} calls moved back unchanged, {replaced} replaced by new renders")


def verify():
    old = json.load(open(os.path.join(BK, "release/SAFECALLALIGN/ko/meta/splits.json")))
    now = json.load(open(os.path.join(REL, "meta/splits.json")))
    print("[verify] splits identical:", old == now)
    fixed = json.load(open(os.path.join(FIX, "fixed.json"), encoding="utf-8"))
    import re
    HAN = re.compile(r"[一-鿿぀-ヿ]")
    n = han = mism = 0
    for sp in ("train", "val", "test", "test_unseen"):
        for l in open(os.path.join(REL, sp, "index.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            m = json.load(open(os.path.join(ROOT, "release/SAFECALLALIGN", r["audio_meta"])))
            for t, mt in zip(r["turns"], m["turns"]):
                n += 1
                han += bool(HAN.search(t["text"]))
                mism += t["text"] != mt["text"]
    nflac = len(glob.glob(os.path.join(REL, "*", "*", "audio", "*.flac")))
    print(f"[verify] {n} turns: {han} still contain Han/Kana, {mism} index/meta text mismatches;"
          f" {nflac} audio files")


if __name__ == "__main__":
    {"render": render, "text": text, "stage": stage, "verify": verify}[sys.argv[1]]()
