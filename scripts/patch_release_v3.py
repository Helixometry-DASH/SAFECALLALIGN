# -*- coding: utf-8 -*-
"""Swap the v3 line-fixed en/ko/zh pairs into the release IN PLACE (splits unchanged).

For every CHANGED pair (out/v3_render/{L}_changes.json):
  * its dialogue rows in {split}/dialogues/{fraud,benign}.jsonl are replaced by the
    corrected rows (out/fix_v3/{L}_final.jsonl),
  * its audio + audio_meta are replaced by the re-rendered ones (out/v3_render/audio/{L}),
  * its rows in index.jsonl get the new duration,
  * its annotation rows (calls / preferences / trajectories) are REMOVED - they describe
    the old text - and the pair is listed in out/v3_render/{L}_reannotate.txt.
For every DROPPED pair: all of its files and rows are moved out of the release.
Everything replaced or removed is copied first to release_backup/v3/{L}/... - nothing is
deleted. Without --apply it only checks and prints what it would do.

    python scripts/patch_release_v3.py --langs en,ko,zh            # dry run
    python scripts/patch_release_v3.py --langs en,ko,zh --apply
"""
import argparse, glob, json, os, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REL = os.path.join(ROOT, "release", "SAFECALLALIGN")
BAK = os.path.join(ROOT, "release_backup", "v3")
SPLITS = ("train", "val", "test", "test_unseen")
VARS = ("fraud", "benign")


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []


def write_rows(path, rs):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def backup(src, L, apply):
    rel = os.path.relpath(src, os.path.join(REL, L))
    dst = os.path.join(BAK, L, rel)
    if apply and os.path.exists(src) and not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="en,ko,zh")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    problems = 0
    for L in a.langs.split(","):
        ch = json.load(open(os.path.join(ROOT, "out", "v3_render", f"{L}_changes.json")))
        changed, dropped = set(ch["changed"]), set(ch["dropped"])
        final = {}
        for r in rows(os.path.join(ROOT, "out", "fix_v3", f"{L}_final.jsonl")):
            final[(r["pair_id"], r["variant"])] = r
        split_of = {}
        for sp in SPLITS:
            for f in glob.glob(os.path.join(REL, L, sp, "fraud", "audio_meta", "*.json")):
                split_of[os.path.basename(f)[:-5]] = sp
        stage = os.path.join(ROOT, "out", "v3_render", "audio", L)
        # ---- checks first
        miss_split = sorted(p for p in changed | dropped if p not in split_of)
        miss_audio = sorted(f"{p}__{v}" for p in changed for v in VARS
                            if not os.path.exists(os.path.join(stage, f"{p}__{v}.flac")))
        miss_text = sorted(f"{p}__{v}" for p in changed for v in VARS if (p, v) not in final)
        bad_turns = []
        for p in changed:
            for v in VARS:
                mp = os.path.join(stage, f"{p}__{v}.json")
                if (p, v) in final and os.path.exists(mp):
                    m = json.load(open(mp, encoding="utf-8"))
                    if [t["text"] for t in m["turns"]] != [t["text"] for t in final[(p, v)]["turns"]]:
                        bad_turns.append(f"{p}__{v}")
        n_split = {sp: sum(1 for p in changed if split_of.get(p) == sp) for sp in SPLITS}
        d_split = {sp: sum(1 for p in dropped if split_of.get(p) == sp) for sp in SPLITS}
        print(f"[{L}] changed {len(changed)} by split {n_split}; dropped {len(dropped)} by split {d_split}")
        print(f"[{L}] checks: no split {len(miss_split)}, audio missing {len(miss_audio)} {miss_audio[:3]}, "
              f"text missing {len(miss_text)}, audio text != fixed text {len(bad_turns)} {bad_turns[:3]}")
        bad = miss_split or miss_audio or miss_text or bad_turns
        problems += bool(bad)
        if bad or not a.apply:
            continue
        # ---- apply
        for sp in SPLITS:
            base = os.path.join(REL, L, sp)
            todo_c = {p for p in changed if split_of.get(p) == sp}
            todo_d = {p for p in dropped if split_of.get(p) == sp}
            if not todo_c and not todo_d:
                continue
            for p in todo_c | todo_d:
                for v in VARS:
                    for sub, ext in (("audio", ".flac"), ("audio_meta", ".json")):
                        f = os.path.join(base, v, sub, p + ext)
                        backup(f, L, True)
                        if p in todo_d and os.path.exists(f):
                            os.remove(f)                       # a copy is in release_backup
                    if p in todo_c:
                        shutil.copy2(os.path.join(stage, f"{p}__{v}.flac"),
                                     os.path.join(base, v, "audio", p + ".flac"))
                        m = json.load(open(os.path.join(stage, f"{p}__{v}.json"), encoding="utf-8"))
                        m["audio"]["path"] = p + ".flac"
                        m["needs_reannotation"] = True
                        json.dump(m, open(os.path.join(base, v, "audio_meta", p + ".json"), "w",
                                          encoding="utf-8"), ensure_ascii=False, indent=1)
            for v in VARS:
                f = os.path.join(base, "dialogues", f"{v}.jsonl")
                backup(f, L, True)
                out = []
                for r in rows(f):
                    if r["pair_id"] in todo_d:
                        continue
                    out.append(final[(r["pair_id"], v)] if r["pair_id"] in todo_c else r)
                write_rows(f, out)
            f = os.path.join(base, "index.jsonl")
            backup(f, L, True)
            out = []
            for r in rows(f):
                if r["pair_id"] in todo_d:
                    continue
                if r["pair_id"] in todo_c:
                    m = json.load(open(os.path.join(stage, f"{r['pair_id']}__{r['variant']}.json")))
                    r["duration_ms"] = m["audio"]["duration_ms"]
                    r["needs_reannotation"] = True
                out.append(r)
            write_rows(f, out)
            for name in ("calls", "preferences", "trajectories"):
                f = os.path.join(base, "annotations", f"{name}.jsonl")
                if not os.path.exists(f):
                    continue
                backup(f, L, True)
                write_rows(f, [r for r in rows(f) if r.get("pair_id") not in (todo_c | todo_d)])
        open(os.path.join(ROOT, "out", "v3_render", f"{L}_reannotate.txt"), "w").write(
            "\n".join(sorted(changed)) + "\n")
        print(f"[{L}] APPLIED; backups in {os.path.join(BAK, L)}")
    if problems:
        raise SystemExit(f"{problems} language(s) failed the checks - nothing applied for them")
    print("dry run only - rerun with --apply" if not a.apply else "done")


if __name__ == "__main__":
    main()
