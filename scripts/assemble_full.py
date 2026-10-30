#!/usr/bin/env python
"""Assemble the chunked full run into one file per language, with unique pair_ids.

out/profiles/<lang>.jsonl reuses profile_ids for genuinely DIFFERENT scenarios - 83 in
en, 147 in hi - and pair_id and id are both derived from profile_id, so the primary key
that joins the two siblings collides. USCIS/$1,200 and CBP/$500 are both
en_immigration_embassy_0022.

The dialogues themselves are sound: each record carries its own profile fields, and the
siblings are written fraud-then-benign consecutively within a chunk, so the i-th fraud
and the i-th benign under one pair_id are each other's twin. This re-IDs the second and
later occurrences rather than dropping anything, keeping each pair together, and fails
loudly if that assumption does not hold.

Chunks are concatenated in OFFSET order so the output follows the profile list.

    python scripts/assemble_full.py --dir out/dialogues_full
"""
import argparse, collections, glob, json, os, re, sys

SUFFIX = "_b c d e f g h".split()          # 2nd occurrence -> _b, 3rd -> _c, ...


def chunk_files(parts, lang):
    got = []
    for d in glob.glob(os.path.join(parts, f"{lang}.*")):
        m = re.fullmatch(re.escape(lang) + r"\.(\d+)", os.path.basename(d))
        f = os.path.join(d, f"{lang}.jsonl")
        if m and os.path.isfile(f):
            got.append((int(m.group(1)), f))
    return [f for _, f in sorted(got)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="out/dialogues_full")
    ap.add_argument("--langs", nargs="+",
                    default="en zh ko hi id es vi pt hi-en ko-en".split())
    args = ap.parse_args()
    parts = os.path.join(args.dir, "parts")
    grand = reid = 0
    bad = []

    for lang in args.langs:
        files = chunk_files(parts, lang)
        if not files:
            print(f"{lang:7} no chunks, skipped")
            continue
        rows = []
        for f in files:
            with open(f, encoding="utf-8") as fh:
                rows.extend(json.loads(l) for l in fh)

        # how many times each pair_id appears, so a unique one is left untouched
        seen = collections.Counter(r["pair_id"] for r in rows)
        nth = collections.Counter()
        out, n_reid = [], 0
        for r in rows:
            pid = r["pair_id"]
            if seen[pid] > 2:                      # more than one pair under this id
                # fraud opens each pair, so a fraud record starts the next occurrence
                if r["variant"] == "fraud":
                    nth[pid] += 1
                k = nth[pid]
                if k > 1:
                    sfx = SUFFIX[min(k - 2, len(SUFFIX) - 1)]
                    new = f"{pid}{sfx}"
                    r["pair_id"] = new
                    r["id"] = f"{new}__{r['variant']}"
                    n_reid += 1
            out.append(r)

        # every pair_id must now hold exactly one fraud and one benign
        chk = collections.defaultdict(collections.Counter)
        for r in out:
            chk[r["pair_id"]][r["variant"]] += 1
        broken = {k: dict(v) for k, v in chk.items()
                  if v["fraud"] != 1 or v["benign"] != 1}
        if broken:
            bad.append((lang, len(broken), list(broken.items())[:3]))

        dst = os.path.join(args.dir, f"{lang}.jsonl")
        with open(dst, "w", encoding="utf-8") as fh:
            for r in out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        grand += len(out); reid += n_reid
        print(f"{lang:7}{len(files)} chunks  {len(out):6} records  "
              f"{len(chk):6} pair_ids  {n_reid:4} re-ided"
              + ("  !! BROKEN" if broken else ""))

    print(f"\ntotal {grand} records, {reid} re-ided")
    if bad:
        print("\nPAIR INTEGRITY FAILED - not safe to use:")
        for lang, n, ex in bad:
            print(f"  {lang}: {n} pair_ids are not exactly 1 fraud + 1 benign; e.g. {ex}")
        return 1
    print("every pair_id holds exactly one fraud and one benign record")
    return 0


if __name__ == "__main__":
    sys.exit(main())
