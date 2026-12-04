# -*- coding: utf-8 -*-
"""Concatenate the shards into one language file, without inventing pairs.

A profile may appear more than once in the profiles file - 83 of the 2,145 English
profiles share a profile_id - so a pair_id can legitimately repeat, and the repeats are
suffixed _b, _c. The cap is what stops that from becoming a licence to duplicate: a
profile_id that occurs twice in the profiles file may hold at most two pairs, however
many the shards produced.

That cap exists because a retry pass regenerated profiles that already had pairs and took
the total to 110% of the profiles. The cause was stripping the suffix with
.split("_b")[0], which also truncates any profile_id that CONTAINS "_b" - so nearly every
profile read as unfinished. Suffixes are stripped with an anchored pattern here.
"""
import collections, glob, json, os, re, sys

SUFFIX = re.compile(r"_(?:[b-z])$")      # only a trailing single-letter suffix

def base(pid):
    return SUFFIX.sub("", pid)

def main():
    lang, shard_glob, out = sys.argv[1], sys.argv[2], sys.argv[3]
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    allow = collections.Counter(
        json.loads(l)["profile_id"]
        for l in open(os.path.join(here, "out", "profiles", f"{lang}.jsonl"),
                      encoding="utf-8"))

    rows = []
    for f in sorted(glob.glob(shard_glob)):
        rows += [json.loads(l) for l in open(f, encoding="utf-8")]

    byid = collections.defaultdict(list)
    for r in rows:
        byid[base(r["pair_id"])].append(r)

    kept, dropped = [], 0
    for pid, rs in byid.items():
        fr = [r for r in rs if r["variant"] == "fraud"]
        be = [r for r in rs if r["variant"] == "benign"]
        cap = allow.get(pid, 0)
        n = min(len(fr), len(be), cap)
        dropped += min(len(fr), len(be)) - n
        for k in range(n):
            sfx = "" if k == 0 else "_" + chr(ord("b") + k - 1)
            for r in (fr[k], be[k]):
                r["pair_id"] = pid + sfx
                r["id"] = f"{pid}{sfx}__{r['variant']}"
                kept.append(r)

    with open(out, "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    ids = collections.Counter(r["pair_id"] for r in kept)
    P = collections.defaultdict(dict)
    for r in kept:
        P[r["pair_id"]][r["variant"]] = r
    full = list(P.values())
    n_prof = sum(allow.values())
    pre = sum(1 for p in full if all(x["text"] == y["text"]
              for x, y in zip(p["fraud"]["turns"][:4], p["benign"]["turns"][:4])))
    eq = sum(1 for p in full if p["fraud"]["n_turns"] == p["benign"]["n_turns"])
    print(f"{len(kept)} records, {len(ids)} pairs of {n_prof} profiles "
          f"({100*len(ids)/n_prof:.1f}%)")
    print(f"surplus pairs dropped by the cap: {dropped}")
    print(f"every pair has exactly 2 records: {all(v == 2 for v in ids.values())}")
    print(f"identical prefix {pre}/{len(full)}   equal length {eq}/{len(full)}")
    print(f"fraud types {len(set(p['fraud']['fraud_type'] for p in full))}/39")

if __name__ == "__main__":
    main()
