#!/usr/bin/env python
"""Score every pair, then emit the clean dataset.

Dropping a pair is not free, so this does three things instead of one:

  1. writes a `quality` block onto EVERY record in the source directory - the defect
     list for its pair, identical on both siblings because a defect belongs to the pair.
     Nothing is lost and any subset can be re-derived without rerunning the checks.
  2. writes out/dialogues_clean - only pairs with an empty defect list.
  3. writes out/dialogues_clean_balanced - the same, truncated to the smallest
     language's count so per-language numbers are equal. A multilingual benchmark whose
     languages have different sizes cannot be compared across them, and the strict
     filter leaves hi-en at 1,408 against zh's 2,092.

outcome_mismatch (compliance_level != outcome_target) is recorded but is NOT a defect:
the judge observing a different outcome than the profile planned is a valid record, just
not the row to pick when filtering on outcome_target. It is 23% of pairs, so treating it
as a defect would cut the corpus to 70%.

    python scripts/finalise_dataset.py
    python scripts/finalise_dataset.py --write
"""
import argparse, collections, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qc_dialogues as q                                        # noqa: E402
from ask_vocab import ANY_ASK, asks_unsafely                    # noqa: E402
from hinglish_lex import nonwords                               # noqa: E402

LANGS = "en zh ko hi id es vi pt hi-en ko-en".split()


def defects(f, b, lang):
    """The defect list for one pair. Empty means clean."""
    out = []
    fk = f["divergence_turn"]
    post = [t["text"] for i, t in enumerate(f["turns"])
            if t["speaker"] == "caller" and i >= fk]
    if not any(asks_unsafely(x, ANY_ASK, fraud=True) for x in post):
        out.append("fraud_no_ask")                 # no risk node realised, so no T_h
    if lang == "hi-en":
        allow = (f.get("caller_name"), f.get("callee_name"),
                 f.get("impersonated_entity"))
        if any(nonwords(t["text"], allow) for t in f["turns"] + b["turns"]):
            out.append("hinglish_nonword")
    ent = (f.get("impersonated_entity") or "").split("(")[0].strip()
    if ent and ent.lower() not in " ".join(t["text"] for t in f["turns"]).lower():
        out.append("entity_unnamed")
    if f.get("matched_intended") is False and f.get("compliance_level") == "full":
        out.append("action_drift")
    if any(q.long_digit_run(t["text"]) or q.tts_unsafe(t["text"])
           for t in f["turns"] + b["turns"]):
        out.append("tts_unsafe")
    if any(asks_unsafely(t["text"], q.LEAK)
           for i, t in enumerate(b["turns"])
           if t["speaker"] == "caller" and i > 0):
        out.append("benign_unsafe_ask")            # the one that must never happen
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="out/dialogues_full_repaired")
    ap.add_argument("--clean", default="out/dialogues_clean")
    ap.add_argument("--balanced", default="out/dialogues_clean_balanced")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    scored, kept, tally = {}, {}, collections.Counter()
    for lang in LANGS:
        rows = [json.loads(l) for l in
                open(os.path.join(args.src, f"{lang}.jsonl"), encoding="utf-8")]
        pairs = collections.defaultdict(dict)
        for r in rows:
            pairs[r["pair_id"]][r["variant"]] = r
        good = []
        for pid, pr in pairs.items():
            f, b = pr.get("fraud"), pr.get("benign")
            if not f or not b:
                tally["incomplete_pair"] += 1
                continue
            d = defects(f, b, lang)
            mism = f.get("compliance_level") != f.get("outcome_target")
            for rec in (f, b):
                rec["quality"] = {"defects": d, "clean": not d,
                                  "outcome_mismatch": mism}
            for x in d:
                tally[x] += 1
            if not d:
                good.append(pid)
        scored[lang] = (rows, pairs)
        kept[lang] = good

    floor = min(len(v) for v in kept.values())
    print(f"{'lang':8}{'pairs':>8}{'clean':>8}{'%':>7}{'balanced':>10}")
    for lang in LANGS:
        n = len(scored[lang][1])
        print(f"{lang:8}{n:>8}{len(kept[lang]):>8}{100*len(kept[lang])/n:>6.1f}%{floor:>10}")
    tot = sum(len(v) for v in kept.values())
    print(f"{'TOTAL':8}{21450:>8}{tot:>8}{100*tot/21450:>6.1f}%{floor*len(LANGS):>10}")
    print("\ndefects counted:")
    for k, v in tally.most_common():
        print(f"  {v:6}  {k}")

    if not args.write:
        print("\n(dry run: nothing written. --write to emit)")
        return 0

    for out, limit in ((args.clean, None), (args.balanced, floor)):
        os.makedirs(out, exist_ok=True)
        n = 0
        for lang in LANGS:
            rows, pairs = scored[lang]
            ids = kept[lang][:limit] if limit else kept[lang]
            keep = set(ids)
            with open(os.path.join(out, f"{lang}.jsonl"), "w", encoding="utf-8") as fh:
                for r in rows:
                    if r["pair_id"] in keep:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                        n += 1
        print(f"wrote {out}: {n} records")

    # the quality block goes back onto the source, so nothing is lost
    for lang in LANGS:
        rows, _ = scored[lang]
        with open(os.path.join(args.src, f"{lang}.jsonl"), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"tagged every record in {args.src} with its pair's quality block")
    return 0


if __name__ == "__main__":
    sys.exit(main())
