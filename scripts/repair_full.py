#!/usr/bin/env python
"""Stage 3, class A: repairs that are deterministic text transforms.

These need no model and no regeneration, so they are applied to the assembled dataset
in place of being generated again. Nothing here may change what a line MEANS - only how
it is written - and each repair verifies that for every record it touches.

  digits   A bare run of 7+ digits is read by TTS as one cardinal number: "case
           89210547" becomes "case eighty-nine million ...". 11.9% of the full run's
           pairs carry one. Amounts are left alone, and the check below refuses to write
           a record whose digit sequence changed.

out/dialogues_full/parts/ is never touched, so re-running scripts/assemble_full.py
restores the unrepaired text.

    python scripts/repair_full.py --dir out/dialogues_full            # report only
    python scripts/repair_full.py --dir out/dialogues_full --apply
"""
import argparse, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from role_guards import regroup_long_digits                       # noqa: E402

DIGITS = re.compile(r"\D+")


def digits_of(t):
    return DIGITS.sub("", t or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="out/dialogues_full")
    ap.add_argument("--langs", nargs="+",
                    default="en zh ko hi id es vi pt hi-en ko-en".split())
    ap.add_argument("--apply", action="store_true",
                    help="write the repaired files; otherwise only report")
    args = ap.parse_args()

    grand_t = grand_r = 0
    refused = []
    print(f"{'lang':7}{'records':>9}{'turns fixed':>13}{'records touched':>17}")
    for lang in args.langs:
        src = os.path.join(args.dir, f"{lang}.jsonl")
        if not os.path.isfile(src):
            print(f"{lang:7} (no file)"); continue
        rows = [json.loads(l) for l in open(src, encoding="utf-8")]
        n_turn = n_rec = 0
        for r in rows:
            touched = False
            for t in r["turns"]:
                new = regroup_long_digits(t["text"])
                if new == t["text"]:
                    continue
                # only spacing may differ: same digits, in the same order
                if digits_of(new) != digits_of(t["text"]):
                    refused.append((lang, r["pair_id"], t["text"][:70]))
                    continue
                t["text"] = new
                n_turn += 1
                touched = True
            n_rec += touched
        grand_t += n_turn; grand_r += n_rec
        print(f"{lang:7}{len(rows):>9}{n_turn:>13}{n_rec:>17}")
        if args.apply:
            with open(src, "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{grand_t} turns in {grand_r} records"
          + ("  WRITTEN" if args.apply else "  (dry run, nothing written)"))
    if refused:
        print(f"\nREFUSED {len(refused)} turns whose digits would have changed:")
        for lang, pid, tx in refused[:10]:
            print(f"  [{lang}] {pid}: {tx}")
        return 1
    print("every repaired turn kept its digit sequence unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
