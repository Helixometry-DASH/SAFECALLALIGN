# -*- coding: utf-8 -*-
"""Does the final bundle reproduce its two tested parts? Run after the FINAL=1 eval.

    envs/fraudgen/bin/python scripts/check_final.py --split test

  * decisions vs the stage-2 step-50 run (same code path; must agree on every turn,
    up to GPU nondeterminism, which shows up as a handful of p_none wobbles near 0.5)
  * words vs the stage-1b run, on turns where BOTH chose the same action (the advice is
    conditioned on the action, so only those turns are comparable)

A failure here means the final model is not the model the parts' numbers describe, and
its own row - not the parts' rows - is the one to report.
"""
import argparse, glob, json, os

REF_ACTION = {"test": "runs/eval_ETPA_stage_2_step50_test"}
REF_WORDS = {"test": "runs/eval_ETPA_stage_1b_SFT_advice_test",
             "test_unseen": "runs/eval_ETPA_stage_1b_SFT_advice_test_unseen"}


def load(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "s*.jsonl"))):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            for x in r["decisions"]:
                out[(r["id"], x["turn"])] = x
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--final", default="", help="default runs/eval_ETPA_final_<split>")
    a = ap.parse_args()
    fin = load(a.final or f"runs/eval_ETPA_final_{a.split}")
    if not fin:
        raise SystemExit("no final-model predictions found; run the FINAL=1 eval first")
    ok = True
    if a.split in REF_ACTION:
        ref = load(REF_ACTION[a.split])
        keys = [k for k in fin if k in ref]
        agree = sum(fin[k]["action"] == ref[k]["action"] for k in keys)
        dp = max((abs(fin[k]["p_none"] - ref[k]["p_none"]) for k in keys), default=0)
        print(f"decisions vs stage 2: {agree}/{len(keys)} turns agree, "
              f"max |dp_none| {dp:.5f}  (covers {len(keys)}/{len(fin)} turns)")
        ok &= len(keys) == len(fin) and agree >= 0.999 * len(keys)
    else:
        print(f"decisions vs stage 2: no stage-2 run on {a.split} to compare with; "
              "the final row IS the first stage-2 measurement on this split")
    ref = load(REF_WORDS[a.split])
    both = [k for k in fin if k in ref and fin[k]["action"] != "NONE"
            and fin[k]["action"] == ref[k]["action"]]
    same = sum(fin[k]["advice"] == ref[k]["advice"] for k in both)
    print(f"words vs stage 1b: {same}/{len(both)} identical where both chose the same "
          f"action")
    ok &= bool(both) and same >= 0.98 * len(both)
    print("PASS: the final bundle reproduces its tested parts" if ok
          else "*** CHECK FAILED - report the final row only, and investigate ***")


if __name__ == "__main__":
    main()
