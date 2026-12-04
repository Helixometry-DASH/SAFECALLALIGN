# -*- coding: utf-8 -*-
"""How much is there for stage 2 to win? Read it off the reference cache, before training.

DPO's gradient is proportional to sigmoid(-beta * margin): where the reference policy
already ranks chosen above rejected by a wide margin, the loss is saturated and the
update is ~0. So a cache of reference margins tells you, for free and before spending
GPU hours, which of the three objectives can still move and which are already solved.

A high starting accuracy is not good news. It means stage 1 already satisfies that
comparison and stage 2 will mostly reinforce it - and reinforcing a saturated
preference is how DPO drifts without improving anything measurable.
"""
import argparse, collections, glob, json, math, statistics as st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="runs/etpa_dpo/ref_train.jsonl")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--hard-threshold", type=float, default=1.0,
                    help="margins below this are where the gradient actually lives")
    a = ap.parse_args()

    rows = []
    for p in sorted(glob.glob(a.cache) + glob.glob(a.cache + ".rank*")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"no cache rows at {a.cache}[.rank*]")

    by = collections.defaultdict(list)
    for r in rows:
        by[r["tag"]].append(r["ref_chosen"] - r["ref_rejected"])
    by["ALL"] = [r["ref_chosen"] - r["ref_rejected"] for r in rows]

    print(f"reference-margin analysis over {len(rows)} cached units  (beta={a.beta})\n")
    print(f"{'objective':12} {'n':>6} {'already':>8} {'median':>8} {'mean':>8} "
          f"{'hard':>7} {'satur.':>7}  interpretation")
    for tag in ("traj", "event", "contrast", "ALL"):
        m = by.get(tag) or []
        if not m:
            continue
        acc = sum(1 for x in m if x > 0) / len(m)
        hard = sum(1 for x in m if x < a.hard_threshold) / len(m)
        # mean gradient scale: d/dmargin of -log sigmoid(beta*margin) is
        # -beta*sigmoid(-beta*margin); report the sigmoid factor alone
        g = st.mean(1.0 / (1.0 + math.exp(min(60.0, a.beta * x))) for x in m)
        sat = sum(1 for x in m if 1.0 / (1.0 + math.exp(min(60.0, a.beta * x))) < 0.05
                  ) / len(m)
        note = ("mostly solved - little to gain" if acc > 0.95 and hard < 0.3
                else "real headroom" if acc < 0.85 or hard > 0.5
                else "partial headroom")
        print(f"{tag:12} {len(m):>6} {acc:>8.3f} {st.median(m):>8.2f} "
              f"{st.mean(m):>8.2f} {hard:>7.3f} {sat:>7.3f}  {note}")
    print(f"\n  already = fraction the stage-1 reference ALREADY ranks correctly")
    print(f"  hard    = fraction with margin < {a.hard_threshold} "
          f"(where the gradient lives)")
    print(f"  satur.  = fraction with gradient factor < 0.05 (effectively no update)")

    print("\nby named defect (the rejected candidate's flaw):")
    d = collections.defaultdict(list)
    for r in rows:
        d[r.get("defect") or "?"].append(r["ref_chosen"] - r["ref_rejected"])
    for k, v in sorted(d.items(), key=lambda kv: -len(kv[1]))[:14]:
        acc = sum(1 for x in v if x > 0) / len(v)
        print(f"   {k:28} n={len(v):>5}  already={acc:>6.3f}  "
              f"median margin={st.median(v):>7.2f}")


if __name__ == "__main__":
    main()
