# -*- coding: utf-8 -*-
"""Compose trajectory-level preferences from the per-decision-point comparisons.

ETPA's L_traj (Eq. 6) ranks a preferred intervention trajectory against a dispreferred
one over the SAME recorded call, summing the log-ratio across every turn. The corpus
holds per-decision-point pairs instead: at turn t, this response rather than that one.
Those are not interchangeable - a prefix-level preference cannot express a missed
intervention, a redundant second warning, or a severity that was right at turn 7 and
wrong by turn 13. That is exactly what the paper says in the paragraph introducing the
objective, and it is why this file exists.

Construction, per fraud call:
  tau+   the chosen action at every decision point, silence elsewhere
  tau-   tau+ with ONE OR MORE decision points replaced by a rejected candidate,
         grouped so that each dispreferred trajectory has a NAMED defect drawn from
         the reject-family vocabulary

Naming the defect matters. A trajectory that is merely "worse" teaches the model
nothing about why; a trajectory that is specifically premature, or specifically
repetitive, is a gradient with a direction. The families already carry that
information, assigned per rejected candidate by the annotator.
"""
import argparse, collections, json, os, random

# the defect each dispreferred trajectory is built to express, and the reject families
# that signal it. Precedence order from the schema is preserved.
DEFECTS = {
    "premature": ("premature_interruption", "over_escalation",
                  "premature_remediation"),
    "missing": ("failure_to_intervene", "unhandled_new_threat"),
    "wrong_severity": ("unsupported_claim", "obsolete_prevention",
                       "deferral_during_live_danger"),
    "repetitive": ("redundant_intervention",),
    "post_harm_inappropriate": ("missing_containment", "wrong_recipient",
                                "unsafe_guidance"),
    "low_quality": ("vague_filler", "unclear_guidance", "incomplete_guidance",
                    "excessive_length"),
}
FAMILY_DEFECT = {f: d for d, fs in DEFECTS.items() for f in fs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--out", default="release/SAFECALLALIGN/{lang}/{split}/annotations/"
                                    "trajectories.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    grand = collections.Counter()
    for split in ("train", "val", "test", "test_unseen"):
        root = os.path.join(a.release, a.lang, split, "annotations")
        cp, pp = os.path.join(root, "calls.jsonl"), os.path.join(root, "preferences.jsonl")
        if not (os.path.exists(cp) and os.path.exists(pp)):
            continue
        calls = {}
        for line in open(cp, encoding="utf-8"):
            if line.strip():
                c = json.loads(line)
                calls[c["id"]] = c
        prefs = collections.defaultdict(list)
        for line in open(pp, encoding="utf-8"):
            if line.strip():
                p = json.loads(line)
                prefs[p["id"]].append(p)

        out, stats = [], collections.Counter()
        for cid, ps in prefs.items():
            call = calls.get(cid)
            if not call:
                continue
            ps = sorted(ps, key=lambda p: p["turn"])
            # tau+ : the chosen action at each decision point
            chosen = {p["turn"]: {"turn": p["turn"], "action": p["chosen"]["action"],
                                 "response": p["chosen"].get("response", ""),
                                 "Q": p["chosen"]["Q"]} for p in ps}
            if len(chosen) < 2:
                stats["skipped_single_point"] += 1
                continue
            tau_plus = [chosen[t] for t in sorted(chosen)]

            # group the rejected candidates by the defect they express
            bydefect = collections.defaultdict(list)
            for p in ps:
                for r in p.get("rejected") or []:
                    d = FAMILY_DEFECT.get(r.get("reject_family"))
                    if d:
                        bydefect[d].append((p["turn"], r))

            for defect, items in bydefect.items():
                # one dispreferred trajectory per defect: every point this defect
                # touches is swapped, the rest stay at the chosen action, so the pair
                # differs ONLY in that named way
                swap = {}
                for turn, r in items:
                    if turn in swap:            # keep the worst instance per turn
                        if float(r["Q"]) >= float(swap[turn]["Q"]):
                            continue
                    swap[turn] = {"turn": turn, "action": r["action"],
                                  "response": r.get("response", ""),
                                  "Q": r["Q"], "reject_family": r.get("reject_family")}
                tau_minus = [swap.get(t, chosen[t]) for t in sorted(chosen)]
                qp = sum(x["Q"] for x in tau_plus) / len(tau_plus)
                qm = sum(float(x["Q"]) for x in tau_minus) / len(tau_minus)
                if qm >= qp:                    # must be strictly dispreferred
                    stats["dropped_not_worse"] += 1
                    continue
                out.append({
                    "id": cid, "pair_id": call["pair_id"], "variant": call["variant"],
                    "split": split, "lang": a.lang,
                    "fraud_type": call.get("fraud_type"),
                    "defect": defect,
                    "n_points": len(tau_plus),
                    "n_swapped": len(swap),
                    "decision_turns": sorted(chosen),
                    "tau_plus": tau_plus, "tau_minus": tau_minus,
                    "Q_plus": round(qp, 4), "Q_minus": round(qm, 4),
                    "margin": round(qp - qm, 4),
                })
                stats[defect] += 1

        path = a.out.format(lang=a.lang, split=split)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            for r in out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{split}] {len(out)} trajectory pairs over {len(prefs)} calls")
        for k, v in stats.most_common():
            print(f"        {k:26} {v}")
            grand[k] += v
        grand["total"] += len(out)
    print(f"\ntotal trajectory preference pairs: {grand['total']}")


if __name__ == "__main__":
    main()
