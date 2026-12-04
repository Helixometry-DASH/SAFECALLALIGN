# -*- coding: utf-8 -*-
"""Sweep the policy's silence threshold to find TIR at a fixed false-alarm budget.

This is the paper's headline claim (§4.7) and it cannot be read off a single run.
A policy reports pi_A(NONE|c) at every decision point; raising the bar for speaking
trades recall for quiet. The deployable question is not "how good is it at its default
threshold" but "how many events can it still catch once you force it to be as quiet as
an operator would demand" - BCFAR <= delta, with delta = 1% by default.

Interpolation is deliberately absent. Each row is a threshold that was actually
evaluated, so every number on the curve is a policy you could ship, not a point on a
line drawn between two of them.
"""
import argparse, glob, importlib.util, json, os

ACTIONS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--split", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--label", default="policy")
    ap.add_argument("--delta", type=float, default=0.01,
                    help="BCFAR budget; the paper's headline uses 1%")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()

    sp = importlib.util.spec_from_file_location(
        "metrics_etpa", os.path.join(HERE, "metrics_etpa.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)

    root = os.path.join(a.release, a.lang, a.split)
    calls = [json.loads(l) for l in
             open(os.path.join(root, "annotations", "calls.jsonl"), encoding="utf-8")
             if l.strip()]

    # (id, turn) -> (p_none, best non-NONE action). Keeping the runner-up rather than a
    # recomputed argmax means raising the threshold only ever converts speech to
    # silence; it never silently reshuffles which warning would have been given.
    pts = {}
    files = sorted(glob.glob(a.preds))
    if not files:
        raise SystemExit(f"no files matched {a.preds}")
    for f in files:
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            for d in r["decisions"]:
                lg = d.get("logits")
                if lg is None:
                    raise SystemExit("dump carries no logits; rerun eval_etpa.py")
                alt = max(range(1, 4), key=lambda i: lg[i])
                pts[(r["id"], d["turn"])] = (d["p_none"], ACTIONS[alt])
    seen = {k[0] for k in pts}
    calls = [c for c in calls if c["id"] in seen]

    grid = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
            0.95, 0.99, 0.999, 0.9999, 1.01]
    rows = []
    for tau in grid:
        # speak only when the model's confidence in silence falls below tau
        preds = {k: (v[1] if v[0] < tau else "NONE") for k, v in pts.items()}
        s = m.score(calls, preds)
        rows.append({"tau": tau, "BCFAR": s["BCFAR"], "TIR": s["TIR"],
                     "FCMR": s["FCMR"], "A_F1": s["A_F1"], "B_F1": s["B_F1"],
                     "PHIR": s["PHIR"], "Delay_s": s["Delay_s"]})

    ok = [r for r in rows if r["BCFAR"] <= a.delta]
    best = max(ok, key=lambda r: r["TIR"]) if ok else None

    print(f"=== {a.label}: operating-point sweep, {a.split} "
          f"({len(calls)} calls) ===")
    print(f"{'tau':>8} {'BCFAR':>8} {'TIR':>8} {'FCMR':>8} {'A-F1':>8} "
          f"{'PHIR':>8}  budget")
    for r in rows:
        flag = "  <=" if r["BCFAR"] <= a.delta else ""
        star = " *" if best is not None and r is best else ""
        print(f"{r['tau']:>8.4g} {r['BCFAR']:>8.4f} {r['TIR']:>8.4f} "
              f"{r['FCMR']:>8.4f} {r['A_F1']:>8.4f} {r['PHIR']:>8.4f}{flag}{star}")
    print()
    if best is None:
        print(f"NO threshold reaches BCFAR <= {a.delta:.3f}. "
              f"Lowest BCFAR on the grid: {min(r['BCFAR'] for r in rows):.4f}")
    else:
        print(f"TIR @ BCFAR <= {a.delta:.0%}  =  {best['TIR']:.4f}   "
              f"(tau={best['tau']:.4g}, BCFAR={best['BCFAR']:.4f}, "
              f"FCMR={best['FCMR']:.4f}, A-F1={best['A_F1']:.4f})")

    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump({"label": a.label, "split": a.split, "delta": a.delta,
                       "calls": len(calls), "sweep": rows, "selected": best},
                      fh, indent=2)
        print(f"wrote {a.json_out}")


if __name__ == "__main__":
    main()
