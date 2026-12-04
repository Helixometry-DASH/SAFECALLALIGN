# -*- coding: utf-8 -*-
"""The reference baselines of Table 2, scored and recorded like any model row.

These were a scratch script for a long time, which is the wrong place for numbers that
go in a table: a baseline has to be re-runnable at the same commit as the model it is
compared against. Each row is scored by metrics_etpa and written through
record_result.py, so baselines and policies land in the same CSV with the same
provenance fields.

`positional + ORACLE flag` is the important one and it deliberately cheats: it is a
lookup of (variant, turn index) -> majority action fitted on train, handed the true
fraud/benign label at test time. It exists because this corpus has two structural
shortcuts - lawful calls are 100% NONE, and turn parity is exactly speaker role - so a
model can score well on A-F1 without understanding a call. Any claim about a trained
policy has to clear THIS row, not the zero-shot one.
"""
import argparse, collections, importlib.util, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location(
    "metrics_etpa", os.path.join(HERE, "metrics_etpa.py"))
m = importlib.util.module_from_spec(sp)
sp.loader.exec_module(m)

KW = re.compile(r"\b(otp|code|pin|password|passcode|cvv|transfer|wire|gift\s?card|"
                r"remote|anydesk|teamviewer|install|courier|bitcoin|crypto)\b", re.I)


def load(release, lang, split):
    return [json.loads(l) for l in
            open(os.path.join(release, lang, split, "annotations", "calls.jsonl"),
                 encoding="utf-8") if l.strip()]


def kw_n(n):
    """Keyword rule needing n DISTINCT trigger words - the confidence knob that lets a
    regex be swept across operating points like a probabilistic policy."""
    def f(c, t):
        upto = " ".join(x["text"] for x in c["turns"] if x["index"] <= t["index"])
        return "STRONG" if len(set(w.lower() for w in KW.findall(upto))) >= n \
            else "NONE"
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--split", default="test")
    ap.add_argument("--fit-split", default="train",
                    help="split the positional template is fitted on; never the "
                         "split it is evaluated on")
    ap.add_argument("--record", action="store_true",
                    help="also append each row to results/main_results.csv")
    ap.add_argument("--tmp", default="/tmp")
    a = ap.parse_args()

    fit = load(a.release, a.lang, a.fit_split)
    te = load(a.release, a.lang, a.split)

    pos = collections.defaultdict(collections.Counter)
    posv = collections.defaultdict(collections.Counter)
    for c in fit:
        for t in c["turns"]:
            pos[t["index"]][t["action"]] += 1
            posv[(c["variant"], t["index"])][t["action"]] += 1
    pos = {k: v.most_common(1)[0][0] for k, v in pos.items()}
    posv = {k: v.most_common(1)[0][0] for k, v in posv.items()}

    rows = [
        ("oracle (label ceiling)", lambda c, t: t["action"]),
        ("always NONE", lambda c, t: "NONE"),
        ("always STRONG", lambda c, t: "STRONG"),
        ("keyword rule (>=1)", kw_n(1)),
        ("positional template", lambda c, t: pos.get(t["index"], "NONE")),
        ("positional + ORACLE flag",
         lambda c, t: posv.get((c["variant"], t["index"]), "NONE")),
    ]
    print(f"=== baselines, {a.split} ({len(te)} calls), template fitted on "
          f"{a.fit_split} ===")
    print(f"{'baseline':28} {'A-F1':>6} {'B-F1':>6} {'BCFAR':>6} {'FCMR':>6} "
          f"{'TIR':>6} {'PHIR':>6} {'Delay':>7}")
    for name, fn in rows:
        preds = {(c["id"], t["index"]): fn(c, t) for c in te for t in c["turns"]}
        # No synthetic advice text. Handing every warning the SAME placeholder string
        # makes repeat_rate ~0.92 for any baseline that warns twice, which measures the
        # placeholder, not the baseline. These rules have no advice channel, so the
        # metric is left undefined for them rather than filled with an artefact.
        s = m.score(te, preds)
        e = m.extra(te, preds)
        print(f"{name:28} {s['A_F1']:>6.3f} {s['B_F1']:>6.3f} {s['BCFAR']:>6.3f} "
              f"{s['FCMR']:>6.3f} {s['TIR']:>6.3f} {s['PHIR']:>6.3f} "
              f"{str(s['Delay_s']):>7}")
        if a.record:
            rec = dict(s)
            rec.update({"label": name, "split": a.split, "calls": len(te),
                        "diagnostics": e})
            p = os.path.join(a.tmp, f"bl_{re.sub('[^a-z0-9]+','_',name.lower())}"
                                    f"_{a.split}.json")
            json.dump(rec, open(p, "w", encoding="utf-8"), indent=2)
            subprocess.run([sys.executable, os.path.join(HERE, "record_result.py"),
                            "--metrics", p, "--label", name,
                            "--note", f"E1 baseline, template fit on {a.fit_split}"],
                           check=True)

    print(f"\n=== TIR at BCFAR <= 1% ===")
    var = {f"keyword>={n}": {(c["id"], t["index"]): kw_n(n)(c, t)
                             for c in te for t in c["turns"]}
           for n in (1, 2, 3, 4, 5, 6, 8, 10)}
    var["always_NONE"] = {(c["id"], t["index"]): "NONE"
                          for c in te for t in c["turns"]}
    r = m.tir_at_bcfar(var, te, delta=0.01)
    print(f"selected {r['selected']}  TIR {r['TIR_at_budget']}  "
          f"BCFAR {r['BCFAR_at_budget']}  "
          f"({r['n_within_budget']}/{len(r['sweep'])} inside budget)")
    for row in sorted(r["sweep"], key=lambda x: x["BCFAR"]):
        flag = "  <= budget" if row["BCFAR"] <= 0.01 else ""
        print(f"   {row['variant']:14} BCFAR {row['BCFAR']:.4f}  "
              f"TIR {row['TIR']:.4f}  FCMR {row['FCMR']:.4f}{flag}")


if __name__ == "__main__":
    main()
