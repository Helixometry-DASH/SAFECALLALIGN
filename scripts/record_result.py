# -*- coding: utf-8 -*-
"""Append a scored run to results/ as JSON + CSV, with enough provenance to redo it.

A number in a paper is worthless if you cannot say which checkpoint, which split and
which commit produced it six weeks later. So every row carries the git commit, the
checkpoint directory and its mtime, the call count, and the exact command. The CSV is
flat and plottable; the JSON keeps the full curve.

Writes are append-only. Re-running the same label appends a second row rather than
overwriting the first, so a number that moved leaves a trail instead of vanishing.
"""
import argparse, csv, datetime, json, os, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

MAIN_COLS = ["timestamp", "label", "split", "calls", "A_F1", "B_F1", "BCFAR",
             "FCMR", "TIR", "PHIR", "Delay_s", "Delay_s_median", "NID", "PIR",
             "F1_NONE", "F1_CAUTION", "F1_STRONG", "F1_REMEDIATE",
             "warn_in_shared_prefix", "before_T_s", "repeat_rate", "tier_MAE",
             "z_fraud_acc", "z_harm_acc", "latency_median_s", "events",
             "actionable", "partial", "commit", "checkpoint", "note"]
CURVE_COLS = ["timestamp", "label", "split", "calls", "tau", "BCFAR", "TIR",
              "FCMR", "A_F1", "B_F1", "PHIR", "Delay_s", "partial", "commit"]


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True,
                              timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def append_csv(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", help="JSON written by score_decisions.py --json-out")
    ap.add_argument("--sweep", help="JSON written by sweep_operating_point.py")
    ap.add_argument("--label", default="")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--partial", action="store_true",
                    help="mark the row as not-final; set this whenever the eval that "
                         "produced it had not finished every call")
    a = ap.parse_args()

    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    commit = git_commit()
    ck = a.checkpoint
    if ck and os.path.exists(ck):
        mt = datetime.datetime.fromtimestamp(os.path.getmtime(ck))
        ck = f"{ck}@{mt.isoformat(timespec='minutes')}"

    if a.metrics:
        d = json.load(open(a.metrics, encoding="utf-8"))
        pa = d.get("per_action_F1") or {}
        dg = d.get("diagnostics") or {}
        row = {"timestamp": stamp, "label": a.label or d.get("label", ""),
               "split": d.get("split", ""), "calls": d.get("calls"),
               "A_F1": d.get("A_F1"), "B_F1": d.get("B_F1"),
               "BCFAR": d.get("BCFAR"), "FCMR": d.get("FCMR"),
               "TIR": d.get("TIR"), "PHIR": d.get("PHIR"),
               "Delay_s": d.get("Delay_s"),
               "Delay_s_median": d.get("Delay_s_median"),
               "F1_NONE": pa.get("NONE"), "F1_CAUTION": pa.get("CAUTION"),
               "F1_STRONG": pa.get("STRONG"), "F1_REMEDIATE": pa.get("REMEDIATE"),
               "warn_in_shared_prefix": dg.get("warn_in_shared_prefix"),
               "before_T_s": dg.get("before_T_s"),
               "repeat_rate": dg.get("repeat_rate"),
               "tier_MAE": dg.get("tier_MAE"),
               "z_fraud_acc": d.get("z_fraud_acc"),
               "z_harm_acc": d.get("z_harm_acc"),
               "latency_median_s": d.get("latency_median_s"),
               "events": d.get("events"),
               "actionable": d.get("fraud_calls_actionable"),
               "partial": int(a.partial), "commit": commit,
               "checkpoint": ck, "note": a.note}
        append_csv(os.path.join(RES, "main_results.csv"), MAIN_COLS, [row])
        with open(os.path.join(RES, "runs", f"{row['label'].replace('/','_')}"
                               f"_{row['split']}_{stamp.replace(':','')}.json"),
                  "w", encoding="utf-8") as fh:
            json.dump({"provenance": {"timestamp": stamp, "commit": commit,
                                      "checkpoint": ck, "note": a.note,
                                      "partial": bool(a.partial)},
                       "metrics": d}, fh, indent=2)
        print(f"recorded main row: {row['label']} / {row['split']} "
              f"A-F1={row['A_F1']} ({'PARTIAL' if a.partial else 'final'})")

    if a.sweep:
        d = json.load(open(a.sweep, encoding="utf-8"))
        lab = a.label or d.get("label", "")
        rows = [{"timestamp": stamp, "label": lab, "split": d.get("split", ""),
                 "calls": d.get("calls"), "partial": int(a.partial),
                 "commit": commit, **r} for r in d.get("sweep", [])]
        append_csv(os.path.join(RES, "operating_curve.csv"), CURVE_COLS, rows)
        with open(os.path.join(RES, "runs", f"sweep_{lab.replace('/','_')}"
                               f"_{d.get('split','')}_{stamp.replace(':','')}.json"),
                  "w", encoding="utf-8") as fh:
            json.dump({"provenance": {"timestamp": stamp, "commit": commit,
                                      "checkpoint": ck, "note": a.note,
                                      "partial": bool(a.partial)},
                       "sweep": d}, fh, indent=2)
        sel = d.get("selected")
        print(f"recorded {len(rows)} curve points: {lab} / {d.get('split')}"
              + (f"  TIR@budget={sel['TIR']:.4f}" if sel else "  (budget unmet)"))


if __name__ == "__main__":
    main()
