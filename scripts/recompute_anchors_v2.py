# -*- coding: utf-8 -*-
"""Recompute the anchors on an existing v2 calls.jsonl, in place.

Anchors are DERIVED, never annotated, so correcting their definition costs no model
calls: the event ledger each record already carries is all the input needed. This exists
because T_s changed source mid-run - from a regex over the ask vocabulary to the
ledger's first post-fork caller evidence turn - and records written before the change
still hold the old value.
"""
import argparse, importlib.util, json, os, shutil, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_bv", os.path.join(HERE, "build_v2.py"))
_bv = importlib.util.module_from_spec(_spec)
# build_v2 parses nothing at import time, but keep our own argv intact regardless
_argv, sys.argv = sys.argv, ["build_v2"]
_spec.loader.exec_module(_bv)
sys.argv = _argv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.calls, encoding="utf-8") if l.strip()]
    changed, wins, neg, out = 0, [], 0, []
    for r in rows:
        if r.get("variant") == "fraud":
            meta = {"turns": [{"index": t.get("index"), "start_ms": t.get("start_ms")}
                              for t in (r.get("audio") or {}).get("turns", [])],
                    "anchors": r.get("anchors") or {}}
            new = _bv.anchors_from(r.get("events") or [], r.get("turns") or [], meta)
            if json.dumps(new, sort_keys=True) != json.dumps(r.get("anchors"),
                                                             sort_keys=True):
                changed += 1
            r["anchors"] = new
            ts = (new.get("T_s") or {}).get("turn")
            th = (new.get("T_h_first") or {}).get("turn")
            if ts is not None and th is not None:
                if th <= ts:
                    neg += 1
                else:
                    wins.append(th - ts)
        out.append(r)

    print(f"{len(rows)} records, {changed} anchors changed")
    if wins:
        print(f"window T_h_first - T_s: median {st.median(wins):.0f}  "
              f"mean {st.mean(wins):.1f}  min {min(wins)}  max {max(wins)}")
    print(f"non-positive windows: {neg}")
    if a.dry_run:
        print("dry run - nothing written")
        return
    shutil.copy2(a.calls, a.calls + ".preanchor")
    with open(a.calls, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"rewrote {a.calls} (previous kept as {a.calls}.preanchor)")


if __name__ == "__main__":
    main()
