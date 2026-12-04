# -*- coding: utf-8 -*-
"""Re-check everything already on disk against the CURRENT gates.

Gates tightened five times while the corpus was being annotated - the exposure veto,
the STRONG/REMEDIATE ladder, the restraint shape - so records accepted early satisfy a
weaker contract than records accepted late. A dataset whose validity depends on when a
row was written is not a dataset. This finds the stragglers and, with --quarantine,
removes them from calls.jsonl and preferences.jsonl so a plain resume re-annotates them.
"""
import argparse, collections, importlib.util, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_bv", os.path.join(HERE, "build_v2.py"))
_bv = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, ["build_v2"]
_spec.loader.exec_module(_bv)
sys.argv = _argv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="the v2 output directory")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--src", default=None, help="default out/dialogues_v59/<lang>.jsonl")
    ap.add_argument("--quarantine", action="store_true",
                    help="drop the failing pairs so a resume re-annotates them")
    a = ap.parse_args()
    _bv.LANG = a.lang
    a.src = a.src or f"out/dialogues_v59/{a.lang}.jsonl"

    dia = collections.defaultdict(dict)
    for line in open(a.src, encoding="utf-8"):
        r = json.loads(line)
        dia[r["pair_id"]][r["variant"]] = r

    calls = [json.loads(l) for l in open(os.path.join(a.out, "calls.jsonl"),
                                         encoding="utf-8") if l.strip()]
    prefs = [json.loads(l) for l in open(os.path.join(a.out, "preferences.jsonl"),
                                         encoding="utf-8") if l.strip()]
    byp = collections.defaultdict(list)
    for p in prefs:
        byp[p["pair_id"]].append(p)

    why, failing = collections.Counter(), {}
    for c in calls:
        if c.get("variant") != "fraud":
            continue
        pid = c["pair_id"]
        bad = _bv.check_call(c, dia.get(pid, {}).get("fraud"))
        for p in byp.get(pid, []):
            bad += [f"pref@t{p.get('turn')}:{b}" for b in _bv.check_pref(p)]
        bad += _bv.check_pref_set(byp.get(pid, []))
        if bad:
            failing[pid] = sorted(set(bad))
            for b in bad:
                why[b.split("@")[0].split(":")[0].split("_exceeds")[0]] += 1

    pairs = {c["pair_id"] for c in calls}
    print(f"{len(pairs)} pairs on disk, {len(failing)} fail the current gates "
          f"({100 * len(failing) / max(len(pairs), 1):.1f}%)")
    for k, v in why.most_common(14):
        print(f"  {v:5} {k}")
    orphans = [p for p in prefs
               if (p["pair_id"], p["variant"]) not in
               {(c["pair_id"], c["variant"]) for c in calls}]
    if orphans:
        print(f"  {len(orphans):5} preference records with no matching call")

    if not a.quarantine:
        print("\nread-only; pass --quarantine to drop the failing pairs")
        return
    drop = set(failing)
    for name, rows, key in (("calls.jsonl", calls, None),
                            ("preferences.jsonl", prefs, None)):
        path = os.path.join(a.out, name)
        shutil.copy2(path, path + ".prerevalidate")
        keep = [r for r in rows if r["pair_id"] not in drop]
        if name == "preferences.jsonl":
            live = {(c["pair_id"], c["variant"]) for c in calls
                    if c["pair_id"] not in drop}
            keep = [r for r in keep if (r["pair_id"], r["variant"]) in live]
        with open(path, "w", encoding="utf-8") as fh:
            for r in keep:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} -> {len(keep)}")
    print(f"quarantined {len(drop)} pairs; rerun build_v2.py to re-annotate them")


if __name__ == "__main__":
    main()
