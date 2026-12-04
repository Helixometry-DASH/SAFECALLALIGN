# -*- coding: utf-8 -*-
"""Annotate a stratified sample a SECOND time with a stronger model, to measure the
accuracy of the corpus rather than its internal consistency.

The corpus was labelled by gpt-6-luna at low effort. The gates prove it is consistent;
nothing so far proves it is right. Probe 1 passed every gate with the exposure deadline
eight turns wrong, which is exactly why consistency is not accuracy.

The sample is drawn round-robin across fraud types so any prefix of it is type-diverse,
and it is written to its OWN directory - never merged into the corpus - so the reference
annotation can never be mistaken for the data it is judging.
"""
import argparse, collections, importlib.util, json, os, sys
import concurrent.futures as cf
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_bv", os.path.join(HERE, "build_v2.py"))
_bv = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, ["build_v2"]
_spec.loader.exec_module(_bv)
sys.argv = _argv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="out/v2_full")
    ap.add_argument("--out", default="out/v2_gold")
    ap.add_argument("--src", default="out/dialogues_v59/en.jsonl")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--model", default="gpt-6-astra")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tries", type=int, default=2)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.src, encoding="utf-8")]
    pairs = collections.defaultdict(dict)
    for r in rows:
        pairs[r["pair_id"]][r["variant"]] = r

    # only pairs the cheap annotator actually produced, so there is something to compare
    have = {}
    for line in open(os.path.join(a.corpus, "calls.jsonl"), encoding="utf-8"):
        if not line.strip():
            continue
        c = json.loads(line)
        if c["variant"] == "fraud" and "luna" in c.get("annotator", ""):
            have[c["pair_id"]] = c
    bytype = collections.defaultdict(list)
    for pid in sorted(have):
        bytype[pairs[pid]["fraud"].get("fraud_type")].append(pid)
    order, queues = [], [bytype[k] for k in sorted(bytype)]
    while any(queues):
        for q in queues:
            if q:
                order.append(q.pop(0))
    todo = order[:a.n]
    print(f"{len(have)} luna-annotated pairs available; sampling {len(todo)} "
          f"across {len(bytype)} fraud types", flush=True)

    os.makedirs(a.out, exist_ok=True)
    splits = _bv.load_splits(a.release)
    lock = threading.Lock()
    state = {"ok": 0, "fail": 0, "quota": False}
    fc = open(os.path.join(a.out, "calls.jsonl"), "a", encoding="utf-8")
    ff = open(os.path.join(a.out, "failures.jsonl"), "a", encoding="utf-8")
    done = set()
    cp = os.path.join(a.out, "calls.jsonl")
    if os.path.exists(cp):
        for line in open(cp, encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["pair_id"])
    todo = [p for p in todo if p not in done]
    if done:
        print(f"resuming: {len(done)} already in the gold set", flush=True)

    def one(pid):
        if state["quota"]:
            return
        try:
            r = _bv.one_pair(pid, pairs, a.release, splits, a.tries, a.effort, a.model)
        except Exception as e:
            with lock:
                state["fail"] += 1
                print(f"[gold] {pid} crash {type(e).__name__}", flush=True)
            return
        _, calls, prefs, notes, bad = r
        with lock:
            if calls:
                state["ok"] += 1
                for c in calls:
                    if c["variant"] == "fraud":
                        fc.write(json.dumps(c, ensure_ascii=False) + "\n")
                fc.flush()
            else:
                state["fail"] += 1
                if any(str(b).startswith("QUOTA_EXHAUSTED") for b in bad):
                    state["quota"] = True
                    print("[gold] ABORTING: usage limit spent; rerun to continue",
                          flush=True)
                ff.write(json.dumps({"pair_id": pid, "reasons": bad},
                                    ensure_ascii=False) + "\n")
                ff.flush()
            print(f"[gold] {state['ok']} ok / {state['fail']} failed / {len(todo)}",
                  flush=True)

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for _ in ex.map(one, todo):
            pass
    fc.close(); ff.close()
    print(f"\n[gold] {state['ok']} reference annotations in {a.out}")
    if _bv.SPEND["calls"]:
        print(f"[gold] spend {_bv.SPEND['tokens']:,} tokens over "
              f"{_bv.SPEND['calls']} calls")


if __name__ == "__main__":
    main()
