# -*- coding: utf-8 -*-
"""The live demo writes the advice for one turn while it is deciding the next ones
(two threads, two separate model copies, one GPU). Does that overlap change any output?

    CUDA_VISIBLE_DEVICES=<gpu> envs/fraudgen/bin/python scripts/check_concurrent.py

Replays the turns recorded by scripts/check_speedup.py: for every warning turn k it
runs speak(k) in one thread while the other thread runs decide() on the following
turns, and requires both to equal the sequential results exactly.
"""
import json, os, sys, threading

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))


def main():
    import soundfile as sf
    from etpa_final import FinalETPA
    rec = json.load(open(os.path.join(HERE, "results/speedup_check.json")))
    if not rec["summary"]["PASS"]:
        raise SystemExit("speedup check did not pass; nothing to replay")
    rows = rec["rows"]
    final = FinalETPA.load(os.path.join(HERE, "checkpoints/etpa_final_v1"), device="cuda:0")
    root = os.path.join(HERE, "release/SAFECALLALIGN/en/test")
    calls = {json.loads(l)["id"]: json.loads(l)
             for l in open(os.path.join(root, "annotations/calls.jsonl"))}
    wavs = {}
    for cid in {r["id"] for r in rows}:
        w, _ = sf.read(os.path.join(root, calls[cid]["audio"]["path"]), dtype="float32")
        wavs[cid] = w if w.ndim == 1 else w.mean(axis=1)
    ends = {(c, t["index"]): t["end_ms"] for c in wavs for t in calls[c]["turns"]
            if t.get("end_ms")}
    cut = lambda r: wavs[r["id"]][: int(ends[(r["id"], r["turn"])] / 1000 * final.sr)]
    checked = bad = 0
    for i, r in enumerate(rows):
        if "advice" not in r["fast"]:
            continue
        nxt = [x for x in rows[i + 1: i + 4] if x["id"] == r["id"]]
        res = {}

        def write():
            ids = []
            res["advice"] = final.speak(cut(r), r["fast"]["action"], ids.append)[0]
        th = threading.Thread(target=write)
        th.start()
        got = [(x, final.decide(cut(x))) for x in nxt]   # meanwhile, in this thread
        th.join()
        ok = res.get("advice") == r["fast"]["advice"] and all(
            d["logits"] == x["fast"]["logits"] and d["action"] == x["fast"]["action"]
            for x, d in got)
        checked += 1
        bad += not ok
        print(f"{r['id']} t{r['turn']}: advice + {len(got)} overlapping decisions "
              f"{'same' if ok else '*** DIFFERENT ***'}", flush=True)
    out = {"warning_turns_replayed": checked, "different": bad, "PASS": checked > 0 and not bad}
    json.dump(out, open(os.path.join(HERE, "results/concurrent_check.json"), "w"), indent=1)
    print(out)
    print("PASS: overlapping advice and decisions changes nothing" if out["PASS"]
          else "*** FAIL: run the demo without overlap ***")


if __name__ == "__main__":
    main()
