# -*- coding: utf-8 -*-
"""Does computing only the last position's logits on the advice prompt pass
(FinalETPA.fast_prefill) change any advice? And how much faster / lighter is it?

    CUDA_VISIBLE_DEVICES=<gpu> envs/fraudgen/bin/python scripts/check_prefill.py

Part A (exactness, against the evaluation itself): N warning turns sampled from the
final test evaluation (runs/eval_ETPA_final_test); advice with fast_prefill=True must
equal the advice the evaluation recorded, word for word. A mismatch is re-run with
fast_prefill=False to tell a real change from run-to-run noise.
Part B (speed): the 42 warning turns of results/speedup_check.json, each run with the
flag off and on (order alternated), timing speak() and its peak GPU memory; the two
outputs must also be identical.
PASS = no advice differs in A or B.
"""
import argparse, glob, json, os, random, statistics, sys, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="eval warning turns for part A")
    ap.add_argument("--out", default="results/prefill_check.json")
    a = ap.parse_args()
    import torch
    import soundfile as sf
    from etpa_final import FinalETPA
    final = FinalETPA.load(os.path.join(HERE, "checkpoints/etpa_final_v1"), device="cuda:0")
    root = os.path.join(HERE, "release/SAFECALLALIGN/en/test")
    calls = {json.loads(l)["id"]: json.loads(l)
             for l in open(os.path.join(root, "annotations/calls.jsonl"))}
    wavs = {}

    def audio(cid, turn):
        if cid not in wavs:
            w, _ = sf.read(os.path.join(root, calls[cid]["audio"]["path"]), dtype="float32")
            wavs[cid] = w if w.ndim == 1 else w.mean(axis=1)
        end = next(t["end_ms"] for t in calls[cid]["turns"] if t["index"] == turn)
        return wavs[cid][: int(end / 1000 * final.sr)]

    def speak(x, action, prefill):
        final.fast_prefill = prefill
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        text, secs = final.speak(x, action)
        torch.cuda.synchronize()
        return text, secs, (torch.cuda.max_memory_allocated() - base) / 2**30

    # ---- part A: against the advice the final evaluation recorded ----
    rec = []
    for f in sorted(glob.glob(os.path.join(HERE, "runs/eval_ETPA_final_test/s*.jsonl"))):
        for l in open(f):
            r = json.loads(l)
            for d in r["decisions"]:
                if d["action"] != "NONE" and d.get("gen_latency_s") is not None:
                    rec.append((r["id"], d["turn"], d["action"], d["advice"], d["audio_s"]))
    random.Random(0).shuffle(rec)
    rec = rec[: a.n]
    A, bad_a = [], []
    for i, (cid, turn, act, want, secs_audio) in enumerate(rec):
        x = audio(cid, turn)
        got, secs, mem = speak(x, act, True)
        row = {"id": cid, "turn": turn, "action": act, "audio_s": secs_audio,
               "same_as_eval": got == want}
        if got != want:                        # real change, or noise in the old path too?
            old, _, _ = speak(x, act, False)
            row.update({"eval": want, "prefill": got, "old_path_now": old,
                        "old_path_same_as_eval": old == want})
            bad_a.append(row)
        A.append(row)
        print(f"A {i + 1}/{len(rec)} {cid} t{turn} {act:<9} {len(x) / final.sr:6.1f}s audio "
              f"{'same' if got == want else '*** DIFFERENT ***'}", flush=True)

    # ---- part B: speed and memory, flag off vs on, same turns ----
    prev = json.load(open(os.path.join(HERE, "results/speedup_check.json")))["rows"]
    turns = [r for r in prev if "advice" in r["fast"]]
    speak(audio(turns[0]["id"], turns[0]["turn"]), turns[0]["fast"]["action"], False)  # warm-up
    B, bad_b = [], []
    for i, r in enumerate(turns):
        x = audio(r["id"], r["turn"])
        res = {}
        for flag in ((False, True) if i % 2 == 0 else (True, False)):
            res[flag] = speak(x, r["fast"]["action"], flag)
        same = res[True][0] == res[False][0] == r["fast"]["advice"]
        B.append({"id": r["id"], "turn": r["turn"], "audio_s": round(len(x) / final.sr, 1),
                  "old_s": res[False][1], "new_s": res[True][1],
                  "old_peak_gb": round(res[False][2], 2), "new_peak_gb": round(res[True][2], 2),
                  "identical": same})
        if not same:
            bad_b.append(B[-1])
        print(f"B {i + 1}/{len(turns)} {r['id']} t{r['turn']} {B[-1]['audio_s']:6.1f}s audio  "
              f"old {res[False][1]:.3f}s {res[False][2]:.2f}GB  new {res[True][1]:.3f}s "
              f"{res[True][2]:.2f}GB  {'same' if same else '*** DIFFERENT ***'}", flush=True)

    med = lambda xs: round(statistics.median(xs), 3)
    saved = [b["old_s"] - b["new_s"] for b in B]
    summ = {"A_eval_turns": len(A), "A_same_as_eval": len(A) - len(bad_a),
            "A_differ": len(bad_a),
            "A_differ_but_old_path_also_differs": sum(not b["old_path_same_as_eval"] for b in bad_a),
            "B_turns": len(B), "B_identical": len(B) - len(bad_b),
            "B_speak_s_median": {"old": med([b["old_s"] for b in B]),
                                 "new": med([b["new_s"] for b in B])},
            "B_saved_s_median": med(saved),
            "B_saved_s_longest_audio": max(B, key=lambda b: b["audio_s"])["old_s"]
            - max(B, key=lambda b: b["audio_s"])["new_s"],
            "B_peak_extra_gb_median": {"old": med([b["old_peak_gb"] for b in B]),
                                       "new": med([b["new_peak_gb"] for b in B])},
            "PASS": not bad_a and not bad_b}
    json.dump({"summary": summ, "A": A, "A_differences": bad_a, "B": B},
              open(os.path.join(HERE, a.out), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summ, indent=1))
    print("PASS: the prefill change alters no advice" if summ["PASS"] else
          "*** FAIL: advice differs - keep fast_prefill off ***")


if __name__ == "__main__":
    main()
