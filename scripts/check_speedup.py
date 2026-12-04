# -*- coding: utf-8 -*-
"""Do the speedups in etpa_final.py change any output? Runs every turn of a few test
calls through the original path (fast=False) and the fast path (fast=True, with the
token callback the live demo uses) on ONE loaded model, and compares them exactly.

    CUDA_VISIBLE_DEVICES=<gpu> envs/fraudgen/bin/python scripts/check_speedup.py

PASS means: same action, bit-identical action logits and p_none, identical advice
text, and the streamed tokens reproduce that text - on every turn checked.
"""
import argparse, json, os, statistics, sys, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="checkpoints/etpa_final_v1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--calls", type=int, default=6)
    ap.add_argument("--out", default="results/speedup_check.json")
    a = ap.parse_args()
    import soundfile as sf
    from etpa_final import FinalETPA
    root = os.path.join(HERE, "release/SAFECALLALIGN/en", a.split)
    calls = [json.loads(l) for l in open(os.path.join(root, "annotations/calls.jsonl"))]
    # a spread: scam and normal calls, short and long (longest first among each)
    calls.sort(key=lambda c: -c["audio"]["duration_ms"])
    fr = [c for c in calls if c["variant"] != "benign"]
    bn = [c for c in calls if c["variant"] == "benign"]
    k = a.calls // 2
    pick = fr[:1] + fr[len(fr) // 2: len(fr) // 2 + k - 1] + bn[:1] + \
        bn[len(bn) // 2: len(bn) // 2 + (a.calls - k) - 1]
    final = FinalETPA.load(os.path.join(HERE, a.bundle), device="cuda:0")
    rows, bad = [], []
    for c in pick:
        wav, _ = sf.read(os.path.join(root, c["audio"]["path"]), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        for t in c["turns"]:
            if not t.get("end_ms"):
                continue
            audio = wav[: int(t["end_ms"] / 1000 * final.sr)]
            r = {"id": c["id"], "turn": t["index"], "audio_s": round(len(audio) / final.sr, 1)}
            for fast in (False, True):
                final.fast = fast
                d = final.decide(audio)
                tag = "fast" if fast else "slow"
                r[tag] = {"action": d["action"], "p_none": d["p_none"],
                          "logits": d["logits"], "decide_s": d["latency_s"]}
                if d["action"] != "NONE":
                    ids = []
                    text, secs = final.speak(audio, d["action"],
                                             on_token=ids.append if fast else None)
                    r[tag].update({"advice": text, "speak_s": secs})
                    if fast:
                        r[tag]["streamed"] = final.partial_text(ids)
            s, f = r["slow"], r["fast"]
            same = (s["action"] == f["action"] and s["logits"] == f["logits"]
                    and s["p_none"] == f["p_none"]
                    and s.get("advice") == f.get("advice"))
            if same and "advice" in f:
                same = f["streamed"].strip() == f["advice"] or \
                    final.proc.tokenizer.decode(final.proc.tokenizer(
                        f["streamed"], add_special_tokens=False)["input_ids"],
                        skip_special_tokens=True).strip() == f["advice"]
            r["identical"] = same
            if not same:
                bad.append(r)
            rows.append(r)
            print(f"{c['id']} t{t['index']:>2} {r['audio_s']:>6}s  {s['action']:<9} "
                  f"slow {s['decide_s']:.2f}+{s.get('speak_s', 0):.2f}s  "
                  f"fast {f['decide_s']:.2f}+{f.get('speak_s', 0):.2f}s  "
                  f"{'same' if same else '*** DIFFERENT ***'}", flush=True)
    med = lambda xs: round(statistics.median(xs), 3) if xs else None
    summ = {
        "turns": len(rows), "identical": len(rows) - len(bad),
        "warnings": sum("advice" in r["slow"] for r in rows),
        "decide_s_median": {"slow": med([r["slow"]["decide_s"] for r in rows]),
                            "fast": med([r["fast"]["decide_s"] for r in rows])},
        "speak_s_median": {"slow": med([r["slow"]["speak_s"] for r in rows if "speak_s" in r["slow"]]),
                           "fast": med([r["fast"]["speak_s"] for r in rows if "speak_s" in r["fast"]])},
        "calls": [c["id"] for c in pick], "PASS": not bad}
    os.makedirs(os.path.dirname(os.path.join(HERE, a.out)), exist_ok=True)
    json.dump({"summary": summ, "rows": rows}, open(os.path.join(HERE, a.out), "w"),
              indent=1, ensure_ascii=False)
    print(json.dumps(summ, indent=1))
    print("PASS: speedups change nothing" if not bad else
          f"*** FAIL: {len(bad)} turns differ - do not use fast mode ***")


if __name__ == "__main__":
    main()
