# -*- coding: utf-8 -*-
"""Message-quality assessment, step 1 (paper appendix "Quality Assessment").

For every protective turn (reference action != NONE) of the seen test split, give the
model the same call context (audio up to the end of that turn) and the REFERENCE action,
and let it write only the message. Each row pairs it with the verified reference message.

    CUDA_VISIBLE_DEVICES=0 python scripts/msg_quality_gen.py --bundle checkpoints/etpa_final_all5_s0 \
        --lang en --shard 0 --shards 4 --out runs/msgq_all5_s0/en/s0.jsonl --resume
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from etpa_final import FinalETPA

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", required=True)
ap.add_argument("--release", default="release/SAFECALLALIGN")
ap.add_argument("--lang", required=True)
ap.add_argument("--split", default="test")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--shards", type=int, default=1)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--out", required=True)
ap.add_argument("--resume", action="store_true")
a = ap.parse_args()
import soundfile as sf

root = os.path.join(a.release, a.lang, a.split)
calls = [json.loads(l) for l in open(os.path.join(root, "annotations", "calls.jsonl"), encoding="utf-8") if l.strip()]
calls = [c for i, c in enumerate(calls) if (i // 2 + i % 2) % a.shards == a.shard]
done = set()
if a.resume and os.path.exists(a.out):
    keep = []
    for l in open(a.out, encoding="utf-8"):
        try: r = json.loads(l)
        except ValueError: continue
        k = (r["call_id"], r["turn"])
        if k not in done: done.add(k); keep.append(json.dumps(r, ensure_ascii=False) + "\n")
    open(a.out, "w", encoding="utf-8").writelines(keep)
    print(f"[msgq] resume: {len(done)} turns already done", flush=True)
final = FinalETPA.load(a.bundle, device=a.device)
final.fast = True
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(a.out, "a", encoding="utf-8") as fh:
    for n, c in enumerate(calls, 1):
        todo = [t for t in c["turns"] if (t.get("action") or "NONE") != "NONE" and t.get("end_ms")
                and (c["id"], t["index"]) not in done]
        path = os.path.join(root, c["audio"]["path"])
        if not todo or not os.path.exists(path): continue
        wav, _ = sf.read(path, dtype="float32")
        if wav.ndim > 1: wav = wav.mean(axis=1)
        for t in todo:
            msg, lat = final.speak(wav[: int(t["end_ms"] / 1000 * final.sr)], t["action"])
            fh.write(json.dumps({"lang": a.lang, "split": a.split, "call_id": c["id"], "pair_id": c["pair_id"],
                                 "variant": c["variant"], "turn": t["index"], "action": t["action"],
                                 "reference": t.get("advice", ""), "stepin": msg, "gen_latency_s": lat},
                                ensure_ascii=False) + "\n")
            fh.flush()
        print(f"[msgq] {n}/{len(calls)} {c['id']} {len(todo)} turns", flush=True)
print(f"[msgq] wrote {a.out}")
