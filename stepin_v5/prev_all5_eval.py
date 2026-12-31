# The PREVIOUS all-language model (checkpoints/etpa_final_all5_s0) on the v5 data: new family-holdout split,
# re-voiced audio, all five languages. Same protocol it was built for (audio truncated at each turn's end and
# re-encoded; action logits from its head). Saves per-turn logits of calib / test / test_unseen; calibration
# and scoring are offline (stepin_v5/summ5.py), with the same 500 calibration calls and scorer as STEP-IN v5.
# Also writes its messages for the SAME sampled protective turns as STEP-IN v5 (reference action, cap 320 tokens).
#   CUDA_VISIBLE_DEVICES=0 python stepin_v5/prev_all5_eval.py --out runs/stepin_v5_all5/prev_all5 --shard 0 --nshard 2
import argparse, json, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common4 import load_split, lang_of
ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default=os.path.join(ROOT, "checkpoints/etpa_final_all5_s0"))
ap.add_argument("--out", required=True)
ap.add_argument("--splits", default="calib,test,test_unseen")
ap.add_argument("--gen-per-lang", type=int, default=200)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
a = ap.parse_args()
if os.path.exists(os.path.join(a.out, "SKIP")):  # user 2026-12-17: old-model eval not needed
    print("skipped (SKIP file); all done", flush=True); sys.exit(0)
import soundfile as sf
from etpa_final import FinalETPA
final = FinalETPA.load(a.bundle, device="cuda:0")
os.makedirs(a.out, exist_ok=True)


def wav(c):
    w, _ = sf.read(os.path.join(c["_root"], c["audio"]["path"]), dtype="float32")
    return w.mean(axis=1) if w.ndim > 1 else w


def gen_sample(split):
    """Exactly the turns STEP-IN v5 writes messages for (stepin_v5/train_resp.py --gen-per-lang)."""
    ex = []
    for c in load_split(split):
        for t in c["turns"]:
            if t["action"] != "NONE" and (t.get("advice") or "").strip():
                ex.append({"c": c, "t": t["index"], "action": t["action"], "text": t["advice"]})
    ex.sort(key=lambda e: (e["c"]["id"], e["t"]))
    byl = {}
    for e in ex:
        byl.setdefault(lang_of(e["c"]), []).append(e)
    out = []
    for L in sorted(byl):
        v = byl[L][:]; random.Random(f"gen:{L}:{split}").shuffle(v); out += v[: a.gen_per_lang]
    out.sort(key=lambda e: (e["c"]["id"], e["t"]))
    return out


t0, n = time.time(), 0
for split in a.splits.split(","):
    f = os.path.join(a.out, f"dec_{split}.s{a.shard}.jsonl")
    done = {json.loads(l)["id"] for l in open(f)} if os.path.exists(f) else set()
    calls = load_split(split)[a.shard::a.nshard]
    with open(f, "a") as fh:
        for i, c in enumerate(calls):
            if c["id"] in done:
                continue
            w = wav(c)
            dec = [final.decide(w[: int(t["end_ms"] / 1000 * final.sr)]) for t in c["turns"]]
            fh.write(json.dumps({"id": c["id"], "lang": lang_of(c), "logits": [d["logits"] for d in dec]}) + "\n"); fh.flush()
            n += 1
            if i % 25 == 0:
                print(f"[prev {split} s{a.shard}] {i + 1}/{len(calls)} {(time.time() - t0) / max(1, n):.1f} s/call", flush=True)
    print(f"[prev {split}] decisions done", flush=True)
for split in ("test", "test_unseen"):
    f = os.path.join(a.out, f"gen_{split}.s{a.shard}.jsonl")
    done = {(json.loads(l)["call_id"], json.loads(l)["turn"]) for l in open(f)} if os.path.exists(f) else set()
    with open(f, "a") as fh:
        for e in gen_sample(split)[a.shard::a.nshard]:
            if (e["c"]["id"], e["t"]) in done:
                continue
            ids = []
            txt, secs = final.speak(wav(e["c"])[: int(e["c"]["turns"][e["t"]]["end_ms"] / 1000 * final.sr)], e["action"],
                                    on_token=lambda i: ids.append(i))
            ref = len(final.proc.tokenizer(e["text"], add_special_tokens=False)["input_ids"])
            fh.write(json.dumps({"call_id": e["c"]["id"], "lang": lang_of(e["c"]), "turn": e["t"], "action": e["action"],
                                 "reference": e["text"], "generated": txt, "gen_tokens": len(ids), "ref_tokens": ref,
                                 "hit_cap": len(ids) >= 320, "gen_latency_s": secs}, ensure_ascii=False) + "\n"); fh.flush()
    print(f"[prev {split}] messages done", flush=True)
print("all done", flush=True)
