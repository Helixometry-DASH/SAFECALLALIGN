# -*- coding: utf-8 -*-
"""Greedy advice for a FIXED set of turns, with the gold action given, for one adapter.

Used to pick a stage-3 checkpoint on val without spending a full streaming eval per
checkpoint. Every system is asked the same turns with the same (gold) action, so a
judge comparing two of these files compares the words and nothing else. Output is in
the decisions format judge_advice.py and advice_metrics.py read.

Selection is on VAL. The checkpoint picked here is the only one evaluated on test.
"""
import argparse, collections, json, os, random

from etpa_advice_sft import SYSTEM, ASK, build_examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    ap.add_argument("--sft-run", default="checkpoints/etpa_stage1_v1")
    ap.add_argument("--adapter", required=True, help="dir holding an advice adapter")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--split", default="val")
    ap.add_argument("--per-call", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7,
                    help="differs from the trainer's val seed (1), so these are not "
                         "the 120 turns training-time validation watched")
    ap.add_argument("--max-new", type=int, default=72)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch, soundfile as sf
    from transformers import AutoProcessor
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration as Thinker
    from peft import PeftModel

    root = os.path.join(a.release, a.lang, a.split)
    calls = [json.loads(l) for l in open(os.path.join(root, "annotations",
                                                      "calls.jsonl"), encoding="utf-8")]
    ex = build_examples(calls, root)
    random.Random(a.seed).shuffle(ex)
    per = collections.Counter(); pts = []
    for e in ex:
        if per[e["id"]] < a.per_call:
            pts.append(e); per[e["id"]] += 1
    pts.sort(key=lambda e: (e["id"], e["turn"]))
    pts = pts[a.shard::a.nshards]
    print(f"[gen] {len(pts)} turns (shard {a.shard}/{a.nshards})", flush=True)

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    base = Thinker.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda:0",
                                   attn_implementation="sdpa")
    merged = PeftModel.from_pretrained(base, os.path.join(a.sft_run, "adapter"),
                                       is_trainable=False).merge_and_unload()
    model = PeftModel.from_pretrained(merged, a.adapter, is_trainable=False).eval()
    sr = getattr(proc.feature_extractor, "sampling_rate", 16000)

    by = collections.defaultdict(list)
    for i, e in enumerate(pts):
        w, _ = sf.read(e["audio_path"], dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        audio = w[: int(e["audio_end_ms"] / 1000 * sr)]
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [
                    {"type": "audio", "audio": audio},
                    {"type": "text", "text": ASK.format(act=e["action"])}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True,
                                        tokenize=False)
        inp = proc(text=text, audio=[audio], sampling_rate=sr, return_tensors="pt")
        inp = {k: (v.to(model.device) if hasattr(v, "to") else v)
               for k, v in inp.items()}
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=a.max_new, do_sample=False,
                               eos_token_id=eos, pad_token_id=eos)
        raw = tok.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=False)
        adv = raw.split("<|im_end|>")[0].split("<|im_start|>")[0].strip()
        by[e["id"]].append({"turn": e["turn"], "action": e["action"], "advice": adv})
        if (i + 1) % 25 == 0:
            print(f"[gen] {i+1}/{len(pts)}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for cid, d in by.items():
            fh.write(json.dumps({"id": cid, "decisions": d}) + "\n")
    print(f"[gen] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
