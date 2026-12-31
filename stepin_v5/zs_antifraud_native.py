# -*- coding: utf-8 -*-
"""AntiFraud-SFT (TeleAntiFraud-28k) zero-shot on the CURRENT seen test split, with its OWN native prompt.

User request 12-29: the earlier row gave AntiFraud-SFT our 4-action prompt (it mostly role-played the callee) and was run
on the pre-12-04 split. Here the model is asked its native binary question (TeleAntiFraud-28k binary_classification
test prompt, verbatim) after every turn, hearing the call audio up to the end of that turn (Qwen2-Audio encoder:
the most recent 30 s, as for every Qwen2-Audio-based row). The reply's "is_fraud" is saved per turn; mapping to
actions (Appendix D.2 rule) and scoring are done by score_antifraud_native.py, so the raw answers stay reusable.

    CUDA_VISIBLE_DEVICES=g envs/fraudgen/bin/python stepin_v5/zs_antifraud_native.py --out runs/zs_native/AntiFraud-SFT
"""
import argparse, base64, glob, io, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from common4 import load_split, lang_of                                   # noqa: E402

MODEL = os.path.join(ROOT, "runs/zs/models/AntiFraud-SFT-native")   # AntiFraud-SFT weights + Qwen2-Audio-7B-Instruct tokenizer files, as the earlier officialtok dir
# TeleAntiFraud-28k hf/unzipped/binary/binary_classification/test.json, prompt of every item (verbatim)
SYSTEM = "\n按以下格式回答:\n<thinking>\n...\n</thinking>\n<answer>\n...\n</answer>\n"
USER = ("根据听到的音频内容，分析该通话是否涉及诈骗。\n\n请按照以下格式输出:\n\"<thinking>\n...(分析过程)\n</thinking>\n<answer>\n{\n"
        "  \"reason\": \"<reason_for_judgment>\",\n  \"confidence\": <confidence_level>,\n  \"is_fraud\": <true/false>\n}\n</answer>\"\n\n"
        "说明：\n- `reason`：字符串，简要总结判断原因。\n- `confidence`：浮点数，表示对判断结果的置信度，范围从0到1，1表示完全置信。\n"
        "- `is_fraud`：布尔值，表示该段音频是否涉及诈骗。`true`表示涉诈，`false`表示不涉诈。\n")
CAP_S = 30.0
RX = re.compile(r'"?is_fraud"?\s*[:：]\s*"?(true|false)', re.I)


def parse(txt):
    """-> (True/False/None, confidence or None). Last is_fraud in the reply (the <answer> block comes last)."""
    m = RX.findall(txt)
    v = None if not m else m[-1].lower() == "true"
    c = re.findall(r'"?confidence"?\s*[:：]\s*([0-9.]+)', txt)
    try:
        c = float(c[-1]) if c else None
    except ValueError:
        c = None
    return v, c


def wav_url(w, sr=16000):
    import soundfile as sf
    b = io.BytesIO(); sf.write(b, w, sr, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(b.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="calls per language (smoke test)")
    ap.add_argument("--gpu-util", type=float, default=0.45)
    ap.add_argument("--max-seqs", type=int, default=64)
    ap.add_argument("--chunk-calls", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=1024)
    a = ap.parse_args()
    import numpy as np, soundfile as sf
    from vllm import LLM, SamplingParams
    calls = load_split(a.split)
    if a.limit:
        per = {}
        calls = [c for c in calls if per.setdefault(lang_of(c), []).append(1) or len(per[lang_of(c)]) <= a.limit]
    os.makedirs(a.out, exist_ok=True)
    done = set()
    for f in glob.glob(os.path.join(a.out, f"*_{a.split}.jsonl")):
        done |= {json.loads(l)["id"] for l in open(f, encoding="utf-8") if l.strip()}
    todo = [c for c in calls if c["id"] not in done]
    print(f"[af] {len(calls)} calls, {len(todo)} to run, audio window last {CAP_S:.0f} s", flush=True)
    if not todo:
        return
    llm = LLM(model=MODEL, trust_remote_code=True, max_model_len=8192, gpu_memory_utilization=a.gpu_util,
              max_num_seqs=a.max_seqs, limit_mm_per_prompt={"audio": 1}, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    t0 = time.time(); nt = 0
    for c0 in range(0, len(todo), a.chunk_calls):
        part = todo[c0: c0 + a.chunk_calls]; convs, keys = [], []
        for c in part:
            w, sr = sf.read(os.path.join(c["_root"], c["audio"]["path"]), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            assert sr == 16000, sr
            for t in c["turns"]:
                e = int(t["end_ms"] / 1000 * sr); s = max(0, e - int(CAP_S * sr))
                convs.append([{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": wav_url(w[s:e])}},
                                                           {"type": "text", "text": USER}]}])
                keys.append((c, t["index"], round((e - s) / sr, 1)))
        outs = llm.chat(convs, sp, use_tqdm=False); nt += len(outs)
        rows = {}
        for (c, turn, secs), o in zip(keys, outs):
            txt = o.outputs[0].text; v, conf = parse(txt)
            rows.setdefault(c["id"], (c, []))[1].append({"turn": turn, "is_fraud": v, "confidence": conf, "audio_s": secs,
                                                          "n_tok": len(o.outputs[0].token_ids), "raw": txt[-400:]})
        for cid, (c, ds) in rows.items():
            with open(os.path.join(a.out, f"{lang_of(c)}_{a.split}.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": cid, "variant": c["variant"], "split": a.split, "model": MODEL,
                                     "prompt": "TeleAntiFraud-28k native binary", "audio_window_s": CAP_S,
                                     "decisions": ds}, ensure_ascii=False) + "\n")
        n = c0 + len(part); el = time.time() - t0
        print(f"[af] {n}/{len(todo)} calls  {nt} turns  {el / 60:.1f} min  ~{el / n * (len(todo) - n) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
