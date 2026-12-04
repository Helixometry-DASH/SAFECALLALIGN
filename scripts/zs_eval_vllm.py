# -*- coding: utf-8 -*-
"""Zero-shot evaluation of any audio LM on the streaming protective task, through vLLM.

Same protocol as the ETPA evaluation (scripts/etpa_final.py): after each turn ends, the model
hears the call audio from the start up to that moment - never later - and answers the shared
question. Same instructions and question as the zero-shot row already in the paper
(scripts/stream_alm.py --prompt shared): SHARED_SYSTEM as the system prompt, the audio plus
SHARED_USER as the user turn. The reply is parsed with stream_alm.parse_reply into one of
NONE / CAUTION / STRONG / REMEDIATE, and the dump has exactly the layout score_decisions.py
reads.

Every decision point of every call is one independent request, so vLLM batches them all.
Results are written per call as they finish; a rerun skips calls already written.

    CUDA_VISIBLE_DEVICES=4 envs/fraudgen/bin/python scripts/zs_eval_vllm.py \
        --model Qwen/Qwen2.5-Omni-3B --langs en,ko,zh --split test --out runs/zs/Q2.5-O-3B
"""
import argparse, base64, io, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from stream_alm import SHARED_SYSTEM, SHARED_USER, parse_reply                 # noqa: E402

# Models whose audio encoder takes at most 30 s (Whisper-style, no chunking): they hear the
# most recent 30 s before the decision. Recorded in every output row.
MAX_AUDIO_S = {"Qwen2Audio": 30.0, "Kimia": 30.0}
# Kimi-Audio has no chat template: vLLM only builds its prompt for speech-to-text. Its own
# format (vllm/model_executor/models/kimi_audio.py) is used directly, instructions first.
KIMI = ("<|im_kimia_user_msg_start|>{text}\n<|im_media_begin|><|im_kimia_text_blank|><|im_media_end|>"
        "<|im_msg_end|><|im_kimia_assistant_msg_start|>")


def wav_url(w, sr=16000):
    import soundfile as sf
    b = io.BytesIO()
    sf.write(b, w, sr, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(b.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--langs", default="en,ko,zh")
    ap.add_argument("--split", default="test")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="calls per language (smoke test)")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--max-seqs", type=int, default=32)
    ap.add_argument("--chunk-calls", type=int, default=40, help="calls per vLLM batch")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--moe-backend", default="",
                    help="e.g. triton: FlashInfer's CUTLASS MoE kernel cannot be compiled on this box")
    ap.add_argument("--max-batched-tokens", type=int, default=0,
                    help="raise vLLM's token budget (and with it the encoder cache) for long audio")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1, help="split the calls over several GPUs")
    ap.add_argument("--no-system", action="store_true",
                    help="put the instructions in the user turn (models that reject a system role)")
    a = ap.parse_args()
    import numpy as np, soundfile as sf
    from vllm import LLM, SamplingParams
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(a.model, trust_remote_code=True)
    arch = (cfg.architectures or [""])[0]
    # never ask for more context than the model has (Qwen2-Audio: 8,192)
    lim = [getattr(x, "max_position_embeddings", None)
           for x in (cfg, getattr(cfg, "text_config", None), getattr(cfg, "thinker_config", None)) if x]
    lim = [int(v) for v in lim if v]
    if lim and min(lim) < a.max_model_len:
        a.max_model_len = min(lim)
    cap = next((v for k, v in MAX_AUDIO_S.items() if k in arch), None)
    os.makedirs(a.out, exist_ok=True)
    calls = []
    for L in a.langs.split(","):
        root = os.path.join(ROOT, a.release, L, a.split)
        ap_ = os.path.join(root, "annotations", "calls.jsonl")
        if os.path.exists(ap_) and os.path.getsize(ap_):
            cs = [json.loads(l) for l in open(ap_, encoding="utf-8")]
        else:
            # not annotated yet (Hindi/Hinglish): inference needs only the audio and where each
            # turn ends, both in the audio metadata; scoring waits for the labels
            cs = []
            for var in ("fraud", "benign"):
                md = os.path.join(root, var, "audio_meta")
                for f in sorted(x for x in os.listdir(md) if x.endswith(".json")):
                    m = json.load(open(os.path.join(md, f), encoding="utf-8"))
                    cs.append({"id": f"{m['pair_id']}__{var}", "pair_id": m["pair_id"], "variant": var,
                               "audio": {"path": os.path.join(var, "audio", f"{m['pair_id']}.flac")},   # release layout
                               "turns": [{"index": t["index"], "end_ms": t["end_ms"]} for t in m["turns"]]})
        if a.limit:
            cs = cs[: a.limit]
        for c in cs:
            c["_root"], c["_lang"] = root, L
        calls += cs
    import glob
    done = set()
    for L in a.langs.split(","):                 # every shard's file counts as done
        for f in glob.glob(os.path.join(a.out, f"{L}_{a.split}*.jsonl")):
            done |= {json.loads(l)["id"] for l in open(f, encoding="utf-8") if l.strip()}
    calls = [c for i, c in enumerate(calls) if i % a.shards == a.shard]
    todo = [c for c in calls if c["id"] not in done]
    suffix = f".s{a.shard}" if a.shards > 1 else ""
    print(f"[zs] {a.model} ({arch}): {len(calls)} calls, {len(todo)} to run"
          + (f", audio window last {cap:.0f} s" if cap else ", full audio prefix"), flush=True)
    if not todo:
        return
    llm = LLM(model=a.model, trust_remote_code=True, tensor_parallel_size=a.tp,
              max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util,
              max_num_seqs=a.max_seqs, limit_mm_per_prompt={"audio": 1}, seed=0,
              **({"max_num_batched_tokens": a.max_batched_tokens} if a.max_batched_tokens else {}),
              **({"moe_backend": a.moe_backend} if a.moe_backend else {}),
              # GPUs on this box cannot always reach each other directly; NCCL works everywhere
              **({"disable_custom_all_reduce": True} if a.tp > 1 else {}))
    # Kimi-Audio writes its end marker as text and keeps going: stop there
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens,
                        stop=["[EOS]"] if "Kimia" in arch else None)
    t0 = time.time()
    for c0 in range(0, len(todo), a.chunk_calls):
        part = todo[c0: c0 + a.chunk_calls]
        convs, keys = [], []
        for c in part:
            w, sr = sf.read(os.path.join(c["_root"], c["audio"]["path"]), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            assert sr == 16000, sr
            for t in c["turns"]:
                end = t.get("end_ms")
                if not end:
                    continue
                e = int(end / 1000 * sr)
                s = max(0, e - int(cap * sr)) if cap else 0
                if "Kimia" in arch:
                    ids = llm.get_tokenizer().encode(KIMI.format(text=SHARED_SYSTEM + "\n\n" + SHARED_USER))
                    # vLLM's Kimi encoder breaks on a batch of clips of different lengths
                    # (features arrive as a list): every clip is made exactly 30 s by
                    # silence BEFORE it - nothing from later in the call is added.
                    clip = w[s:e]
                    if len(clip) < int(cap * sr):
                        clip = np.concatenate([np.zeros(int(cap * sr) - len(clip), dtype=np.float32), clip])
                    convs.append({"prompt_token_ids": ids, "multi_modal_data": {"audio": (clip, sr)}})
                    keys.append((c, t["index"], round((e - s) / sr, 1)))
                    continue
                audio = [{"type": "audio_url", "audio_url": {"url": wav_url(w[s:e])}}]
                if a.no_system:
                    msgs = [{"role": "user", "content": audio + [{"type": "text",
                             "text": SHARED_SYSTEM + "\n\n" + SHARED_USER}]}]
                else:
                    msgs = [{"role": "system", "content": SHARED_SYSTEM},
                            {"role": "user", "content": audio + [{"type": "text", "text": SHARED_USER}]}]
                convs.append(msgs)
                keys.append((c, t["index"], round((e - s) / sr, 1)))
        outs = (llm.generate(convs, sp, use_tqdm=False) if "Kimia" in arch
                else llm.chat(convs, sp, use_tqdm=False))
        rows = {}
        for (c, turn, secs), o in zip(keys, outs):
            txt = o.outputs[0].text
            act, adv = parse_reply(txt)
            rows.setdefault(c["id"], (c, []))[1].append(
                {"turn": turn, "action": act, "advice": adv, "raw": txt[:300], "audio_s": secs})
        for cid, (c, ds) in rows.items():
            with open(os.path.join(a.out, f"{c['_lang']}_{a.split}{suffix}.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": cid, "pair_id": c.get("pair_id"), "variant": c.get("variant"),
                                     "split": a.split, "model": a.model, "audio_window_s": cap,
                                     "decisions": ds}, ensure_ascii=False) + "\n")
        n = c0 + len(part)
        el = time.time() - t0
        print(f"[zs] {n}/{len(todo)} calls  {el / 60:.1f} min  ~{el / n * (len(todo) - n) / 60:.0f} min left",
              flush=True)


if __name__ == "__main__":
    main()
