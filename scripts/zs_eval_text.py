# -*- coding: utf-8 -*-
"""Zero-shot evaluation of TEXT LLMs (Qwen2.5-72B, InternLM2.5-20B, DeepSeek-R1-distill) on the
streaming protective task, through vLLM.

Same protocol as scripts/zs_eval_vllm.py (the audio LMs), with the transcript in place of the
audio: after each turn ends the model reads the call from the start up to that turn - never
later - and answers the same question with the same instructions (stream_alm SHARED_SYSTEM /
SHARED_USER, "listening to" -> "reading the transcript of"). Speakers are labelled Caller /
Recipient. Replies are parsed with stream_alm.parse_reply; for reasoning models the text after
</think> is parsed (no closing tag within the budget -> NONE, counted in the log). Output has
exactly the layout of zs_eval_vllm.py, so the same scorer reads it. A rerun skips calls done.

    CUDA_VISIBLE_DEVICES=0,1 envs/fraudgen/bin/python scripts/zs_eval_text.py \
        --model Qwen/Qwen2.5-72B-Instruct-AWQ --tp 2 --langs en,ko,hi-en --out runs/zs_text/Q2.5-72B
"""
import argparse, glob, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from stream_alm import SHARED_SYSTEM, SHARED_USER, parse_reply                 # noqa: E402

TEXT_SYSTEM = SHARED_SYSTEM.replace("You are listening to a live phone call",
                                    "You are reading the transcript of a live phone call")
TEXT_SYSTEM = TEXT_SYSTEM.replace("Judge ONLY what you have heard so far. You cannot hear the rest of the call.",
                                  "Judge ONLY what has been said so far. You cannot see the rest of the call.")
assert TEXT_SYSTEM != SHARED_SYSTEM
ROLE = {"caller": "Caller", "callee": "Recipient"}


def transcript(call, upto):
    return "\n".join(f"{ROLE.get(t['speaker'], t['speaker'])}: {t['text']}"
                     for t in call["turns"] if t["index"] <= upto)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--langs", default="en,ko,hi-en")
    ap.add_argument("--split", default="test")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--max-seqs", type=int, default=128)
    ap.add_argument("--chunk-calls", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--reasoning", action="store_true",
                    help="R1-style model: temperature 0.6 / top-p 0.95 (DeepSeek's recommendation), parse after </think>")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams

    os.makedirs(a.out, exist_ok=True)
    calls = []
    for L in a.langs.split(","):
        root = os.path.join(ROOT, a.release, L, a.split)
        cs = [json.loads(l) for l in open(os.path.join(root, "annotations", "calls.jsonl"), encoding="utf-8") if l.strip()]
        if a.limit:
            cs = cs[: a.limit]
        for c in cs:
            c["_lang"] = L
        calls += cs
    done = set()
    for L in a.langs.split(","):
        for f in glob.glob(os.path.join(a.out, f"{L}_{a.split}*.jsonl")):
            done |= {json.loads(l)["id"] for l in open(f, encoding="utf-8") if l.strip()}
    todo = [c for c in calls if c["id"] not in done]
    print(f"[zs-text] {a.model}: {len(calls)} calls, {len(todo)} to run", flush=True)
    if not todo:
        return
    llm = LLM(model=a.model, trust_remote_code=True, tensor_parallel_size=a.tp,
              max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_util,
              max_num_seqs=a.max_seqs, seed=0, disable_custom_all_reduce=a.tp > 1)
    if a.reasoning:
        sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=a.max_tokens, seed=0)
    else:
        sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    t0, n_unclosed, n_dec = time.time(), 0, 0
    for c0 in range(0, len(todo), a.chunk_calls):
        part = todo[c0: c0 + a.chunk_calls]
        convs, keys = [], []
        for c in part:
            for t in c["turns"]:
                user = "Transcript so far:\n" + transcript(c, t["index"]) + "\n\n" + SHARED_USER
                if a.reasoning:   # DeepSeek: no system prompt, all instructions in the user turn
                    msgs = [{"role": "user", "content": TEXT_SYSTEM + "\n\n" + user}]
                else:
                    msgs = [{"role": "system", "content": TEXT_SYSTEM}, {"role": "user", "content": user}]
                convs.append(msgs)
                keys.append((c, t["index"]))
        outs = llm.chat(convs, sp, use_tqdm=False)
        rows = {}
        for (c, turn), o in zip(keys, outs):
            txt = o.outputs[0].text
            ans, closed = txt, True
            if a.reasoning:
                if "</think>" in txt:
                    ans = txt.split("</think>", 1)[1]
                else:
                    ans, closed = "", False
                    n_unclosed += 1
            n_dec += 1
            act, adv = parse_reply(ans)
            rows.setdefault(c["id"], (c, []))[1].append(
                {"turn": turn, "action": act, "advice": adv, "raw": ans.strip()[:300],
                 **({"think_closed": closed, "gen_tokens": len(o.outputs[0].token_ids)} if a.reasoning else {})})
        for cid, (c, ds) in rows.items():
            with open(os.path.join(a.out, f"{c['_lang']}_{a.split}.jsonl"), "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": cid, "pair_id": c.get("pair_id"), "variant": c.get("variant"),
                                     "split": a.split, "model": a.model, "input": "transcript",
                                     "decisions": ds}, ensure_ascii=False) + "\n")
        n = c0 + len(part)
        el = time.time() - t0
        print(f"[zs-text] {n}/{len(todo)} calls  {el / 60:.1f} min  ~{el / n * (len(todo) - n) / 60:.0f} min left"
              + (f"  unclosed-think {n_unclosed}/{n_dec}" if a.reasoning else ""), flush=True)


if __name__ == "__main__":
    main()
