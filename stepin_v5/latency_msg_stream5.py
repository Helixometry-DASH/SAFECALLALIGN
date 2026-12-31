"""Streaming latency of the Stage-4 message writer (user request 12-28). Same writer, prompt and greedy decoding as
train_resp.py --mode gen; same 200 protective turns as runs/stepin_v5_all5/latency (40 per language). Per item, with
torch.cuda.synchronize():
  prefill_s     : building the prompt + one forward over the whole call audio so far (what a separate writer pays)
  ttft_s        : prefill + first generated token          (time to first token, if tokens are streamed to TTS)
  first_sent_s  : time until the first sentence ends (. ! ? 。 ！ ？ ।) or 25 tokens, whichever first
  total_s       : whole message
  decode_ms_tok : mean time per generated token after the first
  cached_*      : the same numbers WITHOUT the prefill, i.e. if the writer continued from the decision model's KV cache
                  (an estimate: the action tail tokens still need one short forward, measured as tail_s)
    python stepin_v5/latency_msg_stream5.py --items runs/stepin_v5_all5/latency/gen_test.r0.jsonl --out X.json
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "scripts")]
from common4 import *
import torch
from peft import PeftModel
from transformers import DynamicCache

ap = argparse.ArgumentParser()
ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--perc", default="runs/stepin_v5_all5/perc_C/ep3"); ap.add_argument("--writer", default="runs/stepin_v5_all5/resp_dpo/adapter")
ap.add_argument("--max-new", type=int, default=320); ap.add_argument("--warmup", type=int, default=5)
a = ap.parse_args()
torch.set_num_threads(2)
M = Causal(device="cuda:0", adapter=os.path.join(a.perc, "adapter"), grad_ckpt=False)
M.m = M.m.merge_and_unload()
for p in M.m.parameters():
    p.requires_grad_(False)
M.m = PeftModel.from_pretrained(M.m, a.writer); M.m.eval()
END = M.tok.convert_tokens_to_ids("<|im_end|>")
STOP = set(".!?。！？।")
sync = torch.cuda.synchronize
calls = {c["id"]: c for c in load_split("test")}
items = [json.loads(l) for l in open(a.items)]
rows = []
with torch.no_grad():
    for i, it in enumerate(items):
        c = calls[it["call_id"]]; segs = turn_segments(c)[: it["turn"] + 1]
        tail = M.tok(f"<|im_end|>\n<|im_start|>assistant\n[{it['action']}] ", add_special_tokens=False)["input_ids"]
        sync(); t0 = time.time()
        inp, ids = M.build(segs, tail); cache = DynamicCache()
        out = M.m(**inp, past_key_values=cache, use_cache=True, return_dict=True); sync(); t_pre = time.time()
        pos = inp["position_ids"]; nxt = int(pos[..., -1].max()) + 1; keep = (ids[0] != M.dec_id)
        h = out.logits[0, -1]; gen, t_first, t_sent, ts = [], None, None, []
        for k in range(a.max_new):
            tok = int(M.lm_head(h.to(M.lm_head.weight.dtype)).argmax()); now = time.time(); ts.append(now)
            if t_first is None:
                t_first = now
            if tok == END:
                break
            gen.append(tok)
            if t_sent is None and (any(ch in STOP for ch in M.tok.decode([tok])) or len(gen) >= 25):
                t_sent = now
            keep = torch.cat([keep, torch.ones(1, dtype=torch.bool, device=M.dev)])
            msk = torch.zeros(1, 1, 1, keep.shape[0], dtype=M.dtype, device=M.dev).masked_fill_(~keep[None, None, None], torch.finfo(M.dtype).min)
            p_ = torch.full((3, 1, 1), nxt, device=M.dev, dtype=pos.dtype); nxt += 1
            emb = M.inner.get_input_embeddings()(torch.tensor([[tok]], device=M.dev))
            out = M.m(inputs_embeds=emb, attention_mask=msk, position_ids=p_, past_key_values=cache, use_cache=True, return_dict=True)
            h = out.logits[0, -1]
        sync(); t_end = time.time(); t_sent = t_sent or t_end
        # tail-only forward: what remains if the call prefix is already cached (continue from the decision model)
        tl = torch.tensor([tail], device=M.dev); sync(); t1 = time.time()
        pre_len = int(pos[..., -1].max()) + 1 - len(tail)
        M.m(inputs_embeds=M.inner.get_input_embeddings()(tl),
            position_ids=torch.arange(pre_len, pre_len + len(tail), device=M.dev)[None, None].expand(3, 1, -1), use_cache=False, return_dict=True)
        sync(); tail_s = time.time() - t1
        dec = (ts[-1] - ts[0]) / max(1, len(ts) - 1) if len(ts) > 1 else 0.0
        r = {"call_id": it["call_id"], "turn": it["turn"], "lang": it["lang"], "warm": i < a.warmup, "audio_s": round(sum(len(s) for s in segs) / 16000, 1),
             "gen_tokens": len(gen), "prefill_s": round(t_pre - t0, 4), "ttft_s": round(t_first - t0, 4), "first_sent_s": round(t_sent - t0, 4),
             "total_s": round(t_end - t0, 4), "decode_ms_tok": round(1000 * dec, 2), "tail_s": round(tail_s, 4),
             "cached_ttft_s": round(tail_s + (t_first - t_pre), 4), "cached_first_sent_s": round(tail_s + (t_sent - t_pre), 4),
             "cached_total_s": round(tail_s + (t_end - t_pre), 4)}
        rows.append(r)
        if i % 20 == 0:
            print(json.dumps(r), flush=True)


def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))] if v else None


R = [r for r in rows if not r["warm"]]
K = ("prefill_s", "ttft_s", "first_sent_s", "total_s", "decode_ms_tok", "cached_ttft_s", "cached_first_sent_s", "cached_total_s")
summ = {"n": len(R), "overall": {k: {"p50": pct([r[k] for r in R], .5), "p90": pct([r[k] for r in R], .9), "mean": round(sum(r[k] for r in R) / len(R), 4)} for k in K},
        "by_lang": {L: {k: pct([r[k] for r in R if r["lang"] == L], .5) for k in K} for L in sorted({r["lang"] for r in R})}}
json.dump({"summary": summ, "rows": rows}, open(a.out, "w"), indent=1)
print(json.dumps(summ, indent=1))
