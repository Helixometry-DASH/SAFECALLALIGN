# Stage 4 (Protect): protective response alignment on top of the frozen Stage-1 model.
# A response-specific LoRA adapter (Stage-1 adapter merged and frozen underneath) writes the message
# for (X_<=t, a_t). Input: the same per-turn audio sequence with decision tokens, then
#   <|im_end|>\n<|im_start|>assistant\n[ACTION] message<|im_end|>
#   --mode sft : NLL of the reference message on protective train turns
#   --mode dpo : DPO on same-context, same-action message preferences, frozen SFT reference
#   --mode gen : greedy messages for protective turns of a split (reference action), for evaluation
import argparse, collections, json, math, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common4 import *
ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["sft", "dpo", "gen"])
ap.add_argument("--perc", required=True, help="Stage-1 checkpoint dir (adapter merged, frozen)")
ap.add_argument("--init", default="", help="response adapter to start from (dpo, gen)")
ap.add_argument("--out", required=True)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--batch", type=int, default=48)
ap.add_argument("--max-points", type=int, default=6)
ap.add_argument("--beta", type=float, default=0.1)
ap.add_argument("--split", default="test")
ap.add_argument("--max-new", type=int, default=320,
                help="v5: 320 (Hindi reference messages: median 136, max 287 tokens; 80 cut every one)")
ap.add_argument("--gen-per-lang", type=int, default=0, help="gen: a fixed random sample of N protective turns per language (0 = all)")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
if a.mode != "gen" and os.path.exists(os.path.join(a.out, "adapter", "adapter_config.json")):
    print(f"[skip] {a.out} already trained", flush=True); sys.exit(0)
_pid = os.path.join(a.out, f".pid_{a.mode}")
if os.path.exists(_pid):                           # another launch is on it: wait for its result
    try:
        owner = int(open(_pid).read().split()[0]); os.kill(owner, 0); alive = owner != os.getppid()
    except Exception:
        alive = False
    if alive:
        print(f"[wait] {a.out} {a.mode} is running in another process", flush=True)
        done = (lambda: os.path.exists(os.path.join(a.out, "adapter", "adapter_config.json"))) if a.mode != "gen" else \
               (lambda: os.path.exists(os.path.join(a.out, f"gen_{a.split}.done")))
        while not done():
            time.sleep(60)
        sys.exit(0)
import torch, torch.distributed as dist
from peft import PeftModel, LoraConfig, get_peft_model
RANK, WORLD, LOCAL = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))
if WORLD > 1:
    dist.init_process_group("nccl"); torch.cuda.set_device(LOCAL)
torch.manual_seed(a.seed); random.seed(a.seed); os.makedirs(a.out, exist_ok=True)
if RANK == 0:
    open(_pid, "w").write(f"{os.getppid()}\n")
LOG = open(os.path.join(a.out, f"log_{a.mode}.jsonl"), "a") if RANK == 0 else open(os.devnull, "w")
def log(r):
    if RANK == 0:
        r["time"] = time.strftime("%m-%d %H:%M:%S"); LOG.write(json.dumps(r) + "\n"); LOG.flush(); print(json.dumps(r), flush=True)

M = Causal(device=f"cuda:{LOCAL}", adapter=os.path.join(a.perc, "adapter"), grad_ckpt=(a.mode != "gen"))
M.m = M.m.merge_and_unload()                         # Stage 1 merged and frozen
for p in M.m.parameters():
    p.requires_grad_(False)
tm = [f"model.layers.{i}.{n}" for i in range(M.m.config.text_config.num_hidden_layers)
      for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
if a.init:
    M.m = PeftModel.from_pretrained(M.m, a.init, is_trainable=(a.mode == "dpo"))
else:
    M.m = get_peft_model(M.m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=tm))
END = M.tok.convert_tokens_to_ids("<|im_end|>")


def tail_ids(action):
    return M.tok(f"<|im_end|>\n<|im_start|>assistant\n[{action}] ", add_special_tokens=False)["input_ids"]


def msg_logprob(segs, action, text):
    """sum log pi_U(message | X_<=t, a) over the message tokens (+ end token)."""
    mid = M.tok(text, add_special_tokens=False)["input_ids"] + [END]
    h, ids = M.hidden(segs, tail_ids(action) + mid)
    n = len(mid)
    lg = M.lm_head(h[-n - 1:-1]).float()
    return torch.log_softmax(lg, -1).gather(1, torch.tensor(mid, device=M.dev)[:, None]).sum(), n


def examples(split, cap):
    out = []
    for c in load_split(split):
        prot = [t for t in c["turns"] if t["action"] != "NONE" and (t.get("advice") or "").strip()]
        random.Random(f"{a.seed}:{c['id']}").shuffle(prot)
        for t in (prot[:cap] if cap else prot):
            out.append({"c": c, "t": t["index"], "action": t["action"], "text": t["advice"]})
    return out


if a.mode == "gen":
    M.m.eval()
    ex = examples(a.split, 0); ex.sort(key=lambda e: (e["c"]["id"], e["t"]))
    if a.gen_per_lang:                               # same sample for every model (fixed seed, sorted order)
        byl = {}
        for e in ex:
            byl.setdefault(lang_of(e["c"]), []).append(e)
        ex = []
        for L in sorted(byl):
            v = byl[L][:]; random.Random(f"gen:{L}:{a.split}").shuffle(v); ex += v[: a.gen_per_lang]
        ex.sort(key=lambda e: (e["c"]["id"], e["t"]))
    if a.limit:
        ex = ex[: a.limit]
    SH, NS = int(os.environ.get("GEN_SHARD", RANK)), int(os.environ.get("GEN_NSHARD", WORLD))   # single-GPU shards (no dist)
    mine = ex[SH::NS]
    f = os.path.join(a.out, f"gen_{a.split}.r{SH}.jsonl")
    done = {(json.loads(l)["call_id"], json.loads(l)["turn"]) for l in open(f)} if os.path.exists(f) else set()
    from transformers import DynamicCache
    with open(f, "a") as fh, torch.no_grad():
        for i, e in enumerate(mine):
            if (e["c"]["id"], e["t"]) in done:
                continue
            segs = turn_segments(e["c"])[: e["t"] + 1]
            t0 = time.time()
            inp, ids = M.build(segs, tail_ids(e["action"]))
            cache = DynamicCache()
            out = M.m(**inp, past_key_values=cache, use_cache=True, return_dict=True)
            pos = inp["position_ids"]; nxt = int(pos[..., -1].max()) + 1
            keep = (ids[0] != M.dec_id)                          # what generated tokens may attend to
            gen = []
            h = out.logits[0, -1]
            for _ in range(a.max_new):
                tok = int(M.lm_head(h.to(M.lm_head.weight.dtype)).argmax())
                if tok == END:
                    break
                gen.append(tok)
                keep = torch.cat([keep, torch.ones(1, dtype=torch.bool, device=M.dev)])
                msk = torch.zeros(1, 1, 1, keep.shape[0], dtype=M.dtype, device=M.dev).masked_fill_(~keep[None, None, None], torch.finfo(M.dtype).min)
                p_ = torch.full((3, 1, 1), nxt, device=M.dev, dtype=pos.dtype); nxt += 1
                emb = M.inner.get_input_embeddings()(torch.tensor([[tok]], device=M.dev))
                out = M.m(inputs_embeds=emb, attention_mask=msk, position_ids=p_, past_key_values=cache, use_cache=True, return_dict=True)
                h = out.logits[0, -1]
            txt = M.tok.decode(gen, skip_special_tokens=True).strip()
            fh.write(json.dumps({"call_id": e["c"]["id"], "lang": lang_of(e["c"]), "turn": e["t"], "action": e["action"],
                                 "reference": e["text"], "generated": txt, "gen_tokens": len(gen),
                                 "ref_tokens": len(M.tok(e["text"], add_special_tokens=False)["input_ids"]),
                                 "hit_cap": len(gen) >= a.max_new,
                                 "gen_latency_s": round(time.time() - t0, 3)}, ensure_ascii=False) + "\n"); fh.flush()
            if i % 50 == 0:
                print(f"[gen r{RANK}] {i}/{len(mine)} {txt[:90]}", flush=True)
    log({"gen_done": a.split, "rank": RANK})
    if WORLD > 1:
        dist.barrier()
    if "GEN_NSHARD" in os.environ:                   # standalone shards: the one that sees all shards complete marks done
        got = set()
        for s in range(NS):
            p = os.path.join(a.out, f"gen_{a.split}.r{s}.jsonl")
            if os.path.exists(p):
                got |= {(json.loads(l)["call_id"], json.loads(l)["turn"]) for l in open(p)}
        if got >= {(e["c"]["id"], e["t"]) for e in ex}:
            open(os.path.join(a.out, f"gen_{a.split}.done"), "w").write("ok\n")
    elif RANK == 0:
        open(os.path.join(a.out, f"gen_{a.split}.done"), "w").write("ok\n")
    sys.exit(0)

# ---------------------------------------------------------------- training data
if a.mode == "sft":
    ex = examples("train", a.max_points)
    random.Random(a.seed).shuffle(ex)
else:
    byid = {c["id"]: c for c in load_split("train")}; ex = []
    for p in map(json.loads, (l for _, f in lang_files("train", "annotations", "preferences.jsonl") for l in open(f, encoding="utf-8"))):
        ch = p["chosen"]
        if p["id"] not in byid or ch["action"] == "NONE" or not ch["response"].strip():
            continue
        for r in p["rejected"]:
            if r["action"] == ch["action"] and r["response"].strip() and r["response"].strip() != ch["response"].strip():
                ex.append({"c": byid[p["id"]], "t": p["turn"], "action": ch["action"], "good": ch["response"], "bad": r["response"],
                           "family": r.get("reject_family")})
    random.Random(a.seed).shuffle(ex)
    log({"dpo_pairs": len(ex), "families": collections.Counter(e["family"] for e in ex)})
if a.limit:
    ex = ex[: a.limit]
vex = examples("devsel", 2)[: (8 if a.limit else 200)]
params = [p for p in M.m.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
per_rank = max(1, a.batch // WORLD)
total = max(1, (len(ex) * a.epochs) // a.batch)
warm = max(1, int(0.03 * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: (u + 1) / warm if u < warm else 0.5 * (1 + math.cos(math.pi * (u - warm) / max(1, total - warm))))
log({"mode": a.mode, "examples": len(ex), "updates": total, "trainable_M": round(sum(p.numel() for p in params) / 1e6, 2)})


@torch.no_grad()
def val_nll():
    M.m.eval(); s = n = 0.0
    for e in vex[RANK::WORLD]:
        lp, k = msg_logprob(turn_segments(e["c"])[: e["t"] + 1], e["action"], e["text"]); s += float(-lp); n += k
    v = torch.tensor([s, n], device=M.dev, dtype=torch.float64)
    if WORLD > 1:
        dist.all_reduce(v)
    M.m.train(); return float(v[0] / v[1])


REF = {}
if a.mode == "dpo":                                       # frozen SFT reference log-probs, computed once
    with torch.no_grad():
        M.m.eval()
        for i, e in enumerate(ex):
            if i % WORLD == RANK:
                segs = turn_segments(e["c"])[: e["t"] + 1]
                REF[i] = (float(msg_logprob(segs, e["action"], e["good"])[0]), float(msg_logprob(segs, e["action"], e["bad"])[0]))
        M.m.train()
log({"val_nll_start": round(val_nll(), 4)})
upd = 0; t0 = time.time(); run = []
for ep in range(a.epochs):
    order = list(range(len(ex))); random.Random(a.seed * 10 + ep).shuffle(order)
    for b0 in range(0, total * a.batch if a.epochs == 1 else len(order), a.batch):
        idx = [i for i in order[b0:b0 + a.batch] if i % WORLD == RANK] if a.mode == "dpo" else order[b0:b0 + a.batch][RANK::WORLD]
        if not order[b0:b0 + a.batch]:
            break
        for i in idx:
            e = ex[i]; segs = turn_segments(e["c"])[: e["t"] + 1]
            if a.mode == "sft":
                lp, k = msg_logprob(segs, e["action"], e["text"]); loss = -lp / k / a.batch * WORLD
                run.append(float(-lp / k))
            else:
                g, _ = msg_logprob(segs, e["action"], e["good"]); b, _ = msg_logprob(segs, e["action"], e["bad"])
                d = a.beta * ((g - REF[i][0]) - (b - REF[i][1])); loss = -torch.nn.functional.logsigmoid(d) / max(1, len(order[b0:b0 + a.batch])) * WORLD
                run.append(float(d > 0))
            loss.backward()
        if WORLD > 1:
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad); p.grad /= WORLD
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(); upd += 1
        if upd % 5 == 0:
            log({"upd": upd, "of": total * (a.epochs if a.mode == "dpo" else 1), ("nll" if a.mode == "sft" else "pair_acc"): round(sum(run) / max(1, len(run)), 4),
                 "min_per_upd": round((time.time() - t0) / 60 / upd, 2)}); run = []
log({"val_nll_end": round(val_nll(), 4), "updates": upd})
if RANK == 0:
    M.m.save_pretrained(os.path.join(a.out, "adapter"))
if WORLD > 1:
    dist.barrier(); dist.destroy_process_group()
