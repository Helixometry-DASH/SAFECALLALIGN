# -*- coding: utf-8 -*-
"""STEP-IN v2, Phase B1 - a FAST streaming perception distilled from the English ETPA model.

ETPA re-encodes the whole audio prefix at every turn (T passes per call, cost ~ T^2).
The student is the STEP-IN streaming encoder (stepin/common.py StepInModel: every turn's
audio encoded on its own, ONE causal LLM pass per call, a decision token after each turn;
with a KV cache each new turn costs only its own tokens). It starts from the STEP-IN SFT
checkpoint and learns, with a new LoRA, to reproduce ETPA's decision state per turn:

  L = (1 - cos(z_t, h_t)) + ||z_t - h_t||^2 / ||h_t||^2                 feature match
    + KL(ETPA action || W_act z_t) + 0.5 sum_k KL(ETPA aux_k || W_k z_t)  ETPA heads, frozen
    + 0.5 CE(W_act z_t, gold action)                                     labels

h_t, ETPA logits and aux probabilities come from runs/stepin_v2/feat (Phase A). Because z_t
lives in ETPA's feature space, the Phase-A decision head (initialised from ETPA's action head)
runs on the student unchanged.

    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 stepin_v2/distill.py --out runs/stepin_v2/distill
"""
import argparse, collections, json, math, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "stepin"))
from common import *  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--init", default="runs/stepin_en/sft_s0/ep2")
ap.add_argument("--feat", default="runs/stepin_v2/feat")
ap.add_argument("--bundle", default="checkpoints/etpa_final_v1")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--w-aux", type=float, default=0.5)
ap.add_argument("--w-gold", type=float, default=0.5)
ap.add_argument("--dev-calls", type=int, default=60)
ap.add_argument("--limit", type=int, default=0, help="smoke test: first N train calls")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

import torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist
RANK, WORLD, LOCAL = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
if WORLD > 1:
    dist.init_process_group("nccl"); torch.cuda.set_device(LOCAL)
torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)
LOG = open(os.path.join(a.out, "log.jsonl"), "a") if RANK == 0 else open(os.devnull, "w")
def log(r):
    r["time"] = time.strftime("%m-%d %H:%M:%S"); LOG.write(json.dumps(r) + "\n"); LOG.flush()
    if RANK == 0: print(json.dumps(r), flush=True)

M = StepInModel(device=f"cuda:{LOCAL}", sft_adapter=[os.path.join(a.init, "adapter")], new_lora=True, grad_ckpt=True)
dev = M.dev
sd = torch.load(os.path.join(a.bundle, "action", "heads.pt"), map_location="cpu")
TH = nn.ModuleDict({k: nn.Linear(2048, sd[k + ".weight"].shape[0]) for k in ("action", "z_fraud", "z_evid", "z_harm")})
TH.load_state_dict({k: v.float() for k, v in sd.items() if k.split(".")[0] in TH})
TH = TH.to(dev).float().requires_grad_(False)


def teacher(split, c):
    x = torch.load(os.path.join(a.feat, split, c["id"] + ".pt"))
    return {k: v.float().to(dev) for k, v in x.items()}


def call_loss(c, split, st):
    T_ = teacher(split, c)
    z = M.encode(turn_segments(c))                       # (T, 2048) fp32
    h = T_["h"]
    l_cos = (1 - F.cosine_similarity(z, h, dim=-1)).mean()
    l_mse = ((z - h) ** 2).sum(-1).div((h ** 2).sum(-1)).mean()
    la = F.log_softmax(TH["action"](z), -1)
    l_act = F.kl_div(la, F.log_softmax(T_["logits"], -1), log_target=True, reduction="batchmean")
    l_aux = sum(F.kl_div(F.log_softmax(TH[k](z), -1), T_[k].clamp_min(1e-6), reduction="batchmean")
                for k in ("z_fraud", "z_evid", "z_harm"))
    gold = torch.tensor([A2I[t["action"]] for t in c["turns"]], device=dev)
    l_gold = F.nll_loss(la, gold)
    for k, v in (("cos", l_cos), ("mse", l_mse), ("kl_act", l_act), ("kl_aux", l_aux), ("ce_gold", l_gold)):
        st[k] += float(v)
    st["agree"] += float((la.argmax(-1) == T_["logits"].argmax(-1)).float().mean())
    return l_cos + l_mse + l_act + a.w_aux * l_aux + a.w_gold * l_gold


@torch.no_grad()
def dev_eval():
    M.m.eval(); st = collections.defaultdict(float)
    for c in DEV:
        call_loss(c, "devsel", st)
    M.m.train()
    return {k: round(v / len(DEV), 4) for k, v in st.items()}


TR = [c for c in load_split("train") if os.path.exists(os.path.join(a.feat, "train", c["id"] + ".pt"))]
if a.limit:
    TR = TR[: a.limit]
DEV = [c for c in load_split("devsel") if os.path.exists(os.path.join(a.feat, "devsel", c["id"] + ".pt"))]
DEV = random.Random(1).sample(DEV, min(a.dev_calls, len(DEV)))
params = [p for p in M.m.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
per_ep = max(1, len(TR) // a.batch); total = per_ep * a.epochs; warm = max(1, int(0.03 * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: (u + 1) / warm if u < warm else 0.5 * (1 + math.cos(math.pi * (u - warm) / max(1, total - warm))))
json.dump(vars(a) | {"updates": total, "train_calls": len(TR)}, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
log({"start": "distill", "train_calls": len(TR), "updates": total, "trainable_M": sum(p.numel() for p in params) / 1e6})
if RANK == 0:
    log({"dev_upd": 0} | dev_eval())
upd, t0, best = 0, time.time(), None
M.m.train()
for ep in range(a.epochs):
    order = TR[:]; random.Random(a.seed * 1000 + ep).shuffle(order)
    for b0 in range(0, per_ep * a.batch, a.batch):
        tu = time.time(); batch = order[b0:b0 + a.batch]
        st = collections.defaultdict(float)
        for c in batch[RANK::WORLD]:
            (call_loss(c, "train", st) / len(batch)).backward()
        if WORLD > 1:
            for p in params:
                if p.grad is None: p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
            ks = sorted(st); v = torch.tensor([st[k] for k in ks], dtype=torch.float64, device=dev); dist.all_reduce(v)
            st = dict(zip(ks, v.tolist()))
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        upd += 1
        log({"upd": upd, "ep": ep, "sec": round(time.time() - tu, 1)} | {k: round(v / len(batch), 4) for k, v in st.items()})
    if RANK == 0:
        r = dev_eval(); log({"dev_upd": upd, "ep": ep + 1} | r)
        M.save(os.path.join(a.out, f"ep{ep + 1}"))
        score = r["cos"] + r["kl_act"]
        if best is None or score < best[0]:
            best = (score, ep + 1)
            json.dump({"best_epoch": ep + 1, "dev": r}, open(os.path.join(a.out, "best.json"), "w"), indent=1)
    if WORLD > 1:
        dist.barrier()
log({"done": True, "updates": upd, "wall_h": round((time.time() - t0) / 3600, 2), "best_epoch": best[1] if best else None})
