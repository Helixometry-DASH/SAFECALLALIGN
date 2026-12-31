# Stage 1 (Listen): causal fraud perception. One forward pass per call, a decision token after
# every turn, LoRA on the language model only (audio encoder frozen, each turn encoded alone).
# Tasks: F fraud status, E evidence, H harm stage, K fraud type  (paper)
#        + S scenario (super-category) and R requested action (call-level, optional, --extra)
#        + optional temporary action head (--aux-act w > 0), dropped after this stage.
#   torchrun --nproc_per_node=4 stepin_v4/train_perc.py --out runs/stepin_v4_en/perc
import argparse, json, math, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common4 import *

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--batch", type=int, default=32, help="calls per update (all ranks)")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--head-lr", type=float, default=0.0, help="learning rate of the linear heads (0 = same as --lr)")
ap.add_argument("--warmup", type=float, default=0.03)
ap.add_argument("--lora-r", type=int, default=16)
ap.add_argument("--w", default="F=0.5,E=0.5,H=0.5,K=0.25,S=0.25,R=0.25")
ap.add_argument("--extra", type=int, default=1, help="1 = also learn scenario S and requested action R")
ap.add_argument("--aux-act", type=float, default=0.0)
ap.add_argument("--tasks", default="", help="single-task runs: e.g. S (overrides --extra/--aux-act)")
ap.add_argument("--dev-n", type=int, default=160, help="dev calls scored after each epoch")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--limit", type=int, default=0, help="smoke: first N train pairs")
ap.add_argument("--hold-types", default="", help="json with held_types (results/splits/pseudo_unseen_v1.json): their whole pairs "
                "are removed from train AND dev, so the ears never see these fraud families")
ap.add_argument("--drop-k", action="store_true", help="do not learn the 31-way fraud-type head K (ears learn general signs only)")
a = ap.parse_args()
_pid = os.path.join(a.out, ".pid")                # one run per output dir: skip if done, wait if in progress
if True:
    if os.path.exists(os.path.join(a.out, "best.json")):
        print(f"[skip] {a.out} already finished", flush=True); sys.exit(0)
    if os.path.exists(_pid):
        try:
            owner = int(open(_pid).read().split()[0])
            os.kill(owner, 0); alive = owner != os.getppid()     # same torchrun launch = not another run
        except Exception:
            alive = False
        if alive:
            print(f"[wait] {a.out} is being trained by another process", flush=True)
            while not os.path.exists(os.path.join(a.out, "best.json")):
                time.sleep(60)
            sys.exit(0)

import torch, torch.distributed as dist
RANK, WORLD, LOCAL = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))
if WORLD > 1:
    dist.init_process_group("nccl"); torch.cuda.set_device(LOCAL)
torch.manual_seed(a.seed); random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)
if int(os.environ.get("RANK", 0)) == 0:
    open(_pid, "w").write(f"{os.getppid()}\n")
LOG = open(os.path.join(a.out, "log.jsonl"), "a") if RANK == 0 else open(os.devnull, "w")
def log(r):
    if RANK == 0:
        r["time"] = time.strftime("%m-%d %H:%M:%S"); LOG.write(json.dumps(r) + "\n"); LOG.flush(); print(json.dumps(r), flush=True)

FT = fraud_types(); f2i = {f: i for i, f in enumerate(FT)}
PAIRS = {json.loads(l)["pair_id"]: json.loads(l) for _, f in lang_files("meta", "pairs.jsonl") for l in open(f)}
SC = sorted({p["super_category"] for p in PAIRS.values() if p["split"] == "train"})
RQ = sorted({p["requested_action"] for p in PAIRS.values() if p["split"] == "train"})
W = {k: float(v) for k, v in (x.split("=") for x in a.w.split(","))}
TASKS = ["F", "E", "H"] + ([] if a.drop_k else ["K"]) + (["S", "R"] if a.extra else []) + (["A"] if a.aux_act > 0 else [])
if a.aux_act > 0:
    W["A"] = a.aux_act
if a.tasks:
    TASKS = a.tasks.split(","); W = {k: 1.0 for k in TASKS}

def targets(c):
    y = labels(c, f2i); T = len(c["turns"]); fr = c["variant"] == "fraud"; p = PAIRS[c["pair_id"]]
    y["S"] = [SC.index(p["super_category"]) if fr and t >= MASK_PREFIX else -100 for t in range(T)]
    y["R"] = [RQ.index(p["requested_action"]) if fr and t >= MASK_PREFIX and p["requested_action"] in RQ else -100 for t in range(T)]
    y["A"] = [ACTIONS.index(t["action"]) for t in c["turns"]]
    return y

train = load_split("train"); dev = load_split("devsel"); HELD = []
if a.hold_types:
    HELD = sorted(json.load(open(a.hold_types))["held_types"])
    hp = {c["pair_id"] for c in train + dev if c["variant"] == "fraud" and c["fraud_type"] in HELD}
    n0 = (len(train), len(dev)); train = [c for c in train if c["pair_id"] not in hp]; dev = [c for c in dev if c["pair_id"] not in hp]
    assert not {c["fraud_type"] for c in train + dev if c["variant"] == "fraud"} & set(HELD)
    print(json.dumps({"held_types": HELD, "train_calls": [n0[0], len(train)], "dev_calls": [n0[1], len(dev)]}), flush=True)
if a.limit:
    keep = set(sorted({c["pair_id"] for c in train})[:a.limit]); train = [c for c in train if c["pair_id"] in keep]
rng = random.Random(a.seed); dsub = sorted(dev, key=lambda c: c["id"]); rng.shuffle(dsub); dsub = dsub[:a.dev_n]
M = Causal(device=f"cuda:{LOCAL}", lora_r=a.lora_r, grad_ckpt=True)
NC = {"F": 2, "E": 2, "H": len(HARM), "K": len(FT), "S": len(SC), "R": len(RQ), "A": 4}
heads = torch.nn.ModuleDict({k: torch.nn.Linear(M.H, NC[k]) for k in TASKS}).to(M.dev)
params = [p for p in M.m.parameters() if p.requires_grad] + list(heads.parameters())
log({"start": "perception", "held_types": HELD, "tasks": TASKS, "weights": {k: W[k] for k in TASKS}, "train_calls": len(train), "dev_calls": len(dsub),
     "fraud_types": len(FT), "scenarios": SC, "requests": RQ, "trainable_M": round(sum(p.numel() for p in params) / 1e6, 2), "world": WORLD})
lora_p = [p for p in M.m.parameters() if p.requires_grad]
opt = torch.optim.AdamW([{"params": lora_p, "lr": a.lr}, {"params": list(heads.parameters()), "lr": a.head_lr or a.lr}], weight_decay=0.0)
per_rank = a.batch // WORLD
upd_per_ep = len(train) // a.batch
total = upd_per_ep * a.epochs; warm = max(1, int(a.warmup * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: (u + 1) / warm if u < warm else 0.5 * (1 + math.cos(math.pi * (u - warm) / max(1, total - warm))))
ce = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")

def call_losses(c, grad=True):
    segs = turn_segments(c)
    with torch.set_grad_enabled(grad):
        z = M.encode(segs)
        y = targets(c); out = {}
        for k in TASKS:
            t = torch.tensor(y[k], device=M.dev)
            n = int((t != -100).sum())
            lg = heads[k](z)
            out[k] = (ce(lg, t), n, int(((lg.argmax(-1) == t) & (t != -100)).sum()))
    return out

@torch.no_grad()
def dev_eval(tag):
    M.m.eval(); S = {k: [0.0, 0, 0] for k in TASKS}
    for c in dsub[RANK::WORLD]:
        for k, (l, n, hit) in call_losses(c, grad=False).items():
            S[k][0] += float(l); S[k][1] += n; S[k][2] += hit
    if WORLD > 1:
        v = torch.tensor([x for k in TASKS for x in S[k]], device=M.dev, dtype=torch.float64); dist.all_reduce(v)
        for i, k in enumerate(TASKS):
            S[k] = v[3 * i: 3 * i + 3].tolist()
    M.m.train()
    r = {k: {"loss": round(S[k][0] / max(1, S[k][1]), 4), "acc": round(S[k][2] / max(1, S[k][1]), 4)} for k in TASKS}
    tot = sum(W[k] * r[k]["loss"] for k in TASKS if k != "A")
    log({"dev": tag, "weighted_perc_loss": round(tot, 4)} | r)
    return tot

best = dev_eval("epoch 0")
M.m.train(); upd = 0; t0 = time.time()
for ep in range(1, a.epochs + 1):
    order = train[:]; random.Random(a.seed * 1000 + ep).shuffle(order)
    order = order[: upd_per_ep * a.batch]
    for b0 in range(0, len(order), a.batch):
        mine = order[b0:b0 + a.batch][RANK::WORLD]
        S = {k: [0.0, 0] for k in TASKS}
        # normalise each task by its supervised-turn count over the WHOLE batch (all ranks)
        cnt = torch.tensor([float(sum(1 for c in mine for v in targets(c)[k] if v != -100)) for k in TASKS], device=M.dev)
        if WORLD > 1:
            dist.all_reduce(cnt)
        for c in mine:
            o = call_losses(c)
            loss = sum(W[k] * o[k][0] / max(1.0, float(cnt[i])) for i, k in enumerate(TASKS))
            (loss * WORLD).backward()
            for k in TASKS:
                S[k][0] += float(o[k][0]); S[k][1] += o[k][1]
        if WORLD > 1:
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad); p.grad /= WORLD
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step(); sched.step(); opt.zero_grad(); upd += 1
        if upd % 5 == 0 or upd == 1:
            log({"ep": ep, "upd": upd, "of": total, "lr": round(sched.get_last_lr()[0], 7), "grad_norm": round(gn, 3),
                 "rank0_loss": {k: round(S[k][0] / max(1, S[k][1]), 4) for k in TASKS},
                 "mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 1), "min_per_upd": round((time.time() - t0) / 60 / upd, 2)})
        if not all(math.isfinite(S[k][0]) for k in TASKS):
            log({"error": "non-finite loss", "upd": upd}); sys.exit(1)
    d = dev_eval(f"epoch {ep}")
    if RANK == 0:
        e = os.path.join(a.out, f"ep{ep}"); M.m.save_pretrained(os.path.join(e, "adapter"))
        torch.save({"heads": heads.state_dict(), "tasks": TASKS, "FT": FT, "SC": SC, "RQ": RQ}, os.path.join(e, "heads.pt"))
        if d < best:
            best = d; json.dump({"best_epoch": ep, "weighted_perc_loss": d}, open(os.path.join(a.out, "best.json"), "w"))
    if WORLD > 1:
        dist.barrier()
log({"done": True, "updates": upd, "gpu_h": round((time.time() - t0) / 3600 * WORLD, 2)})
if WORLD > 1:
    dist.destroy_process_group()
