# -*- coding: utf-8 -*-
"""Exp. 3 (gradient accuracy) and Exp. 4 (zero-advantage groups) at ONE fixed checkpoint
and ONE fixed batch of calls.

For each call the policy log-probs lp = log pi(. | z_t, s) come from one LLM pass.
  exact   g*      = d E[J] / d theta       (TIPO lattice; fraud calls)
                    d P_alarm / d theta    (TIPO lattice; benign calls)
  sampled g_G     = 1/(G-1) sum_i (R_i - mean R) d log p(tau_i) / d theta   (unbiased)
          g_G^raw = 1/G     sum_i (R_i - mean R) d log p(tau_i) / d theta   (E = (1-1/G) g*, Prop. 1)
Everything is linear in d/d(logits), so it is computed in two spaces:
  * logit space: d/d(pre-softmax head logits) of every (t, s), all calls concatenated -
    cheap, --reps-logit repetitions per G
  * parameter space: the full trainable gradient (LoRA + head) = J^T g_logit, through one
    retained LLM graph per call; the 120 M-dim vectors are compressed with a count sketch
    (2^18 buckets, preserves inner products) so --reps-param repetitions fit in memory.
Metrics vs the exact gradient: cosine, relative error ||g_G - g*|| / ||g*||, and total
variance E||g_G - E g_G||^2 / ||g*||^2. Exp. 4: share of groups whose G returns are all
equal (zero advantage) on fraud calls, and with all-equal alarm outcomes on benign calls.

    CUDA_VISIBLE_DEVICES=5 python stepin/grad_study.py --ckpt runs/stepin_en/sft_s0/ep2 \
        --out results/stepin_en/grad_study_sft_s0.json
"""
import argparse, json, math, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="checkpoint (adapter/ + head.pt)")
ap.add_argument("--init", default=None, help="SFT dir the checkpoint was trained from, if stage >= 2")
ap.add_argument("--pairs", type=int, default=16, help="fixed batch: 16 pairs = 32 calls")
ap.add_argument("--Gs", default="4,8,16,32")
ap.add_argument("--reps-logit", type=int, default=1000)
ap.add_argument("--reps-param", type=int, default=30)
ap.add_argument("--zero-reps", type=int, default=2000)
ap.add_argument("--sketch-bits", type=int, default=18)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
import torch
from peft import PeftModel
Gs = [int(x) for x in a.Gs.split(",")]
torch.manual_seed(a.seed)
gen = torch.Generator().manual_seed(a.seed)

train = load_split("train")
pp = sorted({c["pair_id"] for c in train})
random.Random(a.seed).shuffle(pp)
keep = set(pp[:a.pairs])
batch = [c for c in train if c["pair_id"] in keep]
batch.sort(key=lambda c: (c["pair_id"], c["variant"]))

if a.init:
    M = StepInModel(device="cuda:0", sft_adapter=os.path.join(a.init, "adapter"), new_lora=False, grad_ckpt=True)
else:
    M = StepInModel(device="cuda:0", new_lora=False, grad_ckpt=True)
M.m = PeftModel.from_pretrained(M.m, os.path.join(a.ckpt, "adapter"), is_trainable=True)
M.load_head(a.ckpt)
M.m.train()
for n, p in M.m.named_parameters():
    if "lora" not in n:
        p.requires_grad_(False)
params = [p for p in M.m.parameters() if p.requires_grad] + list(M.head.parameters())
dev = M.dev
NP = sum(p.numel() for p in params)
D = 1 << a.sketch_bits
g_idx = torch.Generator(device="cpu").manual_seed(1234)
BUCK = torch.randint(0, D, (NP,), generator=g_idx).to(dev)
SIGN = (torch.randint(0, 2, (NP,), generator=g_idx) * 2 - 1).to(dev, torch.float32)
def sketch(grads):
    v = torch.cat([g.reshape(-1).float() for g in grads])
    return torch.zeros(D, device=dev).index_add_(0, BUCK, v * SIGN)

def sampled_logit_grad(lp_np, c, G, kind, tb, unbiased=True):
    """d/d(logits) of the sampled surrogate, via autograd on a CPU copy of the logits."""
    x = torch.tensor(lp_np, dtype=torch.float64, requires_grad=True)
    L = torch.log_softmax(x, -1)
    acts, sts = sample_trajectories(L.detach(), G, gen=gen)
    if kind == "J":
        Rv = torch.tensor([traj_return(t, c, tables=tb) for t in acts.tolist()], dtype=torch.float64)
    else:
        Rv = (acts != NONE).any(1).double()
    zero = bool(Rv.max() == Rv.min())
    s = ((Rv - Rv.mean()) * traj_logprob(L, acts, sts)).sum() / ((G - 1) if unbiased else G)
    return torch.autograd.grad(s, x)[0], zero

t0 = time.time()
rec = {"ckpt": a.ckpt, "calls": len(batch), "Gs": Gs, "params_M": NP / 1e6}
# ---- per call: one LLM pass, exact logit gradient, and the J^T g maps
logit_exact, logit_samp, logit_raw = {"J": [], "A": []}, {}, {}
param_exact = {"J": torch.zeros(D, device=dev), "A": torch.zeros(D, device=dev)}
param_samp = {(k, G): [torch.zeros(D, device=dev) for _ in range(a.reps_param)] for k in ("J", "A") for G in Gs}
zero = {(k, G): [] for k in ("J", "A") for G in Gs}
per_call = []
for G in Gs:
    for k in ("J", "A"):
        logit_samp[(k, G)] = [[] for _ in range(a.reps_logit)]
        logit_raw[(k, G)] = [[] for _ in range(a.reps_logit)]
for ci, c in enumerate(batch):
    kind = "J" if c["variant"] == "fraud" else "A"
    tb = reward_tables(c)
    z = M.encode(turn_segments(c))
    T = z.shape[0]
    e = M.head["e"].weight
    zn = torch.nn.functional.layer_norm(z, (z.shape[-1],))
    xin = torch.cat([zn[:, None, :].expand(T, 4, z.shape[1]), e[None].expand(T, -1, -1)], -1)
    logits = M.head["W"](xin)                                    # (T, 4, 4) pre-softmax
    lg = logits.detach().double().cpu()
    # exact
    xe = lg.clone().requires_grad_(True)
    o = lattice(torch.log_softmax(xe, -1), c, tables=tb)
    ge = torch.autograd.grad(o["J"] if kind == "J" else o["P_alarm"], xe)[0]
    logit_exact[kind].append(ge.flatten())
    def to_param(gl):
        gr = torch.autograd.grad(logits, params, grad_outputs=gl.to(dev, logits.dtype), retain_graph=True, allow_unused=True)
        return sketch([g if g is not None else torch.zeros_like(p) for g, p in zip(gr, params)])
    param_exact[kind] += to_param(ge)
    for G in Gs:
        for r in range(a.reps_logit):
            g, zf = sampled_logit_grad(lg, c, G, kind, tb)
            logit_samp[(kind, G)][r].append(g.flatten())
            logit_raw[(kind, G)][r].append(g.flatten() * (G - 1) / G)
            if r < a.reps_param:
                param_samp[(kind, G)][r] += to_param(g)
        zz = [sampled_logit_grad(lg, c, G, kind, tb)[1] for _ in range(a.zero_reps)]
        zero[(kind, G)] += zz
        per_call.append({"id": c["id"], "kind": kind, "G": G, "zero_rate": float(np.mean(zz)),
                         "p_alarm": float(o["P_alarm"]), "J": float(o["J"]), "T": T})
    del logits, z, xin
    torch.cuda.empty_cache()
    print(f"[grad] {ci + 1}/{len(batch)} {c['id']} T={T} {time.time() - t0:.0f}s", flush=True)

def stats(exact, samples):
    ex = exact / exact.norm()
    cos = [float(torch.dot(s, exact) / (s.norm() * exact.norm() + 1e-30)) for s in samples]
    rel = [float((s - exact).norm() / exact.norm()) for s in samples]
    S = torch.stack(samples)
    var = float(((S - S.mean(0)) ** 2).sum(1).mean() / exact.norm() ** 2)
    bias = float((S.mean(0) - exact).norm() / exact.norm())
    q = lambda v: [round(float(np.mean(v)), 4), round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    return {"cosine_mean_lo_hi": q(cos), "rel_error_mean_lo_hi": q(rel), "rel_variance": round(var, 5),
            "rel_bias_of_mean": round(bias, 4), "n": len(samples)}

res = {}
for k in ("J", "A"):
    ex_l = torch.cat(logit_exact[k])
    for G in Gs:
        res[f"{k}_G{G}"] = {
            "logit_space": stats(ex_l, [torch.cat(r) for r in logit_samp[(k, G)]]),
            "logit_space_uncorrected_1_over_G": stats(ex_l, [torch.cat(r) for r in logit_raw[(k, G)]]),
            "param_space_sketch": stats(param_exact[k].cpu().double(), [s.cpu().double() for s in param_samp[(k, G)]]),
            "zero_advantage_share": round(float(np.mean(zero[(k, G)])), 4),
        }
rec["results"] = res
rec["per_call"] = per_call          # zero-advantage rate vs the call's exact alarm probability
rec["note"] = ("J = protective utility on the 16 fraud calls; A = alarm probability on the 16 benign "
               "calls. Sampled estimator is the unbiased mean-centred GRPO gradient (1/(G-1)); the "
               "'uncorrected' rows use 1/G, whose mean is (1-1/G) of the exact gradient (Prop. 1).")
rec["seconds"] = round(time.time() - t0)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(rec, open(a.out, "w"), indent=1)
for kk, v in res.items():
    print(kk, "cos", v["logit_space"]["cosine_mean_lo_hi"][0], "param cos", v["param_space_sketch"]["cosine_mean_lo_hi"][0],
          "relerr", v["logit_space"]["rel_error_mean_lo_hi"][0], "zero-adv", v["zero_advantage_share"])
