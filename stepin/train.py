# -*- coding: utf-8 -*-
"""STEP-IN English-only training: stage 1 SFT, the pi_ref cache, and the Stage-2 optimisers
compared in the GRPO experiments (all share the SFT checkpoint, reward, KL, data order).

  --method sft     stage 1: action CE under teacher-forced states + message NLL      -> pi_ref
  --method ref     cache log pi_ref(a | z_t, s) for every train call (once per SFT seed)
  --method tipo    exact lattice: -E_F[J] + beta E[KL_traj] + mu (E_B[P_alarm] - delta)   (Eq. 6)
  --method cgrpo   constrained, mean-centred GRPO: same exact KL_traj and false-alarm
                   Lagrangian, but J and P_alarm gradients are SAMPLED with G trajectories
                   (unbiased: 1/(G-1) leave-one-out scaling, Prop. 1), no std, no clipping
  --method grpo    standard GRPO: std-normalised advantages, 1/|tau| length normalisation,
                   k3 KL estimator, unconstrained (benign interventions cost c_u each)
  --method drgrpo  Dr. GRPO: mean-centred advantages, no std / length normalisation, k3 KL

    CUDA_VISIBLE_DEVICES=5 python stepin/train.py --method sft --seed 0 --out runs/stepin_en/sft_s0
"""
import argparse, collections, json, math, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--method", required=True, choices=["sft", "ref", "tipo", "cgrpo", "grpo", "drgrpo", "stepdpo", "eto", "stepin3", "refresp"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--init", default=None, help="checkpoint(s) to start from, comma list merged in order "
                "(SFT, or SFT,ETO for traj. DPO + GRPO); head and pi_ref cache come from the last")
ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--batch", type=int, default=32, help="calls per update, fraud:benign = 1:1")
ap.add_argument("--max-updates", type=int, default=0)
ap.add_argument("--kappa", type=float, default=1.0, help="SFT message loss weight")
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--ref-dir", default=None, help="where pi_ref caches live (stage 3: the SFT checkpoint)")
ap.add_argument("--lambda-p", type=float, default=0.1)
ap.add_argument("--lambda-r", type=float, default=0.5)
ap.add_argument("--margin", type=float, default=1.0)
ap.add_argument("--beta-r", type=float, default=0.1)
ap.add_argument("--resp-k", type=int, default=4, help="response-DPO pairs per update")
ap.add_argument("--beta-dpo", type=float, default=0.1, help="DPO temperature (step DPO, ETO)")
ap.add_argument("--beta", type=float, default=0.05)
ap.add_argument("--delta", type=float, default=0.04)
ap.add_argument("--eta", type=float, default=0.05)
ap.add_argument("--mu0", type=float, default=0.0)
ap.add_argument("--ema", type=float, default=0.9, help="running average of benign alarm prob.")
ap.add_argument("--eval-every", type=int, default=0, help="Dev-select curve every N updates (Exp. 2)")
ap.add_argument("--eval-dev-pairs", type=int, default=100)
ap.add_argument("--no-save", action="store_true", help="LR search: score in-process, keep no weights")
ap.add_argument("--final-dev-eval", action="store_true", help="score the final policy on ALL of Dev-select")
ap.add_argument("--ckpt-every", type=int, default=0, help="save adapter every N updates (Exp. 2)")
ap.add_argument("--limit-pairs", type=int, default=0, help="smoke tests only")
ap.add_argument("--warmup", type=float, default=0.03)
ap.add_argument("--clip", type=float, default=1.0)
a = ap.parse_args()

import torch
import torch.distributed as dist
RANK, WORLD, LOCAL = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
if WORLD > 1:                 # torchrun: each rank takes half of every batch, grads summed
    dist.init_process_group("nccl")
    torch.cuda.set_device(LOCAL)
DEVSTR = f"cuda:{LOCAL}"
torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)
LOG = open(os.path.join(a.out, "log.jsonl"), "a") if RANK == 0 else open(os.devnull, "w")
def log(rec):
    if RANK != 0:
        return
    rec["time"] = time.strftime("%m-%d %H:%M:%S")
    LOG.write(json.dumps(rec) + "\n"); LOG.flush(); print(json.dumps(rec), flush=True)

train = load_split("train")
byid = {c["id"]: c for c in train}
pairs = sorted({c["pair_id"] for c in train})
twin = {(c["pair_id"], c["variant"]): c for c in train}
pairs = [p for p in pairs if (p, "fraud") in twin and (p, "benign") in twin]
if a.limit_pairs:
    pairs = pairs[:a.limit_pairs]
    train = [c for c in train if c["pair_id"] in set(pairs)]

def epoch_order(ep):
    """Same order for every method of a seed: equal updates see equal data."""
    pp = pairs[:]
    random.Random(a.seed * 1000 + ep).shuffle(pp)
    return pp

grad_ckpt = a.method not in ("ref", "refresp")
if a.method == "sft":
    M = StepInModel(device=DEVSTR, grad_ckpt=True)
else:
    assert a.init, "--init SFT run dir needed"
    INITS = a.init.split(",")
    M = StepInModel(device=DEVSTR, sft_adapter=[os.path.join(x, "adapter") for x in INITS],
                    new_lora=a.method not in ("ref", "refresp"), grad_ckpt=grad_ckpt)
    a.init = INITS[-1]
    M.load_head(a.init)
dev = M.dev

# ------------------------------------------------------------------ pi_ref cache
if a.method == "ref":
    M.m.eval()
    out = {}
    t0 = time.time()
    with torch.no_grad():
        for i, c in enumerate(train):
            out[c["id"]] = M.policy_logits(M.encode(turn_segments(c))).cpu()
            if i % 100 == 0:
                print(f"[ref] {i}/{len(train)} {time.time()-t0:.0f}s", flush=True)
    torch.save(out, os.path.join(a.init, "ref_logp_train.pt"))
    print("[ref] saved", os.path.join(a.init, "ref_logp_train.pt"))
    sys.exit(0)

def _state_of(prior):
    s = 0
    for x in prior or []:
        if x["action"] != "NONE":
            s = NEXT_STATE[A2I[x["action"]]]
    return s

STEP_PAIRS, TRAJ_PAIRS = collections.defaultdict(list), collections.defaultdict(list)
if a.method == "stepdpo":
    for p in (json.loads(l) for l in open(os.path.join(REL, "train", "annotations", "preferences.jsonl"))):
        if p["id"] not in byid:
            continue
        s0_ = _state_of(p["prior_interventions"])
        for r in p["rejected"]:
            if r["action"] != p["chosen"]["action"]:
                STEP_PAIRS[p["id"]].append((p["turn"], s0_, A2I[p["chosen"]["action"]], A2I[r["action"]]))
if a.method == "eto":
    for t in (json.loads(l) for l in open(os.path.join(REL, "train", "annotations", "trajectories.jsonl"))):
        if t["id"] not in byid:
            continue
        def steps(tau):
            s_, out = 0, []
            for x in sorted(tau, key=lambda y: y["turn"]):
                a_ = A2I[x["action"]]
                out.append((x["turn"], s_, a_))
                if a_ != NONE:
                    s_ = NEXT_STATE[a_]
            return out
        TRAJ_PAIRS[t["id"]].append((steps(t["tau_plus"]), steps(t["tau_minus"])))
if a.method in ("stepdpo", "eto"):
    log({"pairs": "step" if a.method == "stepdpo" else "trajectory",
         "n": sum(map(len, (STEP_PAIRS if a.method == "stepdpo" else TRAJ_PAIRS).values())),
         "calls_with_pairs": len(STEP_PAIRS if a.method == "stepdpo" else TRAJ_PAIRS)})

# response DPO (stage 3): existing same-action preference pairs only (59 in English train)
RESP = []
if a.method in ("stepin3", "refresp"):
    for p in (json.loads(l) for l in open(os.path.join(REL, "train", "annotations", "preferences.jsonl"))):
        ch = p["chosen"]
        if p["id"] not in byid or ch["action"] == "NONE":
            continue
        for r in p["rejected"]:
            if r["action"] == ch["action"] and r["response"].strip() and ch["response"].strip() != r["response"].strip():
                RESP.append((p["id"], p["turn"], A2I[ch["action"]], ch["response"], r["response"]))
    log({"resp_pairs": len(RESP)})
REF_DIR = a.ref_dir or a.init
if a.method == "refresp":
    M.m.eval(); out = []
    with torch.no_grad():
        for cid, t, act, good, bad in RESP:
            segs = turn_segments(byid[cid])[: t + 1]
            out.append((float(M.message_logprob(segs, act, good)), float(M.message_logprob(segs, act, bad))))
    torch.save(out, os.path.join(a.init, "resp_ref.pt"))
    print("[refresp] saved", len(out), os.path.join(a.init, "resp_ref.pt")); sys.exit(0)
REF = None
if a.method != "sft":
    REF = torch.load(os.path.join(REF_DIR, "ref_logp_train.pt"))
RESP_REF = torch.load(os.path.join(REF_DIR, "resp_ref.pt")) if a.method == "stepin3" else None
LAST_Q = {}

# ------------------------------------------------------------------ optimiser
lr = a.lr or (1e-4 if a.method == "sft" else 5e-5)
params = [p for p in M.m.parameters() if p.requires_grad] + list(M.head.parameters())
opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
per_ep = len(pairs) // (a.batch // 2)
total = per_ep * a.epochs
if a.max_updates:
    total = min(total, a.max_updates)
warm = max(1, int(a.warmup * total))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda u: (u + 1) / warm if u < warm else 0.5 * (1 + math.cos(math.pi * (u - warm) / max(1, total - warm))))
json.dump(vars(a) | {"lr_used": lr, "updates": total, "pairs": len(pairs)},
          open(os.path.join(a.out, "meta.json"), "w"), indent=1)
log({"start": a.method, "updates": total, "lr": lr, "trainable_M": sum(p.numel() for p in params) / 1e6})

gen = torch.Generator(device="cpu").manual_seed(10_000 + a.seed)
mu, pB = a.mu0, None
tables = {}
def tab(c):
    if c["id"] not in tables:
        tables[c["id"]] = reward_tables(c)
    return tables[c["id"]]

def sync():
    torch.cuda.synchronize()

def call_loss(c, nF, nB, stats):
    """Loss for one call (already divided by the batch's fraud / benign counts)."""
    fraud = c["variant"] == "fraud"
    segs = turn_segments(c)
    sync(); t0 = time.time()
    z = M.encode(segs)
    lp = M.policy_logits(z)
    sync(); stats["t_fwd"] += time.time() - t0; t0 = time.time()
    loss = lp.new_zeros(())
    if a.method == "sft":
        gs = gold_states(c)
        gold = [A2I[t["action"]] for t in c["turns"]]
        T = len(gs)
        l_act = -lp[torch.arange(T), torch.tensor(gs), torch.tensor(gold)].mean()
        loss = l_act / (nF + nB)
        stats["act"] += float(l_act)
        prot = [i for i, t in enumerate(c["turns"]) if t["action"] != "NONE" and (t.get("advice") or "").strip()]
        if fraud and prot and a.kappa > 0:
            k = prot[int(torch.randint(len(prot), (1,), generator=gen))]
            lm = M.message_logprob(segs[:k + 1], A2I[c["turns"][k]["action"]], c["turns"][k]["advice"])
            loss = loss - a.kappa * lm / nF
            stats["msg"] += float(-lm)
        sync(); stats["t_obj"] += time.time() - t0
        return loss
    ref = REF[c["id"]].to(dev)
    if a.method in ("stepdpo", "eto"):
        PP = STEP_PAIRS[c["id"]] if a.method == "stepdpo" else TRAJ_PAIRS[c["id"]]
        nP = stats.setdefault("_npairs", 0.0)
        terms = []
        for pr in PP:
            if a.method == "stepdpo":
                t, s_, ap_, an_ = pr
                d = (lp[t, s_, ap_] - ref[t, s_, ap_]) - (lp[t, s_, an_] - ref[t, s_, an_])
            else:
                plus, minus = pr
                lpp = sum(lp[t, s_, x] - ref[t, s_, x] for t, s_, x in plus)
                lpm = sum(lp[t, s_, x] - ref[t, s_, x] for t, s_, x in minus)
                d = lpp - lpm
            terms.append(-torch.nn.functional.logsigmoid(a.beta_dpo * d))
            stats["acc"] += float(d > 0)
        stats["_npairs"] = nP + len(terms)
        if terms:
            loss = torch.stack(terms).sum() / max(1, BATCH_PAIRS[0])
            stats["dpo"] += float(torch.stack(terms).sum())
        sync(); stats["t_obj"] += time.time() - t0
        return loss
    if a.method == "stepin3":
        # q_theta(c, t): log-odds of intervening from s0 at turn t (Eq. 7), kept in the graph
        LAST_Q[c["id"]] = torch.log(-torch.expm1(lp[:, 0, NONE].clamp(max=-1e-6))) - lp[:, 0, NONE]
    if a.method in ("tipo", "stepin3"):
        o = lattice(lp, c, logp_ref=ref, tables=tab(c))
        if fraud:
            loss = -o["J"] / nF
            stats["J"] += float(o["J"]); stats["ev"] += o["n_events"]
        else:
            loss = mu * o["P_alarm"] / nB
            stats["PA"] += float(o["P_alarm"])
        loss = loss + a.beta * o["KL"] / (nF + nB)
        stats["KL"] += float(o["KL"])
    else:
        G = a.G
        acts, sts = sample_trajectories(lp.detach().float().cpu(), G, gen=gen)
        tb = tab(c)
        R = torch.tensor([traj_return(x, c, tables=tb) for x in acts.tolist()], dtype=torch.float32)
        C = (acts != NONE).any(1).float()
        acts, sts = acts.to(dev), sts.to(dev)
        lpt = traj_logprob(lp, acts, sts)                       # (G,)
        if fraud:
            stats["J_s"] += float(R.mean()); stats["ev"] += len(c["_win"])
            stats["zeroF"] += float(R.max() == R.min()); stats["nF"] += 1
        else:
            stats["PA_s"] += float(C.mean())
            stats["zeroB"] += float(C.max() == C.min()); stats["nB"] += 1
        if a.method == "cgrpo":
            o = lattice(lp, c, logp_ref=ref, tables=tb)          # exact KL_traj only
            if fraud:
                adv = (R - R.mean()).to(dev)
                loss = -(adv * lpt).sum() / (G - 1) / nF        # unbiased grad of J
            else:
                adv = (C - C.mean()).to(dev)
                loss = mu * (adv * lpt).sum() / (G - 1) / nB     # unbiased grad of P_alarm
            loss = loss + a.beta * o["KL"] / (nF + nB)
            stats["KL"] += float(o["KL"])
        else:
            T = lp.shape[0]
            tt = torch.arange(T, device=dev)[None].expand_as(acts)
            lr_ = ref[tt, sts, acts] - lp[tt, sts, acts]          # log(ref/pi) at samples
            k3 = (lr_.exp() - lr_ - 1)                            # (G, T)
            if a.method == "grpo":
                adv = ((R - R.mean()) / (R.std(unbiased=False) + 1e-4)).to(dev)
                loss = -(adv * lpt / T).mean() + a.beta * k3.mean()
            else:                                                 # Dr. GRPO
                adv = (R - R.mean()).to(dev)
                loss = -(adv * lpt).mean() + a.beta * k3.sum(1).mean()
            loss = loss / (nF + nB)
            stats["KL"] += float(k3.sum(1).mean())
    sync(); stats["t_obj"] += time.time() - t0
    return loss

# ------------------------------------------------------------------ loop
EV = None
def dev_eval(upd, train_sec):
    """Exp. 2 curve point: calibrate tau_s0 on the 100 benign calls, tune the other
    thresholds and score on the first --eval-dev-pairs Dev-select pairs. Its own time is
    NOT counted as training compute."""
    global EV
    import evallib
    if EV is None:
        cal = load_split("calib")
        dv = load_split("devsel")
        keep = set(sorted({c["pair_id"] for c in dv if c["variant"] == "fraud"})[:a.eval_dev_pairs])
        EV = (cal, [c for c in dv if c["pair_id"] in keep])
    cal, dv = EV
    M.m.eval(); te = time.time()
    with torch.no_grad():
        LPc = {c["id"]: M.policy_logits(M.encode(turn_segments(c))).double().cpu().numpy() for c in cal}
        LPd = {c["id"]: M.policy_logits(M.encode(turn_segments(c))).double().cpu().numpy() for c in dv}
    M.m.train()
    tau0, _ = evallib.conformal_tau0(cal, LPc, 0.05)
    tau, _ = evallib.tune_others(dv, LPd, tau0)
    r = evallib.report(dv, evallib.preds_of(dv, LPd, lambda lp: evallib.deploy(lp, tau)), LPd, 0)
    log({"eval_upd": upd, "final": bool(a.final_dev_eval and upd == total and a.eval_dev_pairs > 10 ** 5), "train_gpu_h": round(train_sec / 3600, 4), "tau": tau,
         "eval_sec": round(time.time() - te, 1)} | {k: r[k] for k in evallib.KEYS + ("EPR",)})

BATCH_PAIRS = [0]
M.m.train()
upd, t_start, train_sec = 0, time.time(), 0.0
if a.eval_every:
    dev_eval(0, 0.0)
best_dev = None
for ep in range(a.epochs):
    order = epoch_order(ep)
    for b0 in range(0, per_ep * (a.batch // 2), a.batch // 2):
        if upd >= total:
            break
        batch = []
        for p in order[b0:b0 + a.batch // 2]:
            batch += [twin[(p, "fraud")], twin[(p, "benign")]]
        nF = sum(c["variant"] == "fraud" for c in batch); nB = len(batch) - nF
        BATCH_PAIRS[0] = sum(len((STEP_PAIRS if a.method == "stepdpo" else TRAJ_PAIRS).get(c["id"], []))
                             for c in batch) if a.method in ("stepdpo", "eto") else 0
        stats = {k: 0.0 for k in (
            "t_fwd", "t_obj", "t_bwd", "act", "msg", "J", "ev", "PA", "KL", "J_s", "PA_s",
            "zeroF", "zeroB", "nF", "nB", "acc", "dpo", "pair", "npair", "resp", "resp_acc", "nresp")}
        sync(); tu = time.time()
        if a.method != "stepin3":
            for c in batch[RANK::WORLD]:
                loss = call_loss(c, nF, nB, stats)
                sync(); t0 = time.time()
                loss.backward()
                sync(); stats["t_bwd"] += time.time() - t0
        else:
            npair = len(batch) // 2
            for j in range(RANK, npair, WORLD):
                cf, cb = batch[2 * j], batch[2 * j + 1]
                loss = call_loss(cf, nF, nB, stats) + call_loss(cb, nF, nB, stats)
                qf, qb = LAST_Q.pop(cf["id"]), LAST_Q.pop(cb["id"])
                if cf["_win"]:
                    lo = min(w["l"] for w in cf["_win"])
                    hi = min(cf["_win"][0]["v"], len(qb) - 1)
                    if hi >= lo:
                        lpair = torch.relu(a.margin - qf[lo:hi + 1] + qb[lo:hi + 1]).mean()
                        loss = loss + a.lambda_p * lpair / npair
                        stats["pair"] += float(lpair); stats["npair"] += 1
                sync(); t0 = time.time()
                loss.backward()
                sync(); stats["t_bwd"] += time.time() - t0
            pick = random.Random(a.seed * 7919 + upd).sample(range(len(RESP)), min(a.resp_k, len(RESP)))
            for i in pick[RANK::WORLD]:
                cid, t, act, good, bad = RESP[i]
                segs = turn_segments(byid[cid])[: t + 1]
                sync(); t0 = time.time()
                dlt = (M.message_logprob(segs, act, good) - M.message_logprob(segs, act, bad)) - (RESP_REF[i][0] - RESP_REF[i][1])
                lr_ = -torch.nn.functional.logsigmoid(a.beta_r * dlt)
                (a.lambda_r * lr_ / len(pick)).backward()
                sync(); stats["t_bwd"] += time.time() - t0
                stats["resp"] += float(lr_); stats["resp_acc"] += float(dlt > 0); stats["nresp"] += 1
        if WORLD > 1:
            for p_ in params:
                if p_.grad is None:
                    p_.grad = torch.zeros_like(p_)
                dist.all_reduce(p_.grad)                 # losses are already /batch totals
            keys = sorted(stats)
            v = torch.tensor([stats[k] for k in keys], dtype=torch.float64, device=dev)
            dist.all_reduce(v)
            stats = dict(zip(keys, v.tolist()))
        torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        upd += 1
        rec = {"upd": upd, "ep": ep, "lr": sched.get_last_lr()[0], "sec": round(time.time() - tu, 1),
               "gpu_h": round((train_sec + time.time() - tu) / 3600, 4)}
        train_sec += time.time() - tu
        if a.method == "sft":
            rec |= {"act": stats["act"] / len(batch), "msg": stats["msg"] / max(nF, 1)}
        elif a.method in ("stepdpo", "eto"):
            rec |= {"dpo_loss": stats["dpo"] / max(1, BATCH_PAIRS[0]), "pair_acc": stats["acc"] / max(1, BATCH_PAIRS[0]),
                    "pairs": BATCH_PAIRS[0]}
        else:
            batch_pa = (stats["PA"] if a.method in ("tipo", "stepin3") else stats["PA_s"]) / nB
            pB = batch_pa if pB is None else a.ema * pB + (1 - a.ema) * batch_pa
            if a.method in ("tipo", "cgrpo", "stepin3"):
                mu = max(0.0, mu + a.eta * (pB - a.delta))
            rec |= {"KL": stats["KL"] / len(batch), "PA_batch": batch_pa, "PA_ema": pB, "mu": mu}
            if a.method in ("tipo", "stepin3"):
                rec |= {"EPR_train": stats["J"] / max(stats["ev"], 1)}
                if a.method == "stepin3":
                    rec |= {"L_pair": stats["pair"] / max(stats["npair"], 1),
                            "L_resp": stats["resp"] / max(stats["nresp"], 1),
                            "resp_acc": stats["resp_acc"] / max(stats["nresp"], 1)}
            else:
                rec |= {"EPR_train_sampled": stats["J_s"] / max(stats["ev"], 1),
                        "zero_adv_fraud": stats["zeroF"] / max(stats["nF"], 1),
                        "zero_adv_benign": stats["zeroB"] / max(stats["nB"], 1)}
        rec |= {k: round(stats[k], 2) for k in ("t_fwd", "t_obj", "t_bwd")}
        log(rec)
        if a.eval_every and upd % a.eval_every == 0 and RANK == 0:
            dev_eval(upd, train_sec)
        if a.ckpt_every and upd % a.ckpt_every == 0:
            if RANK == 0: M.save(os.path.join(a.out, f"upd{upd:04d}"))
    if not a.no_save:
        if RANK == 0: M.save(os.path.join(a.out, f"ep{ep + 1}"))
        log({"saved": f"ep{ep + 1}", "upd": upd})
if a.final_dev_eval and RANK == 0:
    a.eval_dev_pairs = 10 ** 6
    EV = None
    dev_eval(upd, train_sec)
log({"done": True, "updates": upd, "train_gpu_h": round(train_sec / 3600, 3), "wall_h": round((time.time() - t_start) / 3600, 2)})
