# TIPO-E2E: exact TIPO training of the WHOLE model (perception LoRA + perception heads + policy head) with one objective
#     L = beta*KL_traj  - J_TIPO (fraud calls)  + mu*P_alarm (benign calls, dual ascent to delta)  + lam * L_perception
# The policy state enters only at the small head, so all 4 x TB states are scored from ONE audio pass per call and the
# lattice gives the exact expected reward and its gradient down into the perception LoRA (no sampling).
# Same reward (lattice4.build), KL reference (frozen init head on the frozen Stage-1 features) and batches as policy4 TIPO.
# Starts from a trained Stage-1 checkpoint + a trained policy head. Saves epN/{adapter,heads.pt,head.pt} each epoch;
# evaluation = extract4.py features from epN, then policy4.py (same selection/calibration/scorer as every other model).
#   STEPIN_LANGS=en CUDA_VISIBLE_DEVICES=0 python stepin_v5/tipo_e2e.py --perc runs/stepin_v5_all5/perc_C/ep3 \
#       --ref-feat runs/stepin_v5_all5/feat_C --init runs/stepin_v5_en/tipo_s0/head.pt --out runs/stepin_v5_en/e2e/pilot
import argparse, json, math, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "scripts")]
from common4 import *
from metrics_v2 import events_v2
from lattice4 import build, lattice, TB, REWARD

ap = argparse.ArgumentParser()
ap.add_argument("--perc", required=True, help="Stage-1 checkpoint dir (adapter/, heads.pt)")
ap.add_argument("--ref-feat", required=True, help="frozen Stage-1 features of the same checkpoint (KL reference)")
ap.add_argument("--init", required=True, help="policy head.pt to start from (also the frozen reference policy)")
ap.add_argument("--out", required=True)
ap.add_argument("--aux", default="F,E,H,K,S,R")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--pairs-per-batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=2e-5, help="perception LoRA + perception heads")
ap.add_argument("--pol-lr", type=float, default=1e-4, help="policy head")
ap.add_argument("--lam", type=float, default=1.0, help="weight of the perception losses (keeps recognition)")
ap.add_argument("--w", default="F=0.5,E=0.5,H=0.5,K=0.25,S=0.25,R=0.25")
ap.add_argument("--beta", type=float, default=0.1)
ap.add_argument("--delta", type=float, default=0.04); ap.add_argument("--eta", type=float, default=0.05)
ap.add_argument("--c-u", type=float, default=1.0); ap.add_argument("--xi", type=float, default=0.5)
ap.add_argument("--gamma", type=float, default=1.0); ap.add_argument("--c-rep", type=float, default=None)
ap.add_argument("--dev-pairs", type=int, default=100, help="Dev pairs for the in-training exact J / P_alarm monitor")
ap.add_argument("--limit", type=int, default=0, help="smoke: first N training pairs")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--probe", type=int, default=10, help="every N updates: RL-vs-perception gradient size and cosine on the LoRA (0 = off)")
ap.add_argument("--dev-mid", type=int, default=1, help="also run the Dev check at mid-epoch")
ap.add_argument("--rl-w", type=float, default=1.0, help="weight of the RL part (-J, KL, alarm). 0 = CONTROL: perception losses only, same everything else")
ap.add_argument("--dev-early", default="10,30", help="extra Dev checks after these update counts (early warning)")
ap.add_argument("--warmup", type=float, default=0.05, help="linear lr warm-up over this fraction of all updates (Adam's first steps are large)")
ap.add_argument("--pref-w", type=float, default=0.0, help="weight of the preference term at the dataset's annotated decision points (0 = off)")
ap.add_argument("--pref-beta", type=float, default=0.5, help="DPO temperature of the preference term")
ap.add_argument("--pref-last-w", type=float, default=1.5, help="extra weight on last_prevention_before_first_exposure points (protect before harm)")
ap.add_argument("--pref-miss-w", type=float, default=2.0, help="weight of pairs where a warning is preferred over silence (failure to intervene)")
ap.add_argument("--pref-under-w", type=float, default=1.5, help="weight of pairs where a stronger action is preferred over a weaker warning (too weak)")
ap.add_argument("--level-from-a", action="store_true", help="policy decides WHEN (P(NONE)); WHICH level comes from the A head (detached)")
ap.add_argument("--c-esc", type=float, default=None, help="TIPO reward fix: reward of an escalation (stronger warning) inside a served event")
ap.add_argument("--c-crit", type=float, default=0.0, help="TIPO reward fix: minimum reward of the preferred warning at annotated critical moments (0 = off)")
ap.add_argument("--lam-ratio", type=float, default=1.0, help="auto-balance: keep ||grad perception|| ~= ratio * ||grad RL|| on the LoRA (0 = fixed --lam)")
a = ap.parse_args()
import torch, torch.nn as nn
torch.manual_seed(a.seed); random.seed(a.seed); torch.set_num_threads(2)
os.makedirs(a.out, exist_ok=True)
LOG = open(os.path.join(a.out, "log.jsonl"), "a")
def log(r):
    r["time"] = time.strftime("%m-%d %H:%M:%S"); LOG.write(json.dumps(r) + "\n"); LOG.flush(); print(json.dumps(r), flush=True)
RW = dict(REWARD, c_u=a.c_u, xi=a.xi, gamma=a.gamma, **({"c_rep": a.c_rep} if a.c_rep is not None else {}),
          **({"c_esc": a.c_esc} if a.c_esc is not None else {}), **({"c_crit": a.c_crit} if a.c_crit > 0 else {}))
AUX = a.aux.split(","); W = {k: float(v) for k, v in (x.split("=") for x in a.w.split(","))}

# ---------------- perception (trainable LoRA + heads)
M = Causal(device="cuda:0", adapter=os.path.join(a.perc, "adapter"), grad_ckpt=True)
for n, p in M.m.named_parameters():
    p.requires_grad_("lora_" in n)
H0 = torch.load(os.path.join(a.perc, "heads.pt"), map_location="cpu")
FT, SC, RQ = H0["FT"], H0["SC"], H0["RQ"]; f2i = {f: i for i, f in enumerate(FT)}
heads = nn.ModuleDict({k[:-7]: nn.Linear(M.H, w.shape[0]) for k, w in H0["heads"].items() if k.endswith(".weight")})
heads.load_state_dict(H0["heads"])
if "N" in W and "N" not in heads:               # NEW head: "new demand / rising danger" at this turn (trained here from scratch)
    heads["N"] = nn.Linear(M.H, 2); nn.init.normal_(heads["N"].weight, std=1e-3); nn.init.zeros_(heads["N"].bias)
heads = heads.to(M.dev).float()
PTASK = [k for k in W if k in heads]
PAIRS = {json.loads(l)["pair_id"]: json.loads(l) for _, f in lang_files("meta", "pairs.jsonl") for l in open(f)}
A2I_ = {"NONE": 0, "CAUTION": 1, "STRONG": 2, "REMEDIATE": 3}
def load_prefs(split):
    """{call id: [(turn, chosen a, rejected a, weight, decision type)]} from annotations/preferences.jsonl (only actions differ)."""
    P = {}
    for _, f in lang_files(split, "annotations", "preferences.jsonl"):
        for l in open(f, encoding="utf-8"):
            p = json.loads(l); ch = p["chosen"]["action"]; dp = (p.get("decision_points") or ["other"])[0]
            w0 = float(p.get("weight_per_reject", 1.0)) * (a.pref_last_w if "last_prevention_before_first_exposure" in (p.get("decision_points") or []) else 1.0)
            for r in p["rejected"]:
                if r["action"] != ch:
                    ci, ri = A2I_[ch], A2I_[r["action"]]          # order NONE < CAUTION < STRONG < REMEDIATE
                    w = w0 * (a.pref_miss_w if (ci > 0 and ri == 0) else a.pref_under_w if ci > ri > 0 else 1.0)
                    P.setdefault(p["id"], []).append((p["turn"], ci, ri, w, dp))
    return P
PREF = {"train": load_prefs("train"), "val": load_prefs("val")} if a.pref_w > 0 else {"train": {}, "val": {}}
CRIT = {}                                        # id -> {turn: preferred warning} at annotated critical moments (train/val only)
for _sp in ("train", "val"):
    for _, _f in lang_files(_sp, "annotations", "preferences.jsonl"):
        for _l in open(_f, encoding="utf-8"):
            _p = json.loads(_l)
            if _p["chosen"]["action"] != "NONE":
                CRIT.setdefault(_p["id"], {})[_p["turn"]] = A2I_[_p["chosen"]["action"]]
def crit_of(c):
    return CRIT.get(c["id"]) if a.c_crit > 0 else None

def pref_loss(c, lp, rf, occ, split):
    """Preference term on the model's OWN state distribution: at each annotated turn t, the DPO loss of (chosen vs
    rejected action) in every policy state, weighted by the exact (detached) lattice occupancy of that state."""
    terms, acc, n = [], 0.0, 0
    for t, ca, ra, w, _ in PREF[split].get(c["id"], []):
        if t >= lp.shape[0]: continue
        d = (lp[t, :, :, ca] - rf[t, :, :, ca]) - (lp[t, :, :, ra] - rf[t, :, :, ra])          # (4 s, TB)
        wt = occ[t] / occ[t].sum().clamp_min(1e-12)
        terms.append(w * (wt * -torch.nn.functional.logsigmoid(a.pref_beta * d)).sum())
        acc += float((wt * (lp[t, :, :, ca] > lp[t, :, :, ra]).float()).sum()); n += 1
    return (torch.stack(terms).sum() if terms else lp.new_zeros(())), acc, n

def targets(c):
    y = labels(c, f2i); T = len(c["turns"]); fr = c["variant"] == "fraud"; p = PAIRS[c["pair_id"]]
    y["S"] = [SC.index(p["super_category"]) if fr and t >= MASK_PREFIX and p["super_category"] in SC else -100 for t in range(T)]
    y["R"] = [RQ.index(p["requested_action"]) if fr and t >= MASK_PREFIX and p["requested_action"] in RQ else -100 for t in range(T)]
    gold = [A2I_[tt.get("action") or "NONE"] for tt in c["turns"]]
    y["A"] = gold                                # per-turn annotator action (keeps the A head trained)
    if "N" in W:                                 # new demand / rising danger: a new protective event opens, the annotated level
        new = {e["l"] for e in events_v2(c)}     # rises above everything so far, or an annotated critical moment
        new |= set((CRIT.get(c["id"]) or {}).keys()) if fr else set()
        top = 0
        for t in range(T):
            if fr and gold[t] > top: new.add(t)
            top = max(top, gold[t])
        y["N"] = [1 if (fr and t in new) else 0 for t in range(T)]
    return y

# ---------------- policy head (same parameterisation as policy4.Head, linear U)
class Head(nn.Module):
    def __init__(self, HZ, NA):
        super().__init__()
        self.W = nn.Linear(HZ, 4); self.es = nn.Embedding(4, 16); self.et = nn.Embedding(TB, 16); self.U = nn.Linear(NA + 32, 4)
    def forward(self, z, aux, qa=None):
        T = z.shape[0]
        s = self.es.weight[:, None, :].expand(4, TB, 16); tb = self.et.weight[None].expand(4, TB, 16)
        x = torch.cat([aux[:, None, None, :].expand(T, 4, TB, aux.shape[1]), torch.cat([s, tb], -1)[None].expand(T, 4, TB, 32)], -1)
        lp = torch.log_softmax(self.W(z)[:, None, None, :] + self.U(x), -1)
        if qa is not None:                       # level from the A head (same rule as policy4 --level-from-a)
            l0 = lp[..., :1]; lw = torch.log1p(-l0.exp().clamp(max=1 - 1e-6))
            lp = torch.cat([l0, lw + qa[:, None, None, :]], -1)
        return lp
sd = torch.load(a.init, map_location="cpu")
NA = sd["U.weight"].shape[1] - 32
NW = {"F": 2, "E": 2, "H": 6, "K": len(FT), "S": len(SC), "R": len(RQ), "A": 4, "N": 2}
AUX_REF = [k for k in AUX if k != "N"]           # the reference policy sees the inputs it was trained with
assert sum(NW[k] for k in AUX_REF) == NA, (AUX_REF, NA)
sdp = dict(sd)
if "N" in AUX:                                   # widen U with ZERO columns for the new head: starts as the init policy exactly
    i = sum(NW[k] for k in AUX[:AUX.index("N")])
    sdp["U.weight"] = torch.cat([sd["U.weight"][:, :i], torch.zeros(4, 2), sd["U.weight"][:, i:]], 1)
pol = Head(M.H, sum(NW[k] for k in AUX)); pol.load_state_dict(sdp); pol = pol.to(M.dev)
ref = Head(M.H, NA); ref.load_state_dict(sd); ref = ref.to(M.dev).eval()
def qa_of(pA):
    if not a.level_from_a: return None
    q = pA[:, 1:].float().clamp_min(1e-6); return torch.log(q / q.sum(-1, keepdim=True)).detach()
for p in ref.parameters():
    p.requires_grad_(False)

def ref_logp(split, c):
    x = torch.load(os.path.join(a.ref_feat, split, c["id"] + ".pt"))
    aux = torch.cat([x["p"][k].float() for k in AUX_REF], -1).to(M.dev)
    with torch.no_grad():
        qa = qa_of(x["p"]["A"]); return ref(x["z"].float().to(M.dev), aux, None if qa is None else qa.to(M.dev))

def forward(c, grad=True):
    with torch.set_grad_enabled(grad):
        z = M.encode(turn_segments(c)).float()
        lg = {k: heads[k](z) for k in heads}
        aux = torch.cat([torch.softmax(lg[k], -1) for k in AUX], -1)
        return z, lg, pol(z, aux, qa_of(torch.softmax(lg["A"], -1)))

def by_pair(calls):
    P = {}
    for c in calls:
        P.setdefault(c["pair_id"], []).append(c)
    return [v for _, v in sorted(P.items())]

train = load_split("train"); prs = by_pair(train)
if a.limit:
    prs = prs[: a.limit]
dev = by_pair(load_split("devsel")); random.Random(1).shuffle(dev); dev = dev[: a.dev_pairs]
lora_p = [p for p in M.m.parameters() if p.requires_grad]
opt = torch.optim.AdamW([{"params": lora_p, "lr": a.lr}, {"params": list(heads.parameters()), "lr": a.lr},
                         {"params": list(pol.parameters()), "lr": a.pol_lr}], weight_decay=0.0)
params = lora_p + list(heads.parameters()) + list(pol.parameters())
_tot = max(1, a.epochs * math.ceil(len(prs) / a.pairs_per_batch)); _wu = max(1, int(a.warmup * _tot))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: min(1.0, (u + 1) / _wu))
lam_eff = a.lam
ce = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
log({"start": "tipo_e2e", "args": vars(a), "train_pairs": len(prs), "dev_pairs": len(dev), "perc_tasks": PTASK,
     "pref_points_train": sum(map(len, PREF["train"].values())), "pref_points_val": sum(map(len, PREF["val"].values())),
     "trainable_M": round(sum(p.numel() for p in params) / 1e6, 2), "reward": RW})

@torch.no_grad()
def dev_monitor(tag):
    M.m.eval(); J = PA = PM = 0.0; nF = nB = 0; acc = {k: [0, 0] for k in PTASK}; PD = {}
    for pr in dev:
        for c in pr:
            _, lg, lp = forward(c, grad=False); y = targets(c)
            o = lattice(lp, build(c, events_v2(c), len(c["turns"]), rw=RW, crit=crit_of(c)), rw=RW, return_occ=a.pref_w > 0)
            for t, ca, ra, w, dp in PREF["val"].get(c["id"], []):         # expected P(warn) and P(chosen > rejected) at each point
                if t >= lp.shape[0]: continue
                wt = o["occ"][t] / o["occ"][t].sum().clamp_min(1e-12); q = lp[t].exp()
                v = PD.setdefault(dp, [0.0, 0.0, 0.0, 0]); v[0] += float((wt * (1 - q[:, :, 0])).sum())
                v[1] += float((wt * (q[:, :, ca] > q[:, :, ra]).float()).sum()); v[2] += float((wt * q[:, :, ca]).sum()); v[3] += 1
            if c["variant"] == "fraud":
                J += float(o["J"]); PM += float(o["P_miss"]); nF += 1
            else:
                PA += float(o["P_alarm"]); nB += 1
            for k in PTASK:
                t = torch.tensor(y[k], device=M.dev); m = t != -100
                acc[k][0] += int((lg[k].argmax(-1) == t)[m].sum()); acc[k][1] += int(m.sum())
    M.m.train()
    r = {"dev": tag, "J_fraud": round(J / max(1, nF), 4), "P_miss_fraud": round(PM / max(1, nF), 4), "P_alarm_benign": round(PA / max(1, nB), 4),
         "perc_acc": {k: round(v[0] / max(1, v[1]), 4) for k, v in acc.items()}}
    if PD:
        r["pref_dev"] = {k: {"p_warn": round(v[0] / v[3], 4), "acc": round(v[1] / v[3], 4), "p_chosen": round(v[2] / v[3], 4), "n": v[3]} for k, v in sorted(PD.items())}
    log(r); return r

dev_monitor("epoch 0")
# ---------------- training, with everything that can only be measured while training (steps.jsonl, every update)
STEPS = open(os.path.join(a.out, "steps.jsonl"), "a")
lora0 = [p.detach().clone() for p in lora_p]
GROUPS = {"lora": lora_p, "perc_heads": list(heads.parameters()), "policy": list(pol.parameters())}
def gnorm(ps):
    return math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in ps if p.grad is not None))
per_ep = math.ceil(len(prs) / a.pairs_per_batch); dev_at = {max(1, round(per_ep * f)) for f in (0.5,)} if a.dev_mid else set()
dev_early = {int(x) for x in a.dev_early.split(',') if x}
mu, upd, t0 = 0.0, 0, time.time()
M.m.train()
for ep in range(1, a.epochs + 1):
    order = prs[:]; random.Random(a.seed * 1000 + ep).shuffle(order)
    for bi, b0 in enumerate(range(0, len(order), a.pairs_per_batch)):
        tb0 = time.time()
        batch = [c for pr in order[b0:b0 + a.pairs_per_batch] for c in pr]
        nF = sum(c["variant"] == "fraud" for c in batch); nB = len(batch) - nF
        Y = [targets(c) for c in batch]
        cnt = {k: max(1, sum(1 for y in Y for v in y[k] if v != -100)) for k in PTASK}
        st = {"J": 0.0, "PA": 0.0, "KL": 0.0, "perc": 0.0, "Pmiss": 0.0, "L_tipo": 0.0, "L_kl": 0.0, "L_alarm": 0.0,
              "t_enc": 0.0, "t_lat": 0.0, "t_bwd": 0.0, "pnone_F": 0.0, "pnone_B": 0.0, "ent": 0.0, "nT_F": 0, "nT_B": 0, "L_pref": 0.0, "pref_acc": 0.0, "pref_n": 0}
        pt = {k: 0.0 for k in PTASK}; pacc = {k: [0, 0] for k in PTASK}
        probe = None
        for ci, (c, y) in enumerate(zip(batch, Y)):
            t1 = time.time(); z, lg, lp = forward(c); t2 = time.time()
            rf = ref_logp("train", c)
            o = lattice(lp, build(c, events_v2(c), len(c["turns"]), rw=RW, crit=crit_of(c)), logp_ref=rf, rw=RW, return_occ=a.pref_w > 0); t3 = time.time()
            l_kl = a.beta * o["KL"] / len(batch); l_rl = l_kl
            if a.pref_w > 0:
                lpf, pacc_, pn_ = pref_loss(c, lp, rf, o["occ"].detach(), "train")
                st["L_pref"] += float(a.pref_w * lpf / len(batch)); st["pref_acc"] += pacc_; st["pref_n"] += pn_
            else:
                lpf = lp.new_zeros(())
            if c["variant"] == "fraud":
                l_rl = l_rl - o["J"] / max(1, nF); st["J"] += float(o["J"]); st["Pmiss"] += float(o["P_miss"]); st["L_tipo"] += float(-o["J"] / max(1, nF))
            else:
                l_rl = l_rl + mu * o["P_alarm"] / max(1, nB); st["PA"] += float(o["P_alarm"]); st["L_alarm"] += float(mu * o["P_alarm"] / max(1, nB))
            lk = {k: W[k] * ce(lg[k], torch.tensor(y[k], device=M.dev)) / cnt[k] for k in PTASK}
            lpc = sum(lk.values()); l_dec = a.rl_w * l_rl + a.pref_w * lpf / len(batch); l = l_dec + lam_eff * lpc
            st["KL"] += float(o["KL"]); st["perc"] += float(lpc); st["L_kl"] += float(l_kl)
            for k in PTASK:
                pt[k] += float(lk[k]); t_ = torch.tensor(y[k], device=M.dev); m_ = t_ != -100
                pacc[k][0] += int((lg[k].argmax(-1) == t_)[m_].sum()); pacc[k][1] += int(m_.sum())
            with torch.no_grad():                     # policy behaviour at the "quiet" state (no warning yet)
                q = lp[:, 0, TB - 1, :].exp(); ent = float(-(q * q.clamp_min(1e-9).log()).sum(-1).mean())
                if c["variant"] == "fraud": st["pnone_F"] += float(q[:, 0].sum()); st["nT_F"] += q.shape[0]
                else: st["pnone_B"] += float(q[:, 0].sum()); st["nT_B"] += q.shape[0]
                st["ent"] += ent / len(batch)
            if not torch.isfinite(l):
                log({"error": "non-finite loss", "call": c["id"], "upd": upd}); sys.exit(1)
            if a.probe and upd % a.probe == 0 and probe is None and c["variant"] == "fraud":
                # gradient of the RL part vs the perception part on the perception LoRA: size and agreement (cosine)
                gr = torch.autograd.grad(l_dec, lora_p, retain_graph=True, allow_unused=True)
                gp = torch.autograd.grad(lpc, lora_p, retain_graph=True, allow_unused=True)
                dot = nr = npc = 0.0
                for x_, y_ in zip(gr, gp):
                    if x_ is None or y_ is None: continue
                    x_, y_ = x_.float(), y_.float(); dot += float((x_ * y_).sum()); nr += float(x_.pow(2).sum()); npc += float(y_.pow(2).sum())
                probe = {"g_rl_lora": round(math.sqrt(nr), 6), "g_perc_lora": round(lam_eff * math.sqrt(npc), 6),
                         "g_perc_lora_raw": round(math.sqrt(npc), 6), "cos_rl_perc": round(dot / (math.sqrt(nr * npc) + 1e-12), 4)}
                if a.lam_ratio > 0 and npc > 0:       # move lambda toward the balancing value (smoothed, clamped)
                    tgt = a.lam_ratio * math.sqrt(nr) / math.sqrt(npc)
                    lam_eff = float(min(500.0, max(1.0, 0.7 * lam_eff + 0.3 * tgt)))
            l.backward(); t4 = time.time()
            st["t_enc"] += t2 - t1; st["t_lat"] += t3 - t2; st["t_bwd"] += t4 - t3
        gg = {k: round(gnorm(v), 5) for k, v in GROUPS.items()}
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step(); sched.step(); opt.zero_grad(); upd += 1
        pa = st["PA"] / max(1, nB); mu = max(0.0, mu + a.eta * (pa - a.delta))
        r = {"ep": ep, "upd": upd, "of": a.epochs * per_ep, "epoch_frac": round(ep - 1 + (bi + 1) / per_ep, 4),
             "J_fraud": round(st["J"] / max(1, nF), 4), "P_miss_fraud": round(st["Pmiss"] / max(1, nF), 4),
             "P_alarm_benign": round(pa, 4), "mu": round(mu, 4), "KL_per_call": round(st["KL"] / len(batch), 5),
             "loss_total": round(st["L_tipo"] + st["L_kl"] + st["L_alarm"] + st["L_pref"] + lam_eff * st["perc"], 5), "lam_eff": round(lam_eff, 3),
             "loss_tipo": round(st["L_tipo"], 5), "loss_kl": round(st["L_kl"], 5), "loss_alarm": round(st["L_alarm"], 5),
             "perc_loss": round(st["perc"], 5), "perc_loss_by_task": {k: round(v, 5) for k, v in pt.items()},
             "perc_acc_train": {k: round(v[0] / max(1, v[1]), 4) for k, v in pacc.items()},
             "grad_norm": round(gn, 4), "grad_norm_by_group": gg,
             "pnone_quiet_fraud": round(st["pnone_F"] / max(1, st["nT_F"]), 4), "pnone_quiet_benign": round(st["pnone_B"] / max(1, st["nT_B"]), 4),
             "policy_entropy": round(st["ent"], 4),
             "lr": [round(g["lr"], 8) for g in opt.param_groups],
             "sec_encode": round(st["t_enc"], 1), "sec_lattice": round(st["t_lat"], 1), "sec_backward": round(st["t_bwd"], 1),
             "sec_update": round(time.time() - tb0, 1), "gpu_h": round((time.time() - t0) / 3600, 4),
             "mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2), "time": time.strftime("%m-%d %H:%M:%S")}
        if probe: r |= probe
        if a.pref_w > 0:
            r |= {"loss_pref": round(st["L_pref"], 5), "pref_acc_train": round(st["pref_acc"] / max(1, st["pref_n"]), 4), "pref_points": st["pref_n"]}
        if upd % 25 == 0 or upd == 1:
            r["lora_drift"] = round(math.sqrt(sum(float((p.detach() - p0).float().pow(2).sum()) for p, p0 in zip(lora_p, lora0))), 6)
        STEPS.write(json.dumps(r) + "\n"); STEPS.flush()
        if upd % 5 == 0 or upd == 1:
            log({k: r[k] for k in ("ep", "upd", "of", "J_fraud", "P_alarm_benign", "mu", "KL_per_call", "perc_loss", "grad_norm", "mem_GB")}
                | {"min_per_upd": round((time.time() - t0) / 60 / upd, 2)})
        if upd in dev_early:
            dev_monitor(f"epoch {r['epoch_frac']:.3f}")
        elif (bi + 1) in dev_at:
            dev_monitor(f"epoch {ep - 1 + (bi + 1) / per_ep:.2f}")
    e = os.path.join(a.out, f"ep{ep}")
    M.m.save_pretrained(os.path.join(e, "adapter"))
    torch.save({"heads": {k: v.cpu() for k, v in heads.state_dict().items()}, "tasks": list(heads), "FT": FT, "SC": SC, "RQ": RQ},
               os.path.join(e, "heads.pt"))
    torch.save({k: v.cpu() for k, v in pol.state_dict().items()}, os.path.join(e, "head.pt"))
    dev_monitor(f"epoch {ep}")
log({"done": True, "updates": upd, "gpu_h": round((time.time() - t0) / 3600, 2)})
