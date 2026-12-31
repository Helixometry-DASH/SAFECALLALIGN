"""New-demand detector (step 1 of the new-demand fix).

Causal per-turn classifier on the perception features: does a protective event OPEN at turn t
(events_v2 'l': a new caller request / new tactic / new harm)?  Input at t uses only turns <= t:
z_t, z_t - z_{t-1}, the perception distributions p_t and p_t - p_{t-1}.  Trained on train, model and
epoch picked on devsel by average precision; never looks at test for any choice.
Writes {out}/{split}/{id}.pt = tensor (T, 1) probabilities for every split, for use as an extra
policy input (policy4.py --extra-aux).
"""
import argparse, json, os, sys, time, random
import torch, torch.nn as nn
sys.path[:0] = [os.path.dirname(__file__), os.path.join(os.path.dirname(__file__), "..", "scripts")]
from common4 import load_split
from metrics_v2 import events_v2

ap = argparse.ArgumentParser()
ap.add_argument("--feat", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--aux", default="F,E,H,K,S,R,A")
ap.add_argument("--hid", type=int, default=256)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.set_num_threads(2); torch.manual_seed(a.seed); random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)
LOG = open(os.path.join(a.out, "log.jsonl"), "a")
def log(d): print(json.dumps(d), flush=True); LOG.write(json.dumps(d) + "\n"); LOG.flush()

AUX = a.aux.split(",")
def inputs(x):
    z = x["z"].float(); p = torch.cat([x["p"][k].float() for k in AUX if k in x["p"]], -1)
    zp = torch.cat([torch.zeros_like(z[:1]), z[:-1]]); pp = torch.cat([torch.zeros_like(p[:1]), p[:-1]])
    return torch.cat([z, z - zp, p, p - pp], -1).half()

def load(split, with_y=True):
    X, Y, ids, lens = [], [], [], []
    for c in load_split(split):
        x = torch.load(os.path.join(a.feat, split, c["id"] + ".pt"))
        T = len(c["turns"]); assert x["z"].shape[0] == T
        y = torch.zeros(T)
        for e in events_v2(c):
            y[e["l"]] = 1.0
        X.append(inputs(x)); Y.append(y); ids.append(c["id"]); lens.append(T)
    return torch.cat(X), torch.cat(Y), ids, lens

t0 = time.time()
Xtr, Ytr, _, _ = load("train"); Xdv, Ydv, _, _ = load("devsel")
log({"train_rows": len(Ytr), "pos_rate": round(Ytr.mean().item(), 4), "dev_rows": len(Ydv), "dim": Xtr.shape[1], "sec": round(time.time() - t0)})
mu = Xtr.float().mean(0); sd = Xtr.float().std(0) + 1e-4

def ap_score(s, y):                       # average precision
    o = torch.argsort(s, descending=True); y = y[o]; tp = torch.cumsum(y, 0)
    prec = tp / torch.arange(1, len(y) + 1); return (prec * y).sum().item() / max(1.0, y.sum().item())

net = nn.Sequential(nn.Linear(Xtr.shape[1], a.hid), nn.GELU(), nn.Dropout(0.2), nn.Linear(a.hid, 1))
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
pw = torch.tensor((1 - Ytr.mean()) / Ytr.mean())
lossf = nn.BCEWithLogitsLoss(pos_weight=pw.sqrt())
def score(X):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            out.append(net((X[i:i + 8192].float() - mu) / sd).squeeze(-1))
    net.train(); return torch.cat(out)

best = (-1, None, -1)
for ep in range(1, a.epochs + 1):
    perm = torch.randperm(len(Ytr)); tot = 0.0
    for i in range(0, len(perm), 512):
        b = perm[i:i + 512]
        l = lossf(net((Xtr[b].float() - mu) / sd).squeeze(-1), Ytr[b])
        opt.zero_grad(); l.backward(); opt.step(); tot += l.item() * len(b)
    apd = ap_score(score(Xdv), Ydv)
    log({"epoch": ep, "loss": round(tot / len(perm), 4), "dev_AP": round(apd, 4), "dev_base": round(Ydv.mean().item(), 4)})
    if apd > best[0]:
        best = (apd, {k: v.clone() for k, v in net.state_dict().items()}, ep)
net.load_state_dict(best[1]); log({"best_epoch": best[2], "dev_AP": round(best[0], 4)})
torch.save({"state": best[1], "mu": mu, "sd": sd, "args": vars(a)}, os.path.join(a.out, "detector.pt"))
del Xtr, Ytr

res = {}
for split in ("train", "devsel", "calib", "test", "test_unseen"):
    X, Y, ids, lens = load(split); s = torch.sigmoid(score(X)); os.makedirs(os.path.join(a.out, split), exist_ok=True)
    i = 0
    for cid, T in zip(ids, lens):
        torch.save(s[i:i + T, None].clone(), os.path.join(a.out, split, cid + ".pt")); i += T
    res[split] = {"AP": round(ap_score(s, Y), 4), "base": round(Y.mean().item(), 4)}
    log({"split": split, **res[split]})
json.dump({"best_epoch": best[2], **res}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print("NEWDEMAND DONE")
