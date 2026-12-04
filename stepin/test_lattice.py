import random, numpy as np, torch, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import lattice, brute_force, sample_trajectories, traj_logprob, traj_return, reward_tables, DEFAULT_REWARD
rng = random.Random(0); torch.manual_seed(0)
worst = 0
for trial in range(40):
    T = rng.randint(3, 7)
    win = []
    kind = rng.choice(["none", "p", "r", "pr"])
    if kind in ("p", "pr"):
        l = rng.randint(0, T - 2); v = rng.randint(l, T - 2 if kind == "pr" else T - 1)
        win.append({"kind": "prevent", "l": l, "v": v, "accept": (1, 2)})
    if kind in ("r", "pr"):
        l = (win[-1]["v"] + 1) if win else rng.randint(0, T - 1)
        if l <= T - 1: win.append({"kind": "remedy", "l": l, "v": T - 1, "accept": (3,)})
    call = {"turns": [0] * T, "_win": win}
    rw = dict(DEFAULT_REWARD, xi=rng.choice([0, .5]), gamma=rng.choice([0, 1.]))
    if trial % 3 == 0:   # make adjacency credit reachable
        for w in win:
            if w["kind"] == "prevent": w["accept"] = (rng.choice([1, 2]),)
    logp = torch.log_softmax(torch.randn(T, 4, 4, dtype=torch.float64) * 1.5, -1)
    out = lattice(logp, call, rw, logp_ref=torch.log_softmax(torch.randn(T, 4, 4, dtype=torch.float64), -1))
    EJ, EA = brute_force(logp.numpy(), call, rw)
    d = max(abs(out["J"].item() - EJ), abs(out["P_alarm"].item() - EA)); worst = max(worst, d)
print("max |lattice - brute force| over 40 random calls:", worst)
# Monte-Carlo check of sampling + traj_return against the lattice
T = 12; call = {"turns": [0] * T, "_win": [{"kind": "prevent", "l": 3, "v": 7, "accept": (1, 2)}, {"kind": "remedy", "l": 8, "v": 11, "accept": (3,)}]}
logp = torch.log_softmax(torch.randn(T, 4, 4, dtype=torch.float64), -1)
acts, sts = sample_trajectories(logp, 200000, gen=torch.Generator().manual_seed(1))
tb = reward_tables(call)
R = np.array([traj_return(a, call, tables=tb) for a in acts.tolist()[:50000]])
print("lattice J", lattice(logp, call)["J"].item(), " MC mean (50k)", R.mean(), "+-", R.std() / np.sqrt(len(R)) * 2)
# exact gradient vs score-function estimate (large G)
lp = logp.clone().requires_grad_(True)
g_exact = torch.autograd.grad(lattice(lp, call)["J"], lp)[0]
lp2 = logp.clone().requires_grad_(True)
Rt = torch.tensor(R); lpt = traj_logprob(lp2, acts[:50000], sts[:50000])
g_mc = torch.autograd.grad(((Rt - Rt.mean()) * lpt).mean(), lp2)[0]
print("cos(exact grad, MC score-function grad, 50k samples):", torch.nn.functional.cosine_similarity(g_exact.flatten(), g_mc.flatten(), 0).item())
# proper check: gradient w.r.t. pre-softmax logits (what training differentiates)
x = torch.randn(T, 4, 4, dtype=torch.float64)
xa = x.clone().requires_grad_(True)
g_exact = torch.autograd.grad(lattice(torch.log_softmax(xa, -1), call)["J"], xa)[0]
L = torch.log_softmax(x, -1)
for n in (1000, 10000, 100000):
    acts, sts = sample_trajectories(L, n, gen=torch.Generator().manual_seed(n))
    R = torch.tensor([traj_return(a, call, tables=tb) for a in acts.tolist()])
    xb = x.clone().requires_grad_(True)
    g = torch.autograd.grad(((R - R.mean()) * traj_logprob(torch.log_softmax(xb, -1), acts, sts)).mean(), xb)[0]
    print(f"logits-space cos(exact, MC n={n}):", round(torch.nn.functional.cosine_similarity(g_exact.flatten(), g.flatten(), 0).item(), 4))
