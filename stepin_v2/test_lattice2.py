import itertools, math, random, sys, os
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lattice2 import build, lattice, simulate, states_of, TB, sample
rng = random.Random(0); torch.manual_seed(0)
worst = 0.0; maxS = 0
for trial in range(60):
    T = rng.randint(3, 6)
    evs = []
    for _ in range(rng.randint(0, 4)):
        l = rng.randint(0, T - 1); v = rng.randint(l, T - 1)
        kind = rng.choice(["prevent", "remedy"])
        evs.append({"kind": kind, "l": l, "v": v,
                    "accept": ("CAUTION", "STRONG") if kind == "prevent" else ("REMEDIATE",)})
    tab = build(None, evs, T); maxS = max(maxS, tab["S"])
    logp = torch.log_softmax(torch.randn(T, 4, TB, 4, dtype=torch.float64) * 1.5, -1)
    o = lattice(logp, tab)
    EJ = EA = 0.0
    for acts in itertools.product(range(4), repeat=T):
        lp = sum(logp[t, s, tb, a].item() for t, ((s, tb), a) in enumerate(zip(states_of(acts), acts)))
        pr = math.exp(lp)
        EJ += pr * simulate(acts, tab); EA += pr * any(a != 0 for a in acts)
    worst = max(worst, abs(o["J"].item() - EJ), abs(o["P_alarm"].item() - EA))
print(f"60 random calls (up to {maxS} overlapping events): max |lattice - brute force| = {worst:.2e}")
# Monte-Carlo with the sampler on a longer call
T = 12
evs = [{"kind": "prevent", "l": 2, "v": 6, "accept": ("CAUTION", "STRONG")}, {"kind": "prevent", "l": 4, "v": 6, "accept": ("CAUTION", "STRONG")},
       {"kind": "remedy", "l": 7, "v": 11, "accept": ("REMEDIATE",)}, {"kind": "remedy", "l": 9, "v": 11, "accept": ("REMEDIATE",)}]
tab = build(None, evs, T)
logp = torch.log_softmax(torch.randn(T, 4, TB, 4, dtype=torch.float64), -1)
acts, st = sample(logp, 20000, gen=torch.Generator().manual_seed(1))
R = np.array([simulate(a, tab) for a in acts.tolist()])
print("lattice J", round(lattice(logp, tab)["J"].item(), 4), " Monte Carlo", round(R.mean(), 4), "+-", round(2 * R.std() / np.sqrt(len(R)), 4))
