# z_t from the whole call must equal z_t computed from the prefix X_<=t only.
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common4 import *
M = Causal(device="cuda:0", dtype=torch.float32); M.m.eval()
cos = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1)
worst, rel = 1.0, 0.0
with torch.no_grad():
    for c in load_split("devsel")[:3]:
        segs = turn_segments(c); full = M.encode(segs)
        for k in (1, len(segs) // 2, len(segs) - 2):
            pre = M.encode(segs[:k])
            worst = min(worst, float(cos(full[:k], pre).min()))
            rel = max(rel, float((full[:k] - pre).norm() / pre.norm()))
        print(c["id"], len(segs), "turns; min cosine so far", round(worst, 6), "max rel diff", f"{rel:.2e}", flush=True)
print("PASS" if worst > 0.9999 else "FAIL", worst, rel)
