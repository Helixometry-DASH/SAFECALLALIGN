import sys, os, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
calls = load_split("train")
calls.sort(key=lambda c: -c["audio"]["duration_ms"])
ck = int(sys.argv[1]) if len(sys.argv) > 1 else 0
M = StepInModel(device="cuda:0", grad_ckpt=bool(ck))
M.m.print_trainable_parameters(); M.m.train()
for c in [calls[0], calls[500], calls[1500]]:
    segs = turn_segments(c)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    z = M.encode(segs); lp = M.policy_logits(z)
    out = lattice(lp, c, logp_ref=lp.detach())
    loss = -out["J"] + 0.05 * out["KL"] + out["P_alarm"]
    loss.backward(); torch.cuda.synchronize()
    print(f"{c['id']} {c['audio']['duration_ms']/1000:.0f}s turns {len(segs)} fwd+bwd {time.time()-t0:.2f}s peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB  J {out['J'].item():.3f}")
    # message pass
    t0 = time.time()
    k = max(i for i, t in enumerate(c["turns"]) if t["action"] != "NONE") if c["variant"] == "fraud" else None
    if k is not None:
        lpm = M.message_logprob(segs[:k + 1], A2I[c["turns"][k]["action"]], c["turns"][k]["advice"])
        lpm.backward(); torch.cuda.synchronize()
        print(f"   message pass {time.time()-t0:.2f}s peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB  lp {lpm.item():.3f}")
