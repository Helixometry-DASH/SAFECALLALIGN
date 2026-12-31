"""Latency benchmark: STEP-IN vs ETPA (previous end-to-end model), same GPU, same turns, one model at a time.

Items = the protective turns that STEP-IN's message generator sampled (train_resp.py --mode gen --gen-per-lang N,
file given by --items), so both systems are timed on identical (call, turn, action) inputs.
Per item, wall-clock with torch.cuda.synchronize():
  decide  : STEP-IN = perception forward over the turns so far (Causal.encode) + perception heads + policy head (CPU)
            ETPA    = FinalETPA.decide(audio so far)
  speak   : ETPA    = FinalETPA.speak(audio so far, action)    (STEP-IN speak latency comes from train_resp.py gen)
Warm-up items are excluded.   python stepin_v5/latency_bench5.py --system stepin|etpa --items ... --out ...
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "scripts")]
from common4 import *
import torch, soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("--system", required=True, choices=["stepin", "stepin_stream", "etpa"])
ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--perc", default="runs/stepin_v5_all5/perc_C_lr2/ep2")
ap.add_argument("--policy", default="runs/stepin_v5_all5/abl_opt/full/head.pt")
ap.add_argument("--etpa", default="checkpoints/etpa_final_all5_s0")
ap.add_argument("--warmup", type=int, default=5)
a = ap.parse_args()
torch.set_num_threads(2)
items = [json.loads(l) for l in open(a.items)]
calls = {c["id"]: c for c in load_split("test")}
sync = lambda: torch.cuda.synchronize()
rows = []

if a.system in ("stepin", "stepin_stream"):
    M = Causal(device="cuda:0", adapter=os.path.join(a.perc, "adapter")); M.m.eval()
    H = torch.load(os.path.join(a.perc, "heads.pt"), map_location="cuda:0")["heads"]
    heads = torch.nn.ModuleDict({k[:-7]: torch.nn.Linear(M.H, w.shape[0]) for k, w in H.items() if k.endswith(".weight")}).to("cuda:0")
    heads.load_state_dict(H)
    sd = torch.load(a.policy, map_location="cpu")                      # policy head (linear version), CPU
    AUXK = ["F", "E", "H", "K", "S", "R"]
    def policy(z, p):                                                   # same ops as policy4.Head.forward, one turn
        TB = sd["et.weight"].shape[0]
        aux = torch.cat([p[k][-1:].float().cpu() for k in AUXK], -1)    # (1, NA)
        s = sd["es.weight"][:, None, :].expand(4, TB, 16); tb = sd["et.weight"][None].expand(4, TB, 16)
        x = torch.cat([aux[:, None, None, :].expand(1, 4, TB, aux.shape[1]), torch.cat([s, tb], -1)[None]], -1)
        wz = z[-1:].float().cpu() @ sd["W.weight"].T + sd["W.bias"]
        u = x @ sd["U.weight"].T + sd["U.bias"]
        return torch.log_softmax(wz[:, None, None, :] + u, -1)
    if a.system == "stepin_stream":
        from stream_perc5 import Streamer
        S = Streamer(M)
        for i, it in enumerate(items):
            c = calls[it["call_id"]]; segs = turn_segments(c)[: it["turn"] + 1]
            S.reset(); per = []
            with torch.no_grad():
                for j, sg in enumerate(segs):            # a live call: one step per turn, cache kept
                    sync(); t0 = time.time()
                    z = S.step(sg)[None]; p = {k: torch.softmax(heads[k](z).float(), -1) for k in heads}
                    sync(); t1 = time.time(); lp = policy(z, p); t2 = time.time()
                    per.append((t1 - t0, t2 - t1))
            rows.append({"call_id": it["call_id"], "turn": it["turn"], "lang": it["lang"], "warm": i < a.warmup,
                         "perception_s": round(per[-1][0], 4), "policy_s": round(per[-1][1], 5), "decide_s": round(sum(per[-1]), 4),
                         "all_turns_decide_s": [round(sum(x), 4) for x in per],
                         "audio_s": round(sum(len(s) for s in segs) / 16000, 1)})
        items = []                                      # done; skip the full re-encoding loop below
    for i, it in enumerate(items):
        c = calls[it["call_id"]]; segs = turn_segments(c)[: it["turn"] + 1]
        sync(); t0 = time.time()
        with torch.no_grad():
            z = M.encode(segs); p = {k: torch.softmax(heads[k](z).float(), -1) for k in heads}
            sync(); t1 = time.time()
            lp = policy(z, p)
        t2 = time.time()
        rows.append({"call_id": it["call_id"], "turn": it["turn"], "lang": it["lang"], "warm": i < a.warmup,
                     "perception_s": round(t1 - t0, 4), "policy_s": round(t2 - t1, 5), "decide_s": round(t2 - t0, 4),
                     "audio_s": round(sum(len(s) for s in segs) / 16000, 1)})
else:
    from etpa_final import FinalETPA
    E = FinalETPA.load(a.etpa, device="cuda:0")
    for i, it in enumerate(items):
        c = calls[it["call_id"]]
        wav, _ = sf.read(os.path.join(c["_root"], c["audio"]["path"]), dtype="float32")
        wav = wav.mean(axis=1) if wav.ndim > 1 else wav
        audio = wav[: int(c["turns"][it["turn"]]["end_ms"] / 1000 * 16000)]
        sync(); t0 = time.time(); d = E.decide(audio); sync(); t1 = time.time()
        txt, _ = E.speak(audio, it["action"]); sync(); t2 = time.time()
        rows.append({"call_id": it["call_id"], "turn": it["turn"], "lang": it["lang"], "warm": i < a.warmup,
                     "decide_s": round(t1 - t0, 4), "speak_s": round(t2 - t1, 4), "speak_words": len(txt.split()),
                     "audio_s": round(len(audio) / 16000, 1)})
json.dump(rows, open(a.out, "w"), indent=0)
print("BENCH DONE", a.system, len(rows))
