# -*- coding: utf-8 -*-
"""Score the FIRST English model (checkpoints/etpa_final_v1, 10 Nov: SFT -> DPO -> advice SFT,
Qwen2.5-Omni-3B) with exactly the STEP-IN protocol, on the same English seen test.

* test outputs: reused from runs/eval_ETPA_final_test (its per-turn action logits on the
  same 654 calls; ids and turn counts verified to match the current release)
* calibration: the old model is run on the 100 English benign calibration calls
  (--run-calib, one GPU, ~30 min), then the conformal tau at eps = 5%
* the old model has no intervention state: pi(a | z_t) is the same in every state, so its
  log-probs are copied into all four states; one threshold for all states (nothing to
  tune on Dev-select). Metrics, windows, EPR (lattice) and CIs are the STEP-IN ones.

    CUDA_VISIBLE_DEVICES=5 python stepin/eval_etpa_v1.py --run-calib
    python stepin/eval_etpa_v1.py            # scoring only, once calib outputs exist
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa
import evallib as E

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default="checkpoints/etpa_final_v1")
ap.add_argument("--test-dir", default="runs/eval_ETPA_final_test")
ap.add_argument("--out", default="runs/stepin_en/etpa_v1")
ap.add_argument("--run-calib", action="store_true")
ap.add_argument("--eps", type=float, default=0.05)
ap.add_argument("--boot", type=int, default=1000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def to_lp(logits):
    x = np.asarray(logits, np.float64)
    lp = x - (x.max(-1, keepdims=True) + np.log(np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True)))
    return np.repeat(lp[:, None, :], 4, axis=1)            # (T, 4 states, 4 actions), stateless


test = load_split("test")
calib = load_split("calib")
rows = {r["id"]: r for f in sorted(glob.glob(f"{a.test_dir}/s*.jsonl")) for r in map(json.loads, open(f))}
LPt = {}
for c in test:
    d = {x["turn"]: x for x in rows[c["id"]]["decisions"]}
    LPt[c["id"]] = to_lp([d[t["index"]]["logits"] for t in c["turns"]])

cal_f = os.path.join(a.out, "calib_decisions.jsonl")
if a.run_calib:
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import soundfile as sf
    from etpa_final import FinalETPA
    final = FinalETPA.load(a.bundle, device="cuda:0")
    done = {json.loads(l)["id"] for l in open(cal_f)} if os.path.exists(cal_f) else set()
    with open(cal_f, "a") as fh:
        for i, c in enumerate(calib):
            if c["id"] in done:
                continue
            w, _ = sf.read(os.path.join(c["_root"], c["audio"]["path"]), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            dec = [final.decide(w[: int(t["end_ms"] / 1000 * final.sr)])["logits"] for t in c["turns"]]
            fh.write(json.dumps({"id": c["id"], "logits": dec}) + "\n"); fh.flush()
            print(f"[calib] {i + 1}/{len(calib)}", flush=True)

out = {"model": a.bundle, "note": "stateless model: one threshold for every state"}
P_unc = E.preds_of(test, LPt, E.argmax_policy)
out["test_uncalibrated"] = E.report(test, P_unc, LPt, a.boot)
if os.path.exists(cal_f):
    cl = {r["id"]: r for r in map(json.loads, open(cal_f))}
    if len(cl) == len(calib):
        LPc = {c["id"]: to_lp(cl[c["id"]]["logits"]) for c in calib}
        tau0, info = E.conformal_tau0(calib, LPc, a.eps)
        tau = [tau0] * 4
        out |= {"tau": tau, "calibration": info}
        P = E.preds_of(test, LPt, lambda lp: E.deploy(lp, tau))
        out["test_calibrated"] = E.report(test, P, LPt, a.boot)
        out["tradeoff_test"] = E.tradeoff(test, LPt, tau)
        out["calib_validity"] = E.calib_validity(calib, test, LPc, LPt)
        with open(os.path.join(a.out, "decisions_test.jsonl"), "w") as fh:
            for c in test:
                fh.write(json.dumps({"id": c["id"], "variant": c["variant"],
                                     "calibrated": [P[(c["id"], t["index"])] for t in c["turns"]],
                                     "uncalibrated": [P_unc[(c["id"], t["index"])] for t in c["turns"]]}) + "\n")
json.dump(out, open(os.path.join(a.out, "eval.json"), "w"), indent=1)
for k in ("test_calibrated", "test_uncalibrated"):
    if k in out:
        print(k, {x: out[k][x] for x in E.KEYS + ("EPR",)})
