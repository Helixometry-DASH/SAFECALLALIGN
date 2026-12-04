# -*- coding: utf-8 -*-
"""STEP-IN English evaluation on the SEEN test set (paper Sec. 3.3 'Inference', App. B).

1. encode calib / devsel / test once per checkpoint -> log pi(a | z_t, s) for every state
2. deployed policy: at turn t in state s, intervene iff 1 - pi(NONE | z_t, s) > tau_s, then
   the most likely protective action; the state follows the model's own actions
3. tau_s0: conformal, the ceil((n+1)(1-eps))-th smallest call score
   M(X) = max_t [1 - pi(NONE | z_t, s0)] over the n = 100 benign calibration calls
   tau_sC, tau_sW, tau_sR: tuned on Dev-select (deployed reward, fixed Table-3 reward)
4. metrics_etpa.score (all 8 metrics, half-open windows = the lattice's), EPR from the
   exact lattice under the fixed reward, 95% bootstrap CIs over calls.
   'uncalibrated' = argmax over all four actions (the SFT-uncalibrated row).

    CUDA_VISIBLE_DEVICES=5 python stepin/evaluate.py --run runs/stepin_en/sft_s0/ep2
    CUDA_VISIBLE_DEVICES=5 python stepin/evaluate.py --run runs/stepin_en/tipo_s0/ep2 --init runs/stepin_en/sft_s0/ep2
"""
import argparse, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa
from metrics_etpa import score  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="checkpoint dir with adapter/ and head.pt")
ap.add_argument("--init", default=None, help="SFT checkpoint the run was trained from")
ap.add_argument("--eps", type=float, default=0.05)
ap.add_argument("--splits", default="calib,devsel,test")
ap.add_argument("--dev-limit", type=int, default=0, help="first N pairs of devsel (Exp. 2 curves)")
ap.add_argument("--smoke", type=int, default=0, help="first N pairs/calls per split (tests)")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--no-encode", action="store_true")
ap.add_argument("--tag", default="")
a = ap.parse_args()

import torch

def cache_path(split):
    lim = f"_lim{a.dev_limit}" if (split == "devsel" and a.dev_limit) else ""
    return os.path.join(a.run, f"logp_{split}{lim}.pt")

SPL = {s: load_split(s) for s in a.splits.split(",")}
if a.dev_limit and "devsel" in SPL:
    keep = sorted({c["pair_id"] for c in SPL["devsel"] if c["variant"] == "fraud"})[:a.dev_limit]
    SPL["devsel"] = [c for c in SPL["devsel"] if c["pair_id"] in set(keep)]

if a.smoke:
    for s in SPL:
        if s == "calib":
            SPL[s] = SPL[s][:a.smoke * 4]
        else:
            keep = sorted({c["pair_id"] for c in SPL[s]})[:a.smoke]
            SPL[s] = [c for c in SPL[s] if c["pair_id"] in set(keep)]
    a.tag = a.tag or "_smoke"
_cp = cache_path
cache_path = lambda s: _cp(s).replace(".pt", "_smoke.pt") if a.smoke else _cp(s)
need = [s for s in SPL if not os.path.exists(cache_path(s))]
if need and not a.no_encode:
    from peft import PeftModel
    if a.init:
        M = StepInModel(device="cuda:0", sft_adapter=[os.path.join(x, "adapter") for x in a.init.split(",")], new_lora=False)
    else:
        M = StepInModel(device="cuda:0", new_lora=False)
    M.m = PeftModel.from_pretrained(M.m, os.path.join(a.run, "adapter"))
    M.load_head(a.run)
    M.m.eval()
    for s in need:
        out = {}
        with torch.no_grad():
            for i, c in enumerate(SPL[s]):
                out[c["id"]] = M.policy_logits(M.encode(turn_segments(c))).cpu()
                if i % 100 == 0:
                    print(f"[eval] {s} {i}/{len(SPL[s])}", flush=True)
        torch.save(out, cache_path(s))
LP = {s: {k: v.double().numpy() for k, v in torch.load(cache_path(s)).items()} for s in SPL}


from evallib import *  # noqa


out = {"run": a.run, "init": a.init, "eps": a.eps}
if "calib" in SPL:
    tau0, info = conformal_tau0(SPL["calib"], LP["calib"], a.eps, strict=not a.smoke)
    out["tau_s0"] = tau0; out["calibration"] = info
    if "devsel" in SPL:
        tau, dev_r = tune_others(SPL["devsel"], LP["devsel"], tau0)
        out["tau"] = tau; out["devsel_reward_per_call"] = dev_r
        dpreds = preds_of(SPL["devsel"], LP["devsel"], lambda lp: deploy(lp, tau))
        out["devsel"] = report(SPL["devsel"], dpreds, LP["devsel"], 0)
    if "test" in SPL:
        tpreds = preds_of(SPL["test"], LP["test"], lambda lp: deploy(lp, out["tau"]))
        out["test_calibrated"] = report(SPL["test"], tpreds, LP["test"], a.boot)
        upreds = preds_of(SPL["test"], LP["test"], argmax_policy)
        out["test_uncalibrated"] = report(SPL["test"], upreds, LP["test"], a.boot)
        with open(os.path.join(a.run, f"decisions_test{a.tag}.jsonl"), "w") as fh:
            for c in SPL["test"]:
                fh.write(json.dumps({"id": c["id"], "variant": c["variant"],
                                     "calibrated": [tpreds[(c["id"], t["index"])] for t in c["turns"]],
                                     "uncalibrated": [upreds[(c["id"], t["index"])] for t in c["turns"]]}) + "\n")
if "test" in SPL and "tau" in out:
    out["tradeoff_test"] = tradeoff(SPL["test"], LP["test"], out["tau"])         # Fig. 4
    out["calib_validity"] = calib_validity(SPL["calib"], SPL["test"], LP["calib"], LP["test"])
json.dump(out, open(os.path.join(a.run, f"eval{a.tag}.json"), "w"), indent=1)
for k in ("test_calibrated", "test_uncalibrated", "devsel"):
    if k in out:
        print(k, {x: out[k][x] for x in KEYS + ("EPR",)})
print("tau", out.get("tau"))
