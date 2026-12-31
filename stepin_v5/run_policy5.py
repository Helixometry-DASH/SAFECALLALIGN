# STEP-IN v5 (all five languages), Stages 2-3 on one Stage-1 feature set (CPU):
#   event-grounded BC -> + corrective supervision -> TIPO        (no trajectory DPO: removed, user 2026-12-16)
# Settings start from the best English v4 run; every choice is made on Dev-select only.
# TIPO runs whose expected Dev alarm probability exceeds the budget delta in ANY language are rejected.
#   python stepin_v5/run_policy5.py --feat runs/stepin_v5_all5/feat_C --out runs/stepin_v5_all5/pol_C
import argparse, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT = "/home/girish/Girish/SAFECALLALIGN"
ap = argparse.ArgumentParser()
ap.add_argument("--feat", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--aux", default="F,E,H,K,S,R"); ap.add_argument("--w-init", default="act")
ap.add_argument("--jobs", type=int, default=3)   # shared server: 3 runs x 2 threads
ap.add_argument("--delta", type=float, default=0.04)
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
PY = f"{ROOT}/envs/fraudgen/bin/python"


def run(name, args):
    out = f"{A.out}/{name}"
    if not os.path.exists(f"{out}/eval.json"):
        cmd = [PY, f"{ROOT}/stepin_v5/policy4.py", "--feat", A.feat, "--aux", A.aux, "--out", out] + args
        with open(f"{A.out}/{name}.log", "w") as fh:
            r = subprocess.run(["nice", "-n", "10", "ionice", "-c3"] + cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                               env=dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2"))
        if r.returncode:
            print(json.dumps({"FAILED": name, "log": f"{A.out}/{name}.log"}), flush=True); raise SystemExit(1)
    E = json.load(open(f"{out}/eval.json"))
    dev = [json.loads(l) for l in open(f"{out}/log.jsonl") if '"eval"' in l]
    best = [r for r in dev if r["eval"] == f"epoch {E['best_epoch']}"][-1]
    alarm = E.get("dev_alarm_prob_pct_by_lang", {})
    ok = all(v <= 100 * A.delta + 1e-9 for v in alarm.values())
    print(json.dumps({"run": name, "best_epoch": E["best_epoch"], "dev_obj": best["dev_obj"], "dev": best["dev"],
                      "dev_by_lang": best.get("dev_by_lang"), "dev_alarm_by_lang": alarm, "within_budget": ok,
                      "test_cal": E["test_calibrated"], "test_uncal": E["test_uncalibrated"]}), flush=True)
    return best["dev_obj"], name, ok


def stage(jobs, budget=False):
    with ThreadPoolExecutor(min(A.jobs, len(jobs))) as ex:
        res = list(ex.map(lambda j: run(*j), jobs))
    pool = [r for r in res if r[2]] if budget else res
    if budget and not pool:                      # nothing within budget: least-over-budget fallback, reported
        print(json.dumps({"warning": "no TIPO run within the alarm budget in every language"}), flush=True)
        pool = res
    b = max(pool); print(json.dumps({"stage_best": b[1], "dev_obj": b[0]}), flush=True); return b[1]


W = ["--w-init", A.w_init]
H = lambda n: f"{A.out}/{n}/head.pt"
# Stage 2: event-grounded BC without corrective supervision (comparison row): positive weight only
bc0 = stage([(f"bc_w{w}", ["--method", "bc", "--dagger", "0", "--epochs", "15", "--pos-w", str(w)] + W) for w in (1, 2, 3)])
# + corrective supervision: positive weight x learning rate (English kept improving to its last epoch: 15 epochs)
bc1 = stage([(f"bcd_w{w}_lr{lr}", ["--method", "bc", "--dagger", "1", "--epochs", "15", "--pos-w", str(w), "--lr", lr] + W)
             for w in (1, 2, 3) for lr in ("3e-4", "1e-3")])
# Stage 3: TIPO from BC + corrective (English best: beta 0.05, c_u 1.0, xi 0.5); grid around it; alarm budget per language
tipo = stage([(f"tipo_b{b}_cu{cu}_xi{xi}", ["--method", "tipo", "--init", H(bc1), "--epochs", "15", "--beta", str(b),
               "--c-u", str(cu), "--xi", str(xi), "--delta", str(A.delta)])
              for b in (0.03, 0.05, 0.1, 0.3) for cu in (0.5, 1.0, 2.0) for xi in (0.5,)], budget=True)
# calibration rule for tau(s0): conformal bound, or tuned on Dev but never below the bound (guarantee kept)
TA = json.load(open(f"{A.out}/{tipo}/eval.json"))["args"]         # same reward / budget as the trained run
r = subprocess.run(["nice", "-n", "10", "ionice", "-c3", PY, f"{ROOT}/stepin_v5/policy4.py", "--feat", A.feat, "--aux", A.aux,
                    "--out", f"{A.out}/{tipo}", "--method", "tipo", "--retune", "--calib-rule", "tuned",
                    "--beta", str(TA["beta"]), "--c-u", str(TA["c_u"]), "--xi", str(TA["xi"]), "--delta", str(TA["delta"])],
                   cwd=ROOT, stdout=open(f"{A.out}/{tipo}.retune.log", "w"), stderr=subprocess.STDOUT,
                   env=dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2"))
rule = "conformal"
if r.returncode == 0:
    c = json.load(open(f"{A.out}/{tipo}/eval.json"))["dev_calibrated"]["obj"]
    t = json.load(open(f"{A.out}/{tipo}/eval.tuned.json"))["dev_calibrated"]["obj"]
    rule = "tuned" if t > c + 1e-9 else "conformal"
    print(json.dumps({"calib_rule_dev_obj": {"conformal": c, "tuned": t}, "chosen": rule}), flush=True)
json.dump({"bc": bc0, "bc_corrective": bc1, "tipo": tipo, "calib_rule": rule,
           "eval_file": "eval.tuned.json" if rule == "tuned" else "eval.json", "note": "no trajectory DPO (removed)"},
          open(f"{A.out}/chosen.json", "w"), indent=1)
print("POLICY DONE", flush=True)
