# Stages 2-3 of STEP-IN v4 and every trained baseline, on one Stage-1 feature set (CPU).
# Every choice (hyper-parameters, epochs) is made on Dev-select; calibration calls are touched once per run.
#   python stepin_v4/run_policy4.py --feat runs/stepin_v4_en/feat_C --out runs/stepin_v4_en/pol_C
import argparse, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
ROOT = "/home/girish/Girish/SAFECALLALIGN"
ap = argparse.ArgumentParser()
ap.add_argument("--feat", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--aux", default="F,E,H,K"); ap.add_argument("--w-init", default="zero")
ap.add_argument("--jobs", type=int, default=8)
ap.add_argument("--only", default="", help="comma list of stages to run (default: all)")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
PY = f"{ROOT}/envs/fraudgen/bin/python"


def run(name, args):
    out = f"{A.out}/{name}"
    if not os.path.exists(f"{out}/eval.json"):
        cmd = [PY, f"{ROOT}/stepin_v4/policy4.py", "--feat", A.feat, "--aux", A.aux, "--out", out] + args
        with open(f"{A.out}/{name}.log", "w") as fh:
            r = subprocess.run(["nice", "-n", "5"] + cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                               env=dict(os.environ, OMP_NUM_THREADS="4"))
        if r.returncode:
            print(json.dumps({"FAILED": name, "log": f"{A.out}/{name}.log"}), flush=True); raise SystemExit(1)
    E = json.load(open(f"{out}/eval.json"))
    dev = [json.loads(l) for l in open(f"{out}/log.jsonl") if '"eval"' in l]
    best = [r for r in dev if r["eval"] == f"epoch {E['best_epoch']}"][-1]
    print(json.dumps({"run": name, "best_epoch": E["best_epoch"], "dev_obj": best["dev_obj"], "dev": best["dev"],
                      "test_cal": E["test_calibrated"]}), flush=True)
    return best["dev_obj"], name


def stage(jobs):
    with ThreadPoolExecutor(min(A.jobs, len(jobs))) as ex:
        res = list(ex.map(lambda j: run(*j), jobs))
    b = max(res); print(json.dumps({"stage_best": b[1], "dev_obj": b[0]}), flush=True); return b[1]


W = ["--w-init", A.w_init]
H = lambda n: f"{A.out}/{n}/head.pt"
# --- baselines that do not depend on the STEP-IN chain
sft = stage([("sft", ["--method", "sft", "--epochs", "8"] + W)])
stage([("sft_dpo", ["--method", "stepdpo", "--init", H(sft), "--epochs", "4", "--lr", "1e-4"]),
       ("early", ["--method", "early"])])
# --- STEP-IN Stage 2: event-grounded BC (no corrective), + corrective supervision (DAgger), tuned on Dev
bc0 = stage([(f"bc_w{w}", ["--method", "bc", "--dagger", "0", "--epochs", "10", "--pos-w", str(w)] + W) for w in (1, 2, 3)])
bc1 = stage([(f"bcd_w{w}", ["--method", "bc", "--dagger", "1", "--epochs", "10", "--pos-w", str(w)] + W) for w in (1, 2, 3)])
# paper-literal oracle (least severe preventive action), for the ablation
stage([("bcd_least", ["--method", "bc", "--dagger", "1", "--epochs", "10", "--oracle", "least",
                      "--pos-w", bc1.split("_w")[-1]] + W)])
# --- + trajectory DPO (filtered, balanced named defects); Dev may keep epoch 0 (= the BC policy)
td = stage([(f"tdpo_lr{lr}", ["--method", "tdpo", "--init", H(bc1), "--epochs", "4", "--lr", lr, "--sft-w", "1.0"])
            for lr in ("3e-5", "1e-4")])
ref = H(td)                                     # pi_ref for Stage 3 and for every RL baseline
# --- Stage 3: TIPO, tuned on Dev
tipo = stage([(f"tipo_b{b}_cu{cu}_xi{xi}", ["--method", "tipo", "--init", ref, "--epochs", "12", "--beta", str(b),
               "--c-u", str(cu), "--xi", str(xi)]) for b in (0.05, 0.1, 0.3) for cu in (0.5, 1.0) for xi in (0.5,)])
best = json.load(open(f"{A.out}/{tipo}/eval.json"))["args"]
same = ["--init", ref, "--epochs", "12", "--beta", str(best["beta"]), "--c-u", str(best["c_u"]), "--xi", str(best["xi"])]
# --- sampled baselines: same reference, reward, beta, batches and number of updates as the chosen TIPO
stage([("grpo_G8", ["--method", "grpo", "--G", "8"] + same), ("drgrpo_G8", ["--method", "drgrpo", "--G", "8"] + same)]
      + [(f"cgrpo_G{g}", ["--method", "cgrpo", "--G", str(g)] + same) for g in (4, 8, 16, 32)])
json.dump({"sft": sft, "bc": bc0, "bc_corrective": bc1, "tdpo": td, "tipo": tipo}, open(f"{A.out}/chosen.json", "w"), indent=1)
print("POLICY DONE", flush=True)
