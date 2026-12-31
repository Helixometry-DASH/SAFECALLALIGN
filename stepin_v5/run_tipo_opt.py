# TIPO optimisation sweep (objective / reward settings only, no architecture change). CPU, low priority.
# Every run: same init (the chosen BC + corrective head), 15 epochs, --min-epoch 1 (TIPO must be applied),
# selection on Dev only. Diagnosis of the v5 TIPO run that motivates each knob:
#   temp   expected reward rose 4.63 -> 5.23 but the deployed (deterministic) decisions hardly moved:
#          score J / P_alarm under a sharpened policy so training tracks the deployed decision
#   c_ben  the alarm budget was never active (mu = 0; benign P_alarm ~1% < delta 4%): benign calls gave
#          no gradient; add the benign reward E[-c_u * #interventions] directly
#   bc_w   keep the annotated action type / timing (A-F1) while TIPO moves the timing
#   delta  a tighter budget that is actually active; c_u / xi / beta: reward balance and KL strength
#   python stepin_v5/run_tipo_opt.py --pol runs/stepin_v5_all5/pol_C --feat runs/stepin_v5_all5/feat_C \
#          --out runs/stepin_v5_all5/tipo_opt
import argparse, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT = "/home/girish/Girish/SAFECALLALIGN"; PY = f"{ROOT}/envs/fraudgen/bin/python"
ap = argparse.ArgumentParser()
ap.add_argument("--pol", required=True); ap.add_argument("--feat", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--jobs", type=int, default=3)
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
CH = json.load(open(f"{A.pol}/chosen.json")); INIT = f"{A.pol}/{CH['bc_corrective']}/head.pt"
BASE = dict(beta=0.1, c_u=0.5, xi=0.5, delta=0.04, temp=1.0, c_ben=0.0, bc_w=0.0)
GRID = [  # single knobs
    dict(temp=0.5), dict(temp=0.25), dict(c_ben=1.0), dict(c_ben=3.0), dict(bc_w=0.5), dict(bc_w=1.0),
    dict(delta=0.01), dict(c_u=1.0),
    # combinations
    dict(temp=0.5, c_ben=1.0, bc_w=0.5), dict(temp=0.5, c_ben=3.0, bc_w=1.0), dict(temp=0.25, c_ben=1.0, bc_w=0.5),
    dict(temp=0.5, c_ben=1.0, bc_w=0.5, c_u=1.0), dict(temp=0.5, delta=0.01, bc_w=0.5),
    dict(temp=0.5, c_ben=1.0, bc_w=0.5, beta=0.05), dict(temp=0.5, c_ben=1.0, bc_w=0.5, xi=1.0),
    dict(temp=0.25, c_ben=3.0, bc_w=1.0, c_u=1.0)]
ENV = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")


def name(c):
    return "t" + "_".join(f"{k}{v}" for k, v in sorted(c.items()))


def run(c):
    p = dict(BASE, **c); n = name(c); out = f"{A.out}/{n}"
    if not os.path.exists(f"{out}/eval.json"):
        cmd = [PY, f"{ROOT}/stepin_v5/policy4.py", "--feat", A.feat, "--aux", "F,E,H,K,S,R", "--method", "tipo", "--init", INIT,
               "--epochs", "15", "--min-epoch", "1", "--out", out] + \
              sum([[f"--{k.replace('_', '-')}", str(v)] for k, v in p.items()], [])
        with open(f"{out}.log", "w") as fh:
            r = subprocess.run(["nice", "-n", "10", "ionice", "-c3"] + cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=ENV)
        if r.returncode:
            print(json.dumps({"failed": n}), flush=True); return None
    e = json.load(open(f"{out}/eval.json"))
    rec = {"run": n, "cfg": p, "best_epoch": e.get("best_epoch"), "dev_obj": (e.get("dev_calibrated") or {}).get("obj"),
           "dev": e.get("dev_calibrated"), "test_uncal": e.get("test_uncalibrated"), "test_cal": e.get("test_calibrated"),
           "unseen_uncal": e.get("test_unseen_uncalibrated"), "unseen_cal": e.get("test_unseen_calibrated")}
    print(json.dumps(rec), flush=True); return rec


with ThreadPoolExecutor(A.jobs) as ex:
    res = [r for r in ex.map(run, GRID) if r]
json.dump(res, open(f"{A.out}/results.json", "w"), indent=1)
print("TIPO OPT DONE", flush=True)
