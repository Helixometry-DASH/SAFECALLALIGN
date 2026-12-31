# Targeted TIPO runs from the error analysis (runs/stepin_v5_all5/error_analysis/):
#   * repeats (an acceptable warning for an event already answered) are ~11% of all fraud-call interventions,
#     two thirds of the precision loss, highest in Korean -> a separate, larger repeat cost c_rep
#   * misses are mostly a WRONG action in the window, not silence -> severity credit xi / BC anchor
#   * unseen types: the fraud-type input K cannot name an unseen type -> policy without K (BC + TIPO re-run)
# Base = the best TIPO so far (c_u 1.0). Same init, 15 epochs, --min-epoch 1, Dev-only selection. CPU, low priority.
import argparse, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT = "/home/girish/Girish/SAFECALLALIGN"; PY = f"{ROOT}/envs/fraudgen/bin/python"
ap = argparse.ArgumentParser()
ap.add_argument("--pol", required=True); ap.add_argument("--feat", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--jobs", type=int, default=2)
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
CH = json.load(open(f"{A.pol}/chosen.json")); INIT = f"{A.pol}/{CH['bc_corrective']}/head.pt"
BC = json.load(open(f"{A.pol}/{CH['bc_corrective']}/eval.json"))["args"]
BASE = dict(beta=0.1, c_u=1.0, xi=0.5, delta=0.04)
ENV = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
AUX = "F,E,H,K,S,R"; AUX_NOK = "F,E,H,S,R"


def p4(out, args, aux):
    if os.path.exists(f"{out}/eval.json"):
        return True
    cmd = [PY, f"{ROOT}/stepin_v5/policy4.py", "--feat", A.feat, "--aux", aux, "--out", out] + args
    with open(f"{out}.log", "w") as fh:
        return subprocess.run(["nice", "-n", "10", "ionice", "-c3"] + cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=ENV).returncode == 0


def tipo(name, cfg, init=INIT, aux=AUX):
    p = dict(BASE, **cfg)
    args = ["--method", "tipo", "--init", init, "--epochs", "15", "--min-epoch", "1"] + \
           sum([[f"--{k.replace('_', '-')}", str(v)] for k, v in p.items()], [])
    ok = p4(f"{A.out}/{name}", args, aux)
    print(json.dumps({"done" if ok else "failed": name, "cfg": p}), flush=True)


def no_k():
    s1 = f"{A.out}/noK_bcd"
    ok = p4(s1, ["--method", "bc", "--dagger", str(BC["dagger"]), "--epochs", str(BC["epochs"]), "--pos-w", str(BC["pos_w"]),
                 "--lr", str(BC["lr"]), "--w-init", "act"], AUX_NOK)
    print(json.dumps({"done" if ok else "failed": "noK_bcd"}), flush=True)
    if ok:
        tipo("noK_tipo_cu1.0", {}, init=f"{s1}/head.pt", aux=AUX_NOK)


J = [lambda: tipo("rep2.0", {"c_rep": 2.0}), lambda: tipo("rep3.0", {"c_rep": 3.0}),
     lambda: tipo("rep2.0_bc0.5", {"c_rep": 2.0, "bc_w": 0.5}), lambda: tipo("rep2.0_xi1.0", {"c_rep": 2.0, "xi": 1.0}),
     lambda: tipo("rep2.0_cben1", {"c_rep": 2.0, "c_ben": 1.0}), no_k]
with ThreadPoolExecutor(A.jobs) as ex:
    list(ex.map(lambda f: f(), J))
print("TIPO TARGET DONE", flush=True)
