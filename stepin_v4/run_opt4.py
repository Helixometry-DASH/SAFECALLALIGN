# Optimisation round (dev / held-out-family selection only): BC -> trajectory DPO -> TIPO with the full model's
# chosen settings, varying (3) the fraud-type input K and (4) held-out-family selection; all with the tuned tau(s0) rule.
import json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT = "/home/girish/Girish/SAFECALLALIGN"; PY = f"{ROOT}/envs/fraudgen/bin/python"
POL = f"{ROOT}/runs/stepin_v4_en/pol_C"; OUT = f"{ROOT}/runs/stepin_v4_en/opt_C"; FEAT = "runs/stepin_v4_en/feat_C"
os.makedirs(OUT, exist_ok=True)
CH = json.load(open(f"{POL}/chosen.json"))
arg = lambda n: json.load(open(f"{POL}/{n}/eval.json"))["args"]
BC, TD, TP = arg(CH["bc_corrective"]), arg(CH["tdpo"]), arg(CH["tipo"])


def run(name, args, aux):
    out = f"{OUT}/{name}"
    if not os.path.exists(f"{out}/eval.json"):
        cmd = [PY, f"{ROOT}/stepin_v4/policy4.py", "--feat", FEAT, "--aux", aux, "--out", out, "--calib-rule", "tuned"] + args
        with open(f"{OUT}/{name}.log", "w") as fh:
            r = subprocess.run(["nice", "-n", "5"] + cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="4"))
        if r.returncode:
            raise SystemExit(f"FAILED {name}")
    print(json.dumps({"done": name}), flush=True)
    return out


def chain(tag, aux, extra):
    s1 = run(f"{tag}_bc", ["--method", "bc", "--dagger", str(BC["dagger"]), "--epochs", str(BC["epochs"]), "--pos-w", str(BC["pos_w"]),
                           "--w-init", BC["w_init"]] + extra, aux)
    s2 = run(f"{tag}_tdpo", ["--method", "tdpo", "--init", f"{s1}/head.pt", "--epochs", str(TD["epochs"]), "--lr", str(TD["lr"]),
                             "--sft-w", str(TD["sft_w"])] + extra, aux)
    return run(f"{tag}_tipo", ["--method", "tipo", "--init", f"{s2}/head.pt", "--epochs", str(TP["epochs"]), "--beta", str(TP["beta"]),
                               "--c-u", str(TP["c_u"]), "--xi", str(TP["xi"])] + extra, aux)


FULL = BC["aux"]; NOK = ",".join(k for k in FULL.split(",") if k != "K")
V = [("tuned", FULL, []),                         # same as the full model, trained/selected with the tuned rule
     ("noK", NOK, []), ("Kdrop", FULL, ["--aux-drop", "0.5"]),
     ("hf", FULL, ["--hold-fam", "5"]), ("hf_noK", NOK, ["--hold-fam", "5"]), ("hf_Kdrop", FULL, ["--hold-fam", "5", "--aux-drop", "0.5"])]
with ThreadPoolExecutor(len(V)) as ex:
    list(ex.map(lambda v: chain(*v), V))
print("OPT DONE", flush=True)
