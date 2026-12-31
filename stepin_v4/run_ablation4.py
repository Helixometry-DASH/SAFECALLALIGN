# Component ablation + false-alarm-budget sensitivity, reusing the hyper-parameters chosen for the full
# model (run_policy4.py's chosen.json); nothing is re-tuned per row. CPU only.
#   python stepin_v4/run_ablation4.py --pol runs/stepin_v4_en/pol_C --feat runs/stepin_v4_en/feat_C \
#          --feat-base runs/stepin_v4_en/feat_base --out runs/stepin_v4_en/abl_C
import argparse, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT = "/home/girish/Girish/SAFECALLALIGN"
ap = argparse.ArgumentParser()
ap.add_argument("--pol", required=True); ap.add_argument("--feat", required=True)
ap.add_argument("--feat-base", default=""); ap.add_argument("--out", required=True)
ap.add_argument("--aux", default="F,E,H,K"); ap.add_argument("--w-init", default="zero")
ap.add_argument("--jobs", type=int, default=10)
ap.add_argument("--chosen", default="chosen.json"); ap.add_argument("--extra-args", default="", help="appended to every policy4 call")
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
CH = json.load(open(f"{A.pol}/{A.chosen}"))
arg = lambda n: json.load(open(f"{A.pol}/{n}/eval.json"))["args"]
BC, TD, TP = arg(CH["bc_corrective"]), arg(CH["tdpo"]), arg(CH["tipo"])
PY = f"{ROOT}/envs/fraudgen/bin/python"


def run(name, args, feat=None, aux=None):
    out = f"{A.out}/{name}"
    if not os.path.exists(f"{out}/eval.json"):
        cmd = [PY, f"{ROOT}/stepin_v4/policy4.py", "--feat", feat or A.feat, "--aux", A.aux if aux is None else aux, "--out", out] + args + A.extra_args.split()
        with open(f"{A.out}/{name}.log", "w") as fh:
            r = subprocess.run(["nice", "-n", "5"] + cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="4"))
        if r.returncode:
            raise SystemExit(f"FAILED {name}: see {A.out}/{name}.log")
    print(json.dumps({"done": name}), flush=True)
    return out


def chain(tag, extra=(), feat=None, aux=None, bc="bc", skip_tdpo=False, turn_dpo=False, tipo_extra=()):
    """BC (or SFT) -> trajectory DPO (or turn-level DPO, or none) -> TIPO, with the full model's settings."""
    ex = list(extra) + ["--w-init", A.w_init if aux != "" or A.w_init == "zero" else "zero"]
    if bc == "sft":
        s1 = run(f"{tag}_s1", ["--method", "sft", "--epochs", "8"] + ex, feat, aux)
    else:
        s1 = run(f"{tag}_s1", ["--method", "bc", "--dagger", str(BC["dagger"] if bc == "bc" else 0), "--epochs", str(BC["epochs"]),
                               "--pos-w", str(BC["pos_w"])] + ex, feat, aux)
    if skip_tdpo:
        s2 = s1
    elif turn_dpo:
        s2 = run(f"{tag}_s2", ["--method", "stepdpo", "--init", f"{s1}/head.pt", "--epochs", "4", "--lr", "1e-4"] + list(extra), feat, aux)
    else:
        s2 = run(f"{tag}_s2", ["--method", "tdpo", "--init", f"{s1}/head.pt", "--epochs", str(TD["epochs"]), "--lr", str(TD["lr"]),
                               "--sft-w", str(TD["sft_w"])] + list(extra), feat, aux)
    return run(f"{tag}_s3", ["--method", "tipo", "--init", f"{s2}/head.pt", "--epochs", str(TP["epochs"]), "--beta", str(TP["beta"]),
                             "--c-u", str(TP["c_u"]), "--xi", str(TP["xi"])] + list(extra) + list(tipo_extra), feat, aux)


full = f"{A.pol}/{CH['tipo']}"
ref = f"{A.pol}/{CH['tdpo']}"
J = []
if A.feat_base:
    J.append(("w/o Perception Learning", lambda: chain("noperc", feat=A.feat_base, aux="")))
J += [("w/o Perception Features (h_t)", lambda: chain("noh", aux="")),
      ("w/o Contextual Representation (z_t)", lambda: chain("noz", extra=["--no-z"])),
      ("w/o Intervention State", lambda: chain("nostate", extra=["--no-type", "--no-counter"])),
      ("w/o Intervention Type", lambda: chain("notype", extra=["--no-type"])),
      ("w/o Intervention Counter", lambda: chain("nocounter", extra=["--no-counter"])),
      ("w/o Event-Grounded BC", lambda: chain("nobc", bc="sft")),
      ("w/o Corrective Supervision", lambda: chain("nocorr", bc="bc0")),
      ("w/o Trajectory DPO", lambda: chain("notdpo", skip_tdpo=True)),
      ("w/ Turn-Level DPO", lambda: chain("turndpo", turn_dpo=True)),
      ("w/o Training Constraint", lambda: run("noconstr", ["--method", "tipo", "--init", f"{ref}/head.pt", "--epochs", str(TP["epochs"]),
                                                              "--beta", str(TP["beta"]), "--c-u", str(TP["c_u"]), "--xi", str(TP["xi"]), "--eta", "0"]))]
for dl in (0.01, 0.02, 0.05, 0.10):
    J.append((f"budget {dl}", (lambda dl=dl: run(f"budget_{dl}", ["--method", "tipo", "--init", f"{ref}/head.pt", "--epochs", str(TP["epochs"]),
                                                                     "--beta", str(TP["beta"]), "--c-u", str(TP["c_u"]), "--xi", str(TP["xi"]), "--delta", str(dl)]))))
with ThreadPoolExecutor(A.jobs) as ex:
    outs = list(ex.map(lambda j: j[1](), J))
rows = [["STEP-IN (Full)", full, "calibrated"]] + [[lab, o, "calibrated"] for (lab, _), o in zip(J, outs) if not lab.startswith("budget")] + \
       [["w/o TIPO", ref, "calibrated"], ["w/o Threshold Calibration", full, "uncalibrated"]]
json.dump(rows, open(f"{A.out}/rows.json", "w"), indent=1)
json.dump({"4% (ours)": full, **{f"{int(round(dl * 100))}%": f"{A.out}/budget_{dl}" for dl in (0.01, 0.02, 0.05, 0.10)},
           "unconstrained": f"{A.out}/noconstr"}, open(f"{A.out}/budget.json", "w"), indent=1)
print("ABLATION DONE", flush=True)
