# Component ablation of STEP-IN v5 (5 languages), reusing the hyper-parameters chosen for the full model
# (run_policy5.py's chosen.json); nothing is re-tuned per row. CPU only (low priority, 2 threads per run).
# Every row is scored with the SAME threshold rule as the full model (chosen.json calib_rule), and also
# with the conformal rule, so both are on record.
#   python stepin_v5/run_ablation5.py --pol runs/stepin_v5_all5/pol_C --feat runs/stepin_v5_all5/feat_C \
#          --feat-base runs/stepin_v5_all5/feat_base --out runs/stepin_v5_all5/abl_C
import argparse, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT = "/home/girish/Girish/SAFECALLALIGN"
ap = argparse.ArgumentParser()
ap.add_argument("--pol", required=True); ap.add_argument("--feat", required=True)
ap.add_argument("--feat-base", default=""); ap.add_argument("--out", required=True)
ap.add_argument("--aux", default="F,E,H,K,S,R"); ap.add_argument("--w-init", default="act")
ap.add_argument("--jobs", type=int, default=3)
ap.add_argument("--only", default="", help="comma list of row tags (smoke tests)")
ap.add_argument("--tipo-over", default="", help='JSON overriding the chosen TIPO settings, e.g. {"c_u":1.0,"c_rep":1.5,"c_ben":1.0}; the full model is then retrained as row "full"')
ap.add_argument("--extra-args", default="", help="appended to every policy4 call (e.g. --smoke 60)")
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
CH = json.load(open(f"{A.pol}/chosen.json"))
arg = lambda n: json.load(open(f"{A.pol}/{n}/eval.json"))["args"]
B0, BC, TP = arg(CH["bc"]), arg(CH["bc_corrective"]), arg(CH["tipo"])
OVER = json.loads(A.tipo_over) if A.tipo_over else {}
TP = dict(TP, **OVER)
RULE = CH.get("calib_rule", "conformal")
PY = f"{ROOT}/envs/fraudgen/bin/python"
ENV = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
NICE = ["nice", "-n", "10", "ionice", "-c3"]


def p4(out, args, feat, aux, log):
    cmd = [PY, f"{ROOT}/stepin_v5/policy4.py", "--feat", feat, "--aux", aux, "--out", out] + args + A.extra_args.split()
    with open(log, "a") as fh:
        r = subprocess.run(NICE + cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=ENV)
    if r.returncode:
        raise SystemExit(f"FAILED {out}: see {log}")


def run(name, args, feat=None, aux=None, tipo_args=None):
    """Train one stage; then, if the full model uses the tuned rule, re-derive thresholds the same way."""
    out = f"{A.out}/{name}"; feat = feat or A.feat; aux = A.aux if aux is None else aux
    log = f"{A.out}/{name}.log"
    if not os.path.exists(f"{out}/eval.json"):
        p4(out, args, feat, aux, log)
    if RULE == "tuned" and not os.path.exists(f"{out}/eval.tuned.json"):
        ta = tipo_args or globals()["tipo_args"]()
        keep = [x for x in args if x in ("--no-z", "--no-type", "--no-counter")]
        p4(out, ["--method", "tipo", "--retune", "--calib-rule", "tuned"] + ta + keep, feat, aux, log)
    print(json.dumps({"done": name}), flush=True)
    return out


def tipo_args(delta=None, eta=None):
    a = ["--beta", str(TP["beta"]), "--c-u", str(TP["c_u"]), "--xi", str(TP["xi"]), "--delta", str(delta if delta is not None else TP["delta"])]
    a += (["--c-rep", str(TP["c_rep"])] if TP.get("c_rep") is not None else []) + (["--c-ben", str(TP["c_ben"])] if TP.get("c_ben") else [])
    a += ["--min-epoch", str(TP["min_epoch"])] if TP.get("min_epoch") else []
    return a + (["--eta", str(eta)] if eta is not None else [])


def chain(tag, extra=(), feat=None, aux=None, bc="bc"):
    """Stage 2 (BC + corrective, or a variant) -> Stage 3 TIPO, with the full model's settings."""
    ex = list(extra)
    wi = ["--w-init", A.w_init if (aux is None or aux != "") else "zero"]      # no h_t -> no action-head init
    if bc == "sft":
        s1 = run(f"{tag}_s1", ["--method", "sft", "--epochs", str(BC["epochs"])] + ex + wi, feat, aux)
    else:
        src = BC if bc == "bc" else B0
        s1 = run(f"{tag}_s1", ["--method", "bc", "--dagger", str(src["dagger"]), "--epochs", str(src["epochs"]),
                               "--pos-w", str(src["pos_w"]), "--lr", str(src["lr"])] + ex + wi, feat, aux)
    return run(f"{tag}_s2", ["--method", "tipo", "--init", f"{s1}/head.pt", "--epochs", str(TP["epochs"])] + tipo_args() + ex, feat, aux)


full = f"{A.pol}/{CH['tipo']}"; ref = f"{A.pol}/{CH['bc_corrective']}"
J = []
if OVER:                                   # the full model under the overridden TIPO settings, same init / epochs
    J.append(("full", "STEP-IN (Full)", lambda: run("full", ["--method", "tipo", "--init", f"{ref}/head.pt", "--epochs", str(TP["epochs"]),
                                                             "--min-epoch", "1"] + tipo_args())))
if A.feat_base:
    J.append(("noperc", "w/o Perception Learning", lambda: chain("noperc", feat=A.feat_base, aux="")))
J += [("noh", "w/o Perception Features (h_t)", lambda: chain("noh", aux="")),
      ("noz", "w/o Contextual Representation (z_t)", lambda: chain("noz", extra=["--no-z"])),
      ("nostate", "w/o Intervention State", lambda: chain("nostate", extra=["--no-type", "--no-counter"])),
      ("notype", "w/o Intervention Type", lambda: chain("notype", extra=["--no-type"])),
      ("nocounter", "w/o Intervention Counter", lambda: chain("nocounter", extra=["--no-counter"])),
      ("nobc", "w/o Event-Grounded BC", lambda: chain("nobc", bc="sft")),
      ("nocorr", "w/o Corrective Supervision", lambda: chain("nocorr", bc="bc0")),
      ("notipo", "w/o TIPO", lambda: run("notipo_ref", ["--method", "bc", "--dagger", str(BC["dagger"]), "--epochs", str(BC["epochs"]),
                                                      "--pos-w", str(BC["pos_w"]), "--lr", str(BC["lr"]), "--w-init", A.w_init])),
      ("noconstr", "w/o Training Constraint", lambda: run("noconstr", ["--method", "tipo", "--init", f"{ref}/head.pt",
                                                                       "--epochs", str(TP["epochs"])] + tipo_args(eta=0),
                                                          tipo_args=tipo_args(eta=0)))]
J.append(("grpo8", "w/ GRPO (G=8) instead of TIPO",       # sampled group-relative advantages, same init / reward / budget
          lambda: run("grpo8", ["--method", "grpo", "--init", f"{ref}/head.pt", "--epochs", str(TP["epochs"]), "--G", "8",
                                "--min-epoch", "1"] + tipo_args())))
for dl in (0.01, 0.02, 0.06, 0.10):        # alarm-budget sensitivity (full model: TP["delta"])
    J.append((f"budget_{dl}", f"budget {dl}", (lambda dl=dl: run(f"budget_{dl}", ["--method", "tipo", "--init", f"{ref}/head.pt",
                                                                                  "--epochs", str(TP["epochs"])] + tipo_args(delta=dl),
                                                                 tipo_args=tipo_args(delta=dl)))))
if A.only:
    keep = set(A.only.split(",")); J = [j for j in J if j[0] in keep]
with ThreadPoolExecutor(A.jobs) as ex:
    outs = list(ex.map(lambda j: j[2](), J))
ev = "eval.tuned.json" if RULE == "tuned" else "eval.json"
if OVER:
    full = dict(zip([j[0] for j in J], outs))["full"]
rows = [["STEP-IN (Full)", full, "calibrated"]] + \
       [[lab, o, "calibrated"] for (tag, lab, _), o in zip(J, outs) if not tag.startswith("budget") and tag != "full"] + \
       [["w/o Threshold Calibration", full, "uncalibrated"]]
json.dump({"rule": RULE, "eval_file": ev, "rows": rows}, open(f"{A.out}/rows.json", "w"), indent=1)
json.dump({f"{TP['delta']} (ours)": full, **{f"{dl}": f"{A.out}/budget_{dl}" for dl in (0.01, 0.02, 0.06, 0.10)},
           "unconstrained": f"{A.out}/noconstr"}, open(f"{A.out}/budget.json", "w"), indent=1)
print("ABLATION DONE", flush=True)
