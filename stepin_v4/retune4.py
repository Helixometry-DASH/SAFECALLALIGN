# Re-derive thresholds for saved policy heads (no training): python stepin_v4/retune4.py RUN_DIR [RUN_DIR ...] [--rule tuned|conformal]
# Rebuilds each run's own command line from its eval.json args, adds --retune --calib-rule RULE; writes eval.tuned.json + decisions_*.tuned.jsonl.
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
ROOT = "/home/girish/Girish/SAFECALLALIGN"; PY = f"{ROOT}/envs/fraudgen/bin/python"
args = sys.argv[1:]; rule = "tuned"; jobs = 8
if "--rule" in args:
    i = args.index("--rule"); rule = args[i + 1]; del args[i:i + 2]
if "--jobs" in args:
    i = args.index("--jobs"); jobs = int(args[i + 1]); del args[i:i + 2]
SKIP = {"retune", "tradeoff", "calib_rule", "smoke"}


def cmd_of(run):
    A = json.load(open(f"{run}/eval.json"))["args"]
    c = [PY, f"{ROOT}/stepin_v4/policy4.py"]
    for k, v in A.items():
        if k in SKIP:
            continue
        f = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            c += [f] if v else []
        else:
            c += [f, str(v)]
    return c + ["--retune", "--calib-rule", rule]


def one(run):
    if os.path.exists(f"{run}/eval.tuned.json") and rule == "tuned":
        return run, "skip"
    with open(f"{run}/retune.log", "w") as fh:
        r = subprocess.run(["nice", "-n", "5"] + cmd_of(run), cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="2"))
    return run, "ok" if r.returncode == 0 else "FAILED"


with ThreadPoolExecutor(jobs) as ex:
    for run, st in ex.map(one, args):
        print(st, run, flush=True)
