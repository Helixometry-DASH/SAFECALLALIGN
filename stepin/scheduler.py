# -*- coding: utf-8 -*-
"""Job queue for the English STEP-IN / GRPO experiments, on GPUs 5 and 6 ONLY.

One job per GPU at a time (keeps the GPU-hour accounting of Exp. 2 clean). The job list
is recomputed every minute from what is on disk, so the queue is restartable and later
jobs (best learning rate, best SFT epoch) are decided from finished results.

    nohup python stepin/scheduler.py > runs/stepin_en/scheduler.log 2>&1 &
"""
import glob, json, os, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
GPUS = ["5"]                              # user 26 Nov 11:30: GPU 5 only; GPU 6 freed
R = "runs/stepin_en"
PY = os.path.join(ROOT, "envs/fraudgen/bin/python")
SEEDS = [0]                               # user: one seed (seed 0, as in the main runs)
LRS = ["5e-5", "1e-4"]                     # user: 2 rates (paper value 5e-5 + one larger)
LR_UPD = 40                               # equal search budget per method (short runs)
METHODS = {                               # Stage-2 optimisers compared in Exp. 1-4
    "tipo": "--method tipo",
    "cgrpo_G4": "--method cgrpo --G 4",
    "cgrpo_G8": "--method cgrpo --G 8",
    "cgrpo_G16": "--method cgrpo --G 16",
    "cgrpo_G32": "--method cgrpo --G 32",
    "grpo": "--method grpo --G 8",
    "drgrpo": "--method drgrpo --G 8",
    "stepdpo": "--method stepdpo",          # Table 1 preference baselines
    "eto": "--method eto",
}
# Fig. 3a: GRPO and Dr. GRPO also swept over G (each reuses its own G=8 learning rate)
EXTRA = {f"{b}_G{g}": (f"--method {b} --G {g}", b) for b in ("grpo", "drgrpo") for g in (4, 16, 32)}
CURVES = {"tipo", "cgrpo_G4", "cgrpo_G8", "cgrpo_G16", "cgrpo_G32", "grpo", "drgrpo"} | set(EXTRA)
MIN_FREE_GB = 15


def say(*x):
    print(time.strftime("[%m-%d %H:%M:%S]"), *x, flush=True)


def log_done(d):
    f = os.path.join(d, "log.jsonl")
    if not os.path.exists(f):
        return False
    return any('"done": true' in l for l in open(f))


def final_dev(d):
    f = os.path.join(d, "log.jsonl")
    for l in open(f):
        r = json.loads(l)
        if r.get("final"):
            return r
    return None


def best_sft_ep(s):
    best = None
    for e in (1, 2):
        f = f"{R}/sft_s{s}/ep{e}/eval.json"
        if not os.path.exists(f):
            return None
        v = json.load(open(f))["devsel_reward_per_call"]
        if best is None or v > best[1]:
            best = (e, v)
    return best[0]


def best_lr(m):
    rs = []
    for lr in LRS:
        d = f"{R}/lr/{m}_lr{lr}"
        if not log_done(d):
            return None
        r = final_dev(d)
        rs.append(((r["TIR"], r["EPR"]), lr))
    return max(rs)[1]


def jobs():
    """(name, command, done?) in priority order; only jobs whose inputs exist are listed."""
    J = []
    def add(name, cmd, done):
        J.append((name, cmd, done))
    for s in SEEDS:
        d = f"{R}/sft_s{s}"
        add(f"sft_s{s}", f"stepin/train.py --method sft --seed {s} --out {d}", log_done(d))
    for s in SEEDS:
        if not log_done(f"{R}/sft_s{s}"):
            continue
        for e in (1, 2):
            run = f"{R}/sft_s{s}/ep{e}"
            add(f"eval_sft_s{s}_ep{e}", f"stepin/evaluate.py --run {run}", os.path.exists(f"{run}/eval.json"))
        e = best_sft_ep(s)
        if e:
            init = f"{R}/sft_s{s}/ep{e}"
            add(f"ref_s{s}", f"stepin/train.py --method ref --init {init} --out {R}/ref_s{s}",
                os.path.exists(f"{init}/ref_logp_train.pt"))
    def init_of(s):
        e = best_sft_ep(s)
        return f"{R}/sft_s{s}/ep{e}" if e and os.path.exists(f"{R}/sft_s{s}/ep{e}/ref_logp_train.pt") else None
    i0 = init_of(0)
    # first English model (etpa_final_v1) scored with the STEP-IN protocol: only its 100
    # calibration calls need the GPU (~30 min); its test outputs already exist
    ev1 = f"{R}/etpa_v1/eval.json"
    add("etpa_v1_calib", "stepin/eval_etpa_v1.py --run-calib",
        os.path.exists(ev1) and "test_calibrated" in json.load(open(ev1)))
    # evaluations of finished full runs first (short), then the runs themselves
    for s in SEEDS:
        init = init_of(s)
        if not init:
            continue
        for m in list(METHODS) + list(EXTRA):
            d = f"{R}/{m}_s{s}"
            if log_done(d):
                add(f"eval_{m}_s{s}", f"stepin/evaluate.py --run {d}/ep2 --init {init}",
                    os.path.exists(f"{d}/ep2/eval.json"))
    # complete STEP-IN = stage 3 from the TIPO checkpoint (KL / response-DPO reference = SFT)
    if i0:
        add("refresp_s0", f"stepin/train.py --method refresp --init {i0} --out {R}/refresp_s0",
            os.path.exists(f"{i0}/resp_ref.pt"))
        t = f"{R}/tipo_s0"
        lr = best_lr("tipo")
        if lr and log_done(t) and os.path.exists(f"{i0}/resp_ref.pt"):
            mus = [json.loads(l).get("mu") for l in open(f"{t}/log.jsonl")]
            mu = [m for m in mus if m is not None][-1]
            chain = f"{i0},{t}/ep2"
            d = f"{R}/stepin3_s0"
            if log_done(d):
                add("eval_stepin3_s0", f"stepin/evaluate.py --run {d}/ep2 --init {chain}",
                    os.path.exists(f"{d}/ep2/eval.json"))
            add("stepin3_s0", f"stepin/train.py --method stepin3 --seed 0 --lr {lr} --mu0 {mu} "
                f"--init {chain} --ref-dir {i0} --out {d}", log_done(d))
    if i0:
        for m, args in METHODS.items():
            for lr in LRS:
                d = f"{R}/lr/{m}_lr{lr}"
                add(f"lr_{m}_{lr}", f"stepin/train.py {args} --seed 0 --lr {lr} --init {i0} --max-updates {LR_UPD} "
                    f"--no-save --final-dev-eval --out {d}", log_done(d))
    for s in SEEDS:
        init = init_of(s)
        if not init:
            continue
        for m, (args, base) in list({k: (v, k) for k, v in METHODS.items()}.items()) + list(EXTRA.items()):
            lr = best_lr(base)
            if not lr:
                continue
            d = f"{R}/{m}_s{s}"
            curve = " --eval-every 10 --eval-dev-pairs 100" if (s == 0 and m in CURVES) else ""
            add(f"{m}_s{s}", f"stepin/train.py {args} --seed {s} --lr {lr} --init {init}{curve} --out {d}",
                log_done(d))
    # SFT + traj. DPO + GRPO: GRPO (best GRPO lr) from the ETO checkpoint, pi_ref = ETO
    for s in SEEDS:
        init = init_of(s)
        e = f"{R}/eto_s{s}/ep2"
        if not init or not log_done(f"{R}/eto_s{s}"):
            continue
        chain = f"{init},{e}"
        add(f"ref_eto_s{s}", f"stepin/train.py --method ref --init {chain} --out {R}/ref_eto_s{s}",
            os.path.exists(f"{e}/ref_logp_train.pt"))
        lr = best_lr("grpo")
        if lr and os.path.exists(f"{e}/ref_logp_train.pt"):
            d = f"{R}/eto_grpo_s{s}"
            if log_done(d):
                add(f"eval_eto_grpo_s{s}", f"stepin/evaluate.py --run {d}/ep2 --init {chain}",
                    os.path.exists(f"{d}/ep2/eval.json"))
            add(f"eto_grpo_s{s}", f"stepin/train.py --method grpo --G 8 --seed {s} --lr {lr} --init {chain} --out {d}",
                log_done(d))
    if i0:
        out = "results/stepin_en/grad_study_sft_s0.json"
        add("grad_study_s0", f"stepin/grad_study.py --ckpt {i0} --out {out}", os.path.exists(out))
    return J


def running():
    """name -> gpu for live jobs started by this scheduler or by hand (matched on --out/--run)."""
    live = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
            env = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
        except OSError:
            continue
        cmd = [c.decode(errors="ignore") for c in cmd if c]
        if len(cmd) < 2 or not any(x.startswith("stepin/") and x.endswith(".py") and x != "stepin/scheduler.py" for x in cmd):
            continue
        gpu = next((e.decode().split("=", 1)[1] for e in env if e.startswith(b"CUDA_VISIBLE_DEVICES=")), "?")
        live[" ".join(cmd[1:])] = gpu
    return live


def main():
    os.makedirs(f"{R}/jobs", exist_ok=True)
    os.makedirs("results/stepin_en", exist_ok=True)
    seen_done = None
    while True:
        done_now = {n for n, c, d in jobs() if d}
        if seen_done is not None and done_now - seen_done:
            # snapshot small result files + redraw figures + re-export plotted points (CPU)
            subprocess.Popen([PY, "stepin/plots.py"], stdout=open(f"{R}/plots.log", "a"),
                             stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
            say(f"finished: {sorted(done_now - seen_done)} -> snapshot + figures")
        seen_done = done_now
        live = running()
        busy = {g for v in live.values() for g in v.split(",")}
        todo = [(n, c) for n, c, d in jobs() if not d]
        todo = [(n, c) for n, c in todo if not any(c in cmd for cmd in live)]
        if not todo and not live:
            say("all jobs done"); return
        free_gb = shutil.disk_usage(ROOT).free / 1e9
        for g in GPUS:
            if g in busy or not todo:
                continue
            if free_gb < MIN_FREE_GB:
                say(f"disk {free_gb:.0f} GB free < {MIN_FREE_GB}: not launching"); break
            n, c = todo.pop(0)
            logf = f"{R}/jobs/{n}.log"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            subprocess.Popen([PY] + c.split(), stdout=open(logf, "a"), stderr=subprocess.STDOUT,
                             env=env, cwd=ROOT, start_new_session=True)
            say(f"GPU {g}: {n}  ({c})")
            busy.add(g)
        time.sleep(60)


if __name__ == "__main__":
    main()
