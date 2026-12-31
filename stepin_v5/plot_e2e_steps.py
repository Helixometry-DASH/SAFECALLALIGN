# Training-only figures of a TIPO-E2E run from <run>/steps.jsonl (every update) and <run>/log.jsonl (Dev checks).
# Safe while training; re-run any time.   envs/fraudgen/bin/python stepin_v5/plot_e2e_steps.py runs/stepin_v5_en/e2e/pilot
# Writes <run>/figs/: steps_overview.png/.pdf (12 panels), dev_checks.png/.pdf, and the data behind them:
#   steps_flat.csv (one row per update, every logged number), dev_checks.csv, steps_plot_data.json.
import csv, json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
run = sys.argv[1] if len(sys.argv) > 1 else "runs/stepin_v5_en/e2e/pilot"
F = os.path.join(run, "figs"); os.makedirs(F, exist_ok=True)
S = [json.loads(l) for l in open(os.path.join(run, "steps.jsonl"))] if os.path.exists(os.path.join(run, "steps.jsonl")) else []
L = [json.loads(l) for l in open(os.path.join(run, "log.jsonl")) if l.strip()]
DV = [r for r in L if "dev" in r]; st = next((r for r in L if "start" in r), {}); args = st.get("args", {})
TASKS = [("F", "fraud"), ("E", "evidence"), ("H", "harm stage"), ("K", "fraud type"), ("S", "scenario"), ("R", "req. action")]
TC = ["#2F6DB5", "#C2571A", "#2E8B57", "#8E44AD", "#B8860B", "#5F6B7A"]
INK, MUTED, GRID, C1, C2, C3 = "#1f2328", "#6e7781", "#e6e8eb", "#2F6DB5", "#C2571A", "#2E8B57"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})

def ema(y, k=0.9):
    out, m = [], None
    for v in y:
        m = v if m is None else k * m + (1 - k) * v; out.append(m)
    return out

def series(key, sub=None):
    xs, ys = [], []
    for r in S:
        v = r.get(key)
        if sub is not None:
            v = v.get(sub) if isinstance(v, dict) else None
        if v is not None:
            xs.append(r["epoch_frac"]); ys.append(v)
    return xs, ys

def line(ax, key, color, label, sub=None, smooth=True):
    x, y = series(key, sub)
    if not x:
        return
    if smooth and len(y) > 5:
        ax.plot(x, y, color=color, lw=0.6, alpha=0.25)
        ax.plot(x, ema(y), color=color, lw=1.6, label=label)
    else:
        ax.plot(x, y, color=color, lw=1.4, marker="o", ms=2.5, label=label)

def dev_pts(ax, key, color, label="Dev"):
    d = [(float(r["dev"].split()[-1]), r[key]) for r in DV if key in r]
    if d:
        ax.plot([p[0] for p in d], [p[1] for p in d], color=color, lw=1.8, marker="s", ms=5.5, ls="--", label=label)

def fin(ax, title, ylabel=None, log=False):
    ax.set_title(title, fontsize=9, color=INK, loc="left"); ax.set_xlabel("epoch")
    if ylabel: ax.set_ylabel(ylabel)
    if log and ax.lines: ax.set_yscale("log")
    if not ax.lines and not ax.collections:
        ax.text(0.5, 0.5, "no data yet", ha="center", va="center", transform=ax.transAxes, color=MUTED)
    elif ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, frameon=False)

fig, ax = plt.subplots(3, 4, figsize=(15, 9.2), constrained_layout=True); A = ax.flat
a_ = next(A)                                                      # 1 loss terms
for k, c, n in (("loss_total", INK, "total"), ("loss_tipo", C1, "−J (TIPO)"), ("loss_kl", C3, "β·KL"), ("loss_alarm", C2, "μ·P_alarm")):
    line(a_, k, c, n)
x, y = series("perc_loss")
if x:
    a_.plot(x, ema([v * args.get("lam", 1.0) for v in y]), color="#8E44AD", lw=1.6, label="λ·perception")
fin(a_, "Loss terms per update (smoothed)")
a_ = next(A)                                                      # 2 perception loss by task
for (k, n), c in zip(TASKS, TC):
    line(a_, "perc_loss_by_task", c, n, sub=k)
fin(a_, "Perception loss by task ↓")
a_ = next(A)                                                      # 3 reward
line(a_, "J_fraud", C1, "train J (fraud)"); dev_pts(a_, "J_fraud", C2, "Dev J")
fin(a_, "Expected reward J on fraud calls ↑")
a_ = next(A)                                                      # 4 miss
line(a_, "P_miss_fraud", C1, "train"); dev_pts(a_, "P_miss_fraud", C2)
fin(a_, "Expected missed events per fraud call ↓")
a_ = next(A)                                                      # 5 alarms + budget
line(a_, "P_alarm_benign", C1, "train P_alarm"); dev_pts(a_, "P_alarm_benign", C2, "Dev P_alarm")
if S or DV:
    a_.axhline(args.get("delta", 0.04), color=MUTED, lw=1, ls=":", label="budget δ")
fin(a_, "P(any alarm) on legitimate calls ↓")
a_ = next(A)                                                      # 6 mu
line(a_, "mu", C2, "μ", smooth=False); fin(a_, "Lagrange multiplier μ (dual ascent)")
a_ = next(A)                                                      # 7 grad norms by group
for k, c in (("lora", C1), ("perc_heads", C3), ("policy", C2)):
    line(a_, "grad_norm_by_group", c, k.replace("_", " "), sub=k)
fin(a_, "Gradient norm by part (before clip)", log=True)
a_ = next(A)                                                      # 8 RL vs perception gradient on LoRA
for k, c, n in (("g_rl_lora", C1, "RL (TIPO+KL+alarm)"), ("g_perc_lora", "#8E44AD", "perception")):
    line(a_, k, c, n, smooth=False)
fin(a_, "LoRA gradient: RL part vs perception part", log=True)
a_ = next(A)                                                      # 9 cosine
line(a_, "cos_rl_perc", INK, "cosine", smooth=False)
if any("cos_rl_perc" in r for r in S):
    a_.axhline(0, color=MUTED, lw=1)
fin(a_, "Agreement of RL and perception gradients (cos)")
a_ = next(A)                                                      # 10 KL + drift
line(a_, "KL_per_call", C3, "KL to start policy / call"); line(a_, "lora_drift", INK, "‖LoRA − start‖", smooth=False)
fin(a_, "Distance from the starting model", log=True)
a_ = next(A)                                                      # 11 policy behaviour
line(a_, "pnone_quiet_fraud", C2, "P(silent) fraud turns"); line(a_, "pnone_quiet_benign", C1, "P(silent) legit turns")
line(a_, "policy_entropy", MUTED, "entropy")
fin(a_, "Policy at the quiet state (no warning yet)")
a_ = next(A)                                                      # 12 time breakdown
x = [r["epoch_frac"] for r in S]
if x:
    ys = [[r.get(k, 0) for r in S] for k in ("sec_encode", "sec_lattice", "sec_backward")]
    a_.stackplot(x, *ys, colors=[C1, C3, C2], labels=["audio encode", "exact lattice", "backward"], alpha=0.85, edgecolor="white", linewidth=0.3)
fin(a_, "Seconds per update", "s")
last = S[-1] if S else {}
fig.suptitle(f"TIPO-E2E {os.path.basename(run)} — update {last.get('upd', 0)}/{last.get('of', '?')}, "
             f"{last.get('gpu_h', 0):.2f} GPU-h, peak mem {last.get('mem_GB', '?')} GB", fontsize=11, color=INK, x=0.005, ha="left")
for e in ("png", "pdf"):
    fig.savefig(os.path.join(F, f"steps_overview.{e}"), dpi=150)
plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6), constrained_layout=True)   # Dev checks
d = sorted(DV, key=lambda r: float(r["dev"].split()[-1])); ex = [float(r["dev"].split()[-1]) for r in d]
for k, c, n in (("J_fraud", C1, "J (fraud) ↑"),):
    ax[0].plot(ex, [r.get(k) for r in d], color=c, lw=1.8, marker="s", ms=5, label=n)
fin(ax[0], "Dev: expected reward")
ax[1].plot(ex, [r.get("P_miss_fraud") for r in d if "P_miss_fraud" in r] or [None] * len(ex), color=C2, lw=1.8, marker="s", ms=5, label="missed / fraud call ↓")
ax[1].plot(ex, [r.get("P_alarm_benign") for r in d], color=C3, lw=1.8, marker="o", ms=5, label="P_alarm legit ↓")
fin(ax[1], "Dev: misses and false alarms")
for (k, n), c in zip(TASKS, TC):
    ys = [100 * r["perc_acc"][k] for r in d if k in r.get("perc_acc", {})]
    if ys:
        ax[2].plot(ex[:len(ys)], ys, color=c, lw=1.8, marker="o", ms=4.5, label=n)
fin(ax[2], "Dev: perception accuracy (%) — must not drop")
if ax[2].lines:
    ax[2].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
for e in ("png", "pdf"):
    fig.savefig(os.path.join(F, f"dev_checks.{e}"), dpi=150)
plt.close(fig)

# data behind the figures
def flat(r, p=""):
    o = {}
    for k, v in r.items():
        if isinstance(v, dict): o |= flat(v, f"{p}{k}.")
        elif isinstance(v, list): o |= {f"{p}{k}.{i}": x for i, x in enumerate(v)}
        else: o[p + k] = v
    return o
rows = [flat(r) for r in S]; keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("ep", "upd", "epoch_frac"), k))
with open(os.path.join(F, "steps_flat.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
drows = [flat(r) for r in d]; dk = sorted({k for r in drows for k in r})
with open(os.path.join(F, "dev_checks.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, dk); w.writeheader(); w.writerows(drows)
json.dump({"run": run, "args": args, "steps": S, "dev": d}, open(os.path.join(F, "steps_plot_data.json"), "w"))
print("wrote", F, "updates", len(S), "dev checks", len(d))
