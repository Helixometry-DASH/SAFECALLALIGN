# Training curves of a TIPO-E2E run, read from its log.jsonl (safe to run while training; re-run any time).
#   envs/fraudgen/bin/python stepin_v5/plot_e2e_train.py runs/stepin_v5_en/e2e/pilot
# -> <run>/figs/train_curves.png (+ .pdf): 6 panels vs update (train, every 5 updates) with Dev checks (epoch 0, 1, 2) marked,
#    and <run>/figs/dev_perception.png: perception accuracy on Dev per epoch (must not drop).
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
run = sys.argv[1] if len(sys.argv) > 1 else "runs/stepin_v5_en/e2e/pilot"
L = [json.loads(l) for l in open(os.path.join(run, "log.jsonl")) if l.strip()]
tr = [r for r in L if "upd" in r and "ep" in r]; dv = [r for r in L if "dev" in r]
st = next((r for r in L if "start" in r), {}); per_ep = (st.get("train_pairs", 0) + st.get("args", {}).get("pairs_per_batch", 16) - 1) // max(1, st.get("args", {}).get("pairs_per_batch", 16))
os.makedirs(os.path.join(run, "figs"), exist_ok=True)
INK, MUTED, GRID = "#1f2328", "#6e7781", "#e6e8eb"
C_TR, C_DEV, C_REF = "#2F6DB5", "#C2571A", "#8a8f98"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
P = [("J_fraud", "Expected reward J (fraud calls) ↑", True), ("P_alarm_benign", "P(alarm) on legitimate calls ↓", True),
     ("perc_loss", "Perception loss (batch) ↓", False), ("KL_per_call", "KL to start policy (per call)", False),
     ("grad_norm", "Gradient norm (before clip at 1)", False), ("mu", "Lagrange multiplier μ", False)]
fig, ax = plt.subplots(2, 3, figsize=(11, 5.6), constrained_layout=True)
for a_, (k, title, has_dev) in zip(ax.flat, P):
    x = [r["upd"] for r in tr if k in r]; y = [r[k] for r in tr if k in r]
    if x:
        a_.plot(x, y, color=C_TR, lw=1.4, marker="o", ms=2.5, label="train batch")
    if has_dev:
        dx = [int(r["dev"].split()[-1]) * per_ep for r in dv if k in r]; dy = [r[k] for r in dv if k in r]
        if dx:
            a_.plot(dx, dy, color=C_DEV, lw=1.8, marker="s", ms=6, label="Dev (100 pairs)")
            a_.axhline(dy[0], color=C_REF, lw=0.9, ls="--", label="Dev at start")
    if k == "P_alarm_benign":
        a_.axhline(st.get("args", {}).get("delta", 0.04), color=MUTED, lw=0.9, ls=":", label="budget δ")
    if k == "grad_norm" and y:
        a_.set_yscale("log")
    for e in range(1, st.get("args", {}).get("epochs", 2) + 1):
        if per_ep and x and max(x) >= e * per_ep * 0.98:
            a_.axvline(e * per_ep, color=GRID, lw=1.2)
    a_.set_title(title, fontsize=9.5, color=INK, loc="left"); a_.set_xlabel("update")
    if not x and not (has_dev and any(k in r for r in dv)):
        a_.text(0.5, 0.5, "no data yet", ha="center", va="center", transform=a_.transAxes, color=MUTED)
    if a_.get_legend_handles_labels()[0]:
        a_.legend(fontsize=7.5, frameon=False)
last = tr[-1] if tr else {}
sub = f", {last.get('min_per_upd')} min/update, GPU mem {last.get('mem_GB')} GB" if tr else ""
fig.suptitle(f"TIPO-E2E {os.path.basename(run)} — {last.get('upd', 0)}/{last.get('of', '?')} updates{sub}",
             fontsize=10.5, color=INK, x=0.01, ha="left")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(run, "figs", f"train_curves.{ext}"), dpi=160)
# perception accuracy on Dev per epoch
fig, a_ = plt.subplots(figsize=(7.2, 3.2), constrained_layout=True)
tasks = [("F", "fraud"), ("E", "evidence"), ("H", "harm stage"), ("K", "fraud type"), ("S", "scenario"), ("R", "requested action")]
cols = ["#2F6DB5", "#C2571A", "#2E8B57", "#8E44AD", "#B8860B", "#5F6B7A"]
for (k, n), c in zip(tasks, cols):
    xs = [int(r["dev"].split()[-1]) for r in dv if "perc_acc" in r and k in r["perc_acc"]]
    ys = [100 * r["perc_acc"][k] for r in dv if "perc_acc" in r and k in r["perc_acc"]]
    if xs:
        a_.plot(xs, ys, color=c, lw=1.8, marker="o", ms=5, label=n)
        a_.annotate(f"{ys[-1]:.1f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, -3), fontsize=7.5, color=INK)
a_.set_xlabel("epoch (0 = start)"); a_.set_ylabel("Dev accuracy (%)"); a_.set_title("Perception accuracy on Dev (should not drop)", fontsize=9.5, loc="left")
if dv:
    a_.set_xticks(sorted({int(r["dev"].split()[-1]) for r in dv})); a_.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.08, 1.0))
else:
    a_.text(0.5, 0.5, "no Dev check yet", ha="center", va="center", transform=a_.transAxes, color=MUTED)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(run, "figs", f"dev_perception.{ext}"), dpi=160)
# the exact numbers behind both figures, so the design can be changed without the log
import csv
TK = ["ep", "upd", "J_fraud", "P_alarm_benign", "perc_loss", "KL_per_call", "grad_norm", "mu", "mem_GB", "min_per_upd", "time"]
with open(os.path.join(run, "figs", "train_curves_data.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(TK); [w.writerow([r.get(k, "") for k in TK]) for r in tr]
DK = ["epoch", "update", "J_fraud", "P_alarm_benign"] + [f"acc_{k}" for k, _ in tasks] + ["time"]
with open(os.path.join(run, "figs", "dev_data.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(DK)
    for r in dv:
        e = int(r["dev"].split()[-1])
        w.writerow([e, e * per_ep, r.get("J_fraud", ""), r.get("P_alarm_benign", "")] +
                   [r.get("perc_acc", {}).get(k, "") for k, _ in tasks] + [r.get("time", "")])
json.dump({"run": run, "updates_per_epoch": per_ep, "args": st.get("args", {}), "train": tr, "dev": dv},
          open(os.path.join(run, "figs", "plot_data.json"), "w"), indent=1)
print("wrote", os.path.join(run, "figs"), "train points", len(tr), "dev points", len(dv))
