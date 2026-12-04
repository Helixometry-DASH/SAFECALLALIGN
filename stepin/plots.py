# -*- coding: utf-8 -*-
"""Figures for the TIPO vs GRPO comparison (English, seen test; seed 0).

  fig_exp1_group_size     TIR / NID / BCFAR / EPR vs G for constrained GRPO, TIPO as the
                          exact reference (line + 95% CI band); GRPO, Dr. GRPO at G = 8
  fig_exp2_compute        Dev-select TIR and EPR vs TRAINING GPU-hours (eval time excluded)
  fig_exp3_gradients      gradient cosine / relative error / variance vs G (TIPO = exact)
  fig_exp4_zero_adv       share of zero-advantage groups vs G, fraud vs benign calls
  fig_train_dynamics      benign alarm probability and the multiplier mu vs update
  fig_time_breakdown      seconds per update: LLM forward / objective (lattice or sampling) / backward

Colour does one job: TIPO = orange; constrained GRPO = one blue ramp, light -> dark with G
(ordinal, validated); unconstrained GRPO / Dr. GRPO = neutral greys with distinct line
styles and markers (secondary encoding), always direct-labelled.

    python stepin/plots.py                 # real results -> results/stepin_en/figures/
    python stepin/plots.py --demo OUT_DIR  # synthetic numbers, layout check only
"""
import argparse, glob, json, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs/stepin_en")
RAW = os.path.join(ROOT, "results/stepin_en/raw")      # snapshot of every small result file
R = RAW if os.path.isdir(RAW) else RUNS
DATA_DIR = os.path.join(ROOT, "results/stepin_en/figure_data")
SNAP_FILES = ("eval.json", "log.jsonl", "meta.json", "decisions_test.jsonl", "logp_calib.pt",
              "logp_devsel.pt", "logp_test.pt")


def snapshot():
    """Copy every run's small result files runs/stepin_en/** -> results/stepin_en/raw/**
    (no weights). Figures are drawn from the snapshot, so they can be redrawn or edited
    later without any run being repeated, even if runs/ is cleaned up."""
    import shutil
    n = 0
    for root, _, files in os.walk(RUNS):
        rel = os.path.relpath(root, RUNS)
        if rel.startswith(("_aborted", "smoke", "jobs")) or "/upd" in rel or "/adapter" in rel:
            continue
        for f in files:
            if f in SNAP_FILES or (f.startswith("eval") and f.endswith(".json")):
                src = os.path.join(root, f); dst = os.path.join(RAW, rel, f)
                if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(src, dst); n += 1
    for f in glob.glob(os.path.join(ROOT, "results/stepin_en/*.json")):
        pass                                      # grad_study / bench already live in results/
    print(f"snapshot: {n} files updated in {RAW}")
GS = [4, 8, 16, 32]
TIPO = "#eb6834"
RAMP = {4: "#86b6ef", 8: "#3987e5", 16: "#1c5cab", 32: "#0d366b"}
GREY = {"grpo": ("#5f5e5a", "--", "s", "GRPO"), "drgrpo": ("#8a8984", ":", "D", "Dr. GRPO")}
INK, MUTED, GRID = "#1f1f1d", "#6b6a64", "#e6e5e0"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "lines.markersize": 6, "savefig.dpi": 220, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
METRIC = {"TIR": "TIR ↑", "NID": "NID ↓", "BCFAR": "BCFAR ↓", "EPR": "EPR ↑"}


# ------------------------------------------------------------------ loading
def read_log(d):
    f = os.path.join(d, "log.jsonl")
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else []


def test_eval(d):
    f = os.path.join(d, "ep2", "eval.json")
    if not os.path.exists(f):
        return None
    e = json.load(open(f))["test_calibrated"]
    return e


def load_real():
    D = {"test": {}, "curve": {}, "train": {}, "grad": None}
    names = ["tipo"] + [f"cgrpo_G{g}" for g in GS] + ["grpo", "drgrpo"]
    for n in names:
        d = os.path.join(R, f"{n}_s0")
        D["test"][n] = test_eval(d)
        lg = read_log(d)
        D["train"][n] = [r for r in lg if "upd" in r and "sec" in r]
        D["curve"][n] = [r for r in lg if "eval_upd" in r and not r.get("final")]
    g = os.path.join(ROOT, "results/stepin_en/grad_study_sft_s0.json")
    D["grad"] = json.load(open(g)) if os.path.exists(g) else None
    return D


def load_demo():
    """Synthetic numbers with the real files' shapes - for checking the layout only."""
    rng = np.random.default_rng(0)
    D = {"test": {}, "curve": {}, "train": {}, "grad": None}
    def ev(t):
        return {"TIR": t, "NID": 1 - t * 0.8, "BCFAR": 0.05 + rng.normal(0, .005), "EPR": t - 0.4,
                "ci95": {"TIR": [t - .03, t + .03], "NID": [.4, .5], "BCFAR": [.03, .07]}}
    D["test"]["tipo"] = ev(0.62)
    for g in GS:
        D["test"][f"cgrpo_G{g}"] = ev(0.5 + 0.03 * math.log2(g))
    D["test"]["grpo"], D["test"]["drgrpo"] = ev(0.48), ev(0.52)
    for n, top in [("tipo", .62)] + [(f"cgrpo_G{g}", .5 + .03 * math.log2(g)) for g in GS]:
        D["curve"][n] = [{"eval_upd": u, "train_gpu_h": u * 0.025 * (1.03 if n != "tipo" else 1),
                          "TIR": top * (1 - math.exp(-u / 35)) + rng.normal(0, .01), "EPR": -1 + (top + .4) * (1 - math.exp(-u / 35))}
                         for u in range(0, 121, 10)]
    for n in ["tipo"] + [f"cgrpo_G{g}" for g in GS] + ["grpo", "drgrpo"]:
        g = int(n.split("G")[1]) if "G" in n else 8
        D["train"][n] = [{"upd": u, "PA_batch": max(.01, .5 * math.exp(-u / 30) + rng.normal(0, .02 + .1 / g)),
                          "mu": min(3, u * .02), "t_fwd": 40, "t_obj": .05 if n == "tipo" else .02 * g, "t_bwd": 45,
                          "zero_adv_fraud": .02 / g, "zero_adv_benign": min(1, .9 * (1 - .05) ** g)} for u in range(1, 121)]
    D["grad"] = {"results": {f"{k}_G{g}": {
        "logit_space": {"cosine_mean_lo_hi": [1 - .5 / g, 1 - .8 / g, 1 - .2 / g], "rel_error_mean_lo_hi": [1.6 / math.sqrt(g)] * 3, "rel_variance": 2.5 / g},
        "param_space_sketch": {"cosine_mean_lo_hi": [1 - .6 / g, 1 - .9 / g, 1 - .3 / g], "rel_error_mean_lo_hi": [1.8 / math.sqrt(g)] * 3, "rel_variance": 3 / g},
        "zero_advantage_share": (.01 / g) if k == "J" else (.95 ** g)} for k in ("J", "A") for g in GS}}
    return D


# ------------------------------------------------------------------ figures
def export_points(fig, name):
    """Every plotted line / error bar / bar / band of `fig` -> figure_data/<name>.csv
    (tidy: panel, panel_title, series, kind, x, y, y_lo, y_hi, x_label, y_label)."""
    import csv
    from matplotlib.container import BarContainer, ErrorbarContainer
    rows = []
    for pi, ax in enumerate(fig.axes):
        title, xl, yl = ax.get_title(loc="left") or ax.get_title(), ax.get_xlabel(), ax.get_ylabel()
        ticks = {round(t, 6): lab.get_text() for t, lab in zip(ax.get_xticks(), ax.get_xticklabels())}
        yticks = {round(t, 6): lab.get_text() for t, lab in zip(ax.get_yticks(), ax.get_yticklabels())}
        eb_lines = set()
        for c in ax.containers:
            if isinstance(c, ErrorbarContainer):
                dl = c.lines[0]; eb_lines.add(id(dl))
                xs, ys = dl.get_xdata(), dl.get_ydata()
                segs = c.lines[2][0].get_segments() if c.lines[2] else []
                for j, (x, y) in enumerate(zip(xs, ys)):
                    lo = hi = ""
                    if j < len(segs):
                        lo, hi = float(min(segs[j][:, 1])), float(max(segs[j][:, 1]))
                    rows.append([pi, title, c.get_label(), "errorbar", float(x), float(y), lo, hi, xl, yl])
            elif isinstance(c, BarContainer):
                for p_ in c.patches:
                    if getattr(c, "orientation", "vertical") == "horizontal":
                        yc = round(p_.get_y() + p_.get_height() / 2, 6)
                        rows.append([pi, title, c.get_label(), "barh", yticks.get(yc, yc), p_.get_width(), p_.get_x(), p_.get_x() + p_.get_width(), xl, yl])
                    else:
                        xc = round(p_.get_x() + p_.get_width() / 2, 6)
                        rows.append([pi, title, c.get_label(), "bar", ticks.get(xc, xc), p_.get_height(), "", "", xl, yl])
        for ln in ax.get_lines():
            if id(ln) in eb_lines or ln.get_label().startswith("_"):
                continue
            xs, ys = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
            kind = "hline" if len(set(np.round(ys, 12))) == 1 and len(ys) == 2 and xs[0] == 0 and xs[-1] == 1 else "line"
            if kind == "hline":
                rows.append([pi, title, ln.get_label(), "hline", "", float(ys[0]), "", "", xl, yl]); continue
            for x, y in zip(xs, ys):
                rows.append([pi, title, ln.get_label(), "line", float(x), float(y), "", "", xl, yl])
        for p_ in ax.patches:                           # axhspan CI bands
            lab = p_.get_label()
            if lab and not lab.startswith("_") and "CI" in lab:
                ext = p_.get_path().transformed(p_.get_patch_transform()).get_extents() if hasattr(p_, "get_patch_transform") else None
                lo, hi = (ext.y0, ext.y1) if ext is not None else ("", "")
                rows.append([pi, title, lab, "band", "", "", float(lo), float(hi), xl, yl])
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, f"{name}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["panel", "panel_title", "series", "kind", "x", "y", "y_lo", "y_hi", "x_label", "y_label"])
        w.writerows(rows)
    return len(rows)


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    if out.startswith(os.path.join(ROOT, "results")):
        export_points(fig, name)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".png"))


def fig_exp1(D, out):
    keys = ["TIR", "NID", "BCFAR", "EPR"]
    fig, axs = plt.subplots(1, 4, figsize=(10.5, 2.6))
    for ax, k in zip(axs, keys):
        xs, ys, lo, hi = [], [], [], []
        for g in GS:
            e = D["test"].get(f"cgrpo_G{g}")
            if e is None:
                continue
            xs.append(g); ys.append(e[k])
            ci = (e.get("ci95") or {}).get(k)
            lo.append(max(0, e[k] - ci[0]) if ci else 0); hi.append(max(0, ci[1] - e[k]) if ci else 0)
        if xs:
            ax.plot(xs, ys, color=RAMP[16], zorder=2, label="constrained GRPO")
            for x, y, l, h in zip(xs, ys, lo, hi):
                ax.errorbar([x], [y], yerr=[[l], [h]], fmt="o", color=RAMP[x], ms=7, label=f"constrained GRPO G={x} (95% CI)",
                            mec="white", mew=1.5, capsize=0, elinewidth=1.5, zorder=3)
        t = D["test"].get("tipo")
        if t:
            ax.axhline(t[k], color=TIPO, lw=2, zorder=1, label="TIPO")
            ci = (t.get("ci95") or {}).get(k)
            if ci:
                ax.axhspan(ci[0], ci[1], color=TIPO, alpha=0.12, lw=0, zorder=0, label="TIPO 95% CI")
        for n, (c, ls, mk, lab) in GREY.items():
            e = D["test"].get(n)
            if e:
                ax.plot([8], [e[k]], marker=mk, color=c, ls="none", ms=6, mec="white", mew=1, zorder=3, label=f"{lab} G=8")
        ax.set_xscale("log", base=2); ax.set_xticks(GS); ax.set_xticklabels([str(g) for g in GS])
        ax.set_title(METRIC[k], loc="left"); ax.set_xlabel("group size G")
    # one legend for the figure
    h = [plt.Line2D([], [], color=TIPO, lw=2, label="TIPO (exact, 95% CI band)"),
         plt.Line2D([], [], color=RAMP[16], marker="o", label="constrained GRPO (G)")] + \
        [plt.Line2D([], [], color=c, marker=mk, ls="none", label=f"{lab} (G=8)") for c, ls, mk, lab in GREY.values()]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Exp. 1 - Stage-2 optimiser vs group size (English seen test, calibrated to 5% BCFAR)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, out, "fig_exp1_group_size")


def fig_exp2(D, out):
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0))
    for ax, k in zip(axs, ["TIR", "EPR"]):
        for g in GS:
            c = D["curve"].get(f"cgrpo_G{g}") or []
            if c:
                ax.plot([r["train_gpu_h"] for r in c], [r[k] for r in c], color=RAMP[g], lw=1.6, label=f"constrained GRPO G={g}")
                ax.annotate(f"G={g}", (c[-1]["train_gpu_h"], c[-1][k]), xytext=(4, 0),
                            textcoords="offset points", fontsize=7.5, color=MUTED, va="center")
        c = D["curve"].get("tipo") or []
        if c:
            ax.plot([r["train_gpu_h"] for r in c], [r[k] for r in c], color=TIPO, lw=2.4, label="TIPO")
            ax.annotate("TIPO", (c[-1]["train_gpu_h"], c[-1][k]), xytext=(4, 0),
                        textcoords="offset points", fontsize=8, color=INK, va="center", weight="bold")
        ax.set_xlabel("training compute (GPU-hours; forward + objective + backward)")
        ax.set_title(f"Dev-select {METRIC[k]}", loc="left")
        ax.margins(x=0.12)
    fig.suptitle("Exp. 2 - protection at equal training compute", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, "fig_exp2_compute")


def fig_exp3(D, out):
    G = D.get("grad")
    if not G:
        return
    res = G["results"]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 2.8))
    spaces = [("logit_space", "logit space", "-"), ("param_space_sketch", "parameter space", "--")]
    for kind, lab_k in (("J", "fraud: ∇J"), ("A", "benign: ∇P_alarm")):
        col = RAMP[32] if kind == "J" else RAMP[8]
        for sp, lab_s, ls in spaces:
            xs = [g for g in GS if f"{kind}_G{g}" in res]
            cos = [res[f"{kind}_G{g}"][sp]["cosine_mean_lo_hi"][0] for g in xs]
            err = [res[f"{kind}_G{g}"][sp]["rel_error_mean_lo_hi"][0] for g in xs]
            var = [res[f"{kind}_G{g}"][sp]["rel_variance"] for g in xs]
            lab = f"{lab_k}, {lab_s}"
            axs[0].plot(xs, cos, color=col, ls=ls, marker="o", label=lab, mec="white", mew=1)
            axs[1].plot(xs, err, color=col, ls=ls, marker="o", mec="white", mew=1, label=lab)
            axs[2].plot(xs, var, color=col, ls=ls, marker="o", mec="white", mew=1, label=lab)
    axs[0].axhline(1.0, color=TIPO, lw=2, label="TIPO (exact)"); axs[0].text(GS[0], 1.0, " TIPO = exact (cos 1)", color=INK, fontsize=7.5, va="bottom")
    axs[1].axhline(0.0, color=TIPO, lw=2, label="TIPO (exact)"); axs[1].text(GS[0], 0.0, " TIPO = 0", color=INK, fontsize=7.5, va="bottom")
    # 1/G reference slope on the variance panel
    v0 = axs[2].get_lines()[0].get_ydata()[0] if axs[2].get_lines() else 1
    axs[2].plot(GS, [v0 * GS[0] / g for g in GS], color=MUTED, lw=1, ls=(0, (1, 2)))
    axs[2].text(GS[-1], v0 * GS[0] / GS[-1], " ∝ 1/G", color=MUTED, fontsize=7.5, va="center")
    for ax, t in zip(axs, ["cosine to exact gradient ↑", "relative error ↓", "relative variance ↓ (log)"]):
        ax.set_xscale("log", base=2); ax.set_xticks(GS); ax.set_xticklabels([str(g) for g in GS])
        ax.set_xlabel("group size G"); ax.set_title(t, loc="left")
    axs[2].set_yscale("log")
    _h, _l = axs[0].get_legend_handles_labels()
    _k = [(h, l) for h, l in zip(_h, _l) if not l.startswith("TIPO")]
    fig.legend([h for h, _ in _k], [l for _, l in _k], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Exp. 3 - sampled GRPO gradient vs TIPO's exact gradient (one checkpoint, one fixed batch)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    save(fig, out, "fig_exp3_gradients")


def fig_exp4(D, out):
    G = D.get("grad")
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.8), sharey=True)
    for ax, (kind, key, title) in zip(axs, [("J", "zero_adv_fraud", "fraud calls (all G returns equal)"),
                                           ("A", "zero_adv_benign", "benign calls (all G alarm outcomes equal)")]):
        x = np.arange(len(GS)); w = 0.36
        fixed = [G["results"][f"{kind}_G{g}"]["zero_advantage_share"] if G and f"{kind}_G{g}" in G["results"] else np.nan for g in GS]
        during = []
        for g in GS:
            tr = D["train"].get(f"cgrpo_G{g}") or []
            during.append(np.mean([r[key] for r in tr if key in r]) if tr else np.nan)
        b1 = ax.bar(x - w / 2 - 0.01, fixed, w, label="fixed SFT checkpoint", color=[RAMP[g] for g in GS], edgecolor="white", linewidth=2)
        b2 = ax.bar(x + w / 2 + 0.01, during, w, label="mean over training updates", color=[RAMP[g] for g in GS], edgecolor="white", linewidth=2,
                    hatch="////", alpha=0.75)
        for bars in (b1, b2):
            for r in bars:
                v = r.get_height()
                if not np.isnan(v):
                    ax.text(r.get_x() + r.get_width() / 2, v, f"{v:.0%}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks(x); ax.set_xticklabels([f"G={g}" for g in GS]); ax.set_title(title, loc="left")
        ax.axhline(0, color=TIPO, lw=2)
        ax.text(len(GS) - 0.5, 0.0, "TIPO: no sampling, 0%", color=INK, fontsize=7.5, ha="right", va="bottom")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axs[0].set_ylabel("zero-advantage groups")
    h = [matplotlib.patches.Patch(facecolor=RAMP[16], label="fixed SFT checkpoint"),
         matplotlib.patches.Patch(facecolor=RAMP[16], hatch="////", alpha=.75, label="mean over training updates")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Exp. 4 - groups that give GRPO no gradient (constrained GRPO)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    save(fig, out, "fig_exp4_zero_adv")


def fig_dynamics(D, out):
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.8))
    def smooth(v, k=9):
        v = np.asarray(v, float)
        return np.convolve(np.pad(v, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    series = [(f"cgrpo_G{g}", RAMP[g], f"cGRPO G={g}", 1.4) for g in GS] + [("tipo", TIPO, "TIPO", 2.4)]
    for n, col, lab, lw in series:
        tr = D["train"].get(n) or []
        if not tr:
            continue
        u = [r["upd"] for r in tr]
        axs[0].plot(u, smooth([r["PA_batch"] for r in tr]), color=col, lw=lw, label=lab)
        axs[1].plot(u, [r["mu"] for r in tr], color=col, lw=lw, label=lab)
        for ax, y in ((axs[0], smooth([r["PA_batch"] for r in tr])[-1]), (axs[1], tr[-1]["mu"])):
            ax.annotate(lab, (u[-1], y), xytext=(4, 0), textcoords="offset points", fontsize=7.5,
                        color=INK if n == "tipo" else MUTED, va="center")
    axs[0].axhline(0.04, color=MUTED, lw=1, ls="--"); axs[0].text(2, 0.04, "budget δ = 0.04", fontsize=7.5, color=MUTED, va="bottom")
    axs[0].set_title("benign-call alarm probability (batch, smoothed) ↓", loc="left")
    axs[1].set_title("Lagrange multiplier μ", loc="left")
    for ax in axs:
        ax.set_xlabel("optimiser update"); ax.margins(x=0.15)
    fig.suptitle("False-alarm constraint during training", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, out, "fig_train_dynamics")


def fig_time(D, out):
    names = [("tipo", "TIPO")] + [(f"cgrpo_G{g}", f"cGRPO G={g}") for g in GS] + [("grpo", "GRPO"), ("drgrpo", "Dr. GRPO")]
    rows = []
    for n, lab in names:
        tr = D["train"].get(n) or []
        if tr:
            rows.append((lab, *[np.mean([r[k] for r in tr]) for k in ("t_fwd", "t_obj", "t_bwd")]))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 0.9))
    y = np.arange(len(rows))[::-1]
    parts = [("LLM forward", "#9ec5f4"), ("objective (lattice / sampling)", TIPO), ("backward", "#1c5cab")]
    left = np.zeros(len(rows))
    for j, (lab, col) in enumerate(parts):
        v = np.array([r[1 + j] for r in rows])
        ax.barh(y, v, left=left, color=col, edgecolor="white", linewidth=2, height=0.62, label=lab)
        left += v
    for yy, r, tot in zip(y, rows, left):
        ax.text(tot, yy, f"  {tot:.0f} s  (objective {r[2]:.2f} s)", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("seconds per update (32 calls, one GPU)"); ax.margins(x=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    save(fig, out, "fig_time_breakdown")


def table_md(D, out):
    keys = ["B_F1", "A_F1", "BCFAR", "TIR", "FCMR", "PHIR", "NID", "PIR", "EPR"]
    names = [("tipo", "TIPO (exact)")] + [(f"cgrpo_G{g}", f"constrained GRPO, G={g}") for g in GS] + [("grpo", "GRPO, G=8"), ("drgrpo", "Dr. GRPO, G=8")]
    lines = ["| Method | " + " | ".join(keys) + " | train GPU-h |", "|---" * (len(keys) + 2) + "|"]
    for n, lab in names:
        e = D["test"].get(n)
        tr = D["train"].get(n) or []
        gh = tr[-1]["gpu_h"] if tr and "gpu_h" in tr[-1] else None
        if e:
            lines.append(f"| {lab} | " + " | ".join(f"{e[k]:.3f}" for k in keys) + f" | {gh:.2f} |" if gh else " | - |")
    open(os.path.join(out, "table_exp1.md"), "w").write("\n".join(lines) + "\n")



# ====================================================================== paper figures
BEST_LABEL = {"sft": "SFT", "grpo_best": "best GRPO", "dpo_best": "best DPO",
              "tipo": "STEP-IN-TIPO", "stepin3": "STEP-IN"}
FAM = {"cgrpo": ("constrained GRPO", RAMP[16], "-", "o"), "grpo": ("GRPO", "#5f5e5a", "--", "s"),
       "drgrpo": ("Dr. GRPO", "#8a8984", ":", "D")}


def run_eval(name):
    """eval.json of a full run (ep2), or of the chosen SFT epoch."""
    if name == "sft":
        best, bv = None, None
        for e in (1, 2):
            f = os.path.join(R, "sft_s0", f"ep{e}", "eval.json")
            if os.path.exists(f):
                v = json.load(open(f))
                if bv is None or v["devsel_reward_per_call"] > bv["devsel_reward_per_call"]:
                    best, bv = f, v
        return bv
    f = os.path.join(R, f"{name}_s0", "ep2", "eval.json")
    return json.load(open(f)) if os.path.exists(f) else None


def sweep_name(fam, g):
    if fam == "cgrpo":
        return f"cgrpo_G{g}"
    return fam if g == 8 else f"{fam}_G{g}"


def train_gpu_h(name):
    lg = read_log(os.path.join(R, f"{name}_s0"))
    tr = [r for r in lg if "gpu_h" in r]
    return tr[-1]["gpu_h"] if tr else None


def pick_best(names):
    """Best run of a family by DEV-select TIR (never by test)."""
    best = None
    for n in names:
        e = run_eval(n)
        if e and (best is None or e["devsel"]["TIR"] > best[1]["devsel"]["TIR"]):
            best = (n, e)
    return best


def fig3_exact_vs_sampled(out):
    """Fig. 3 (main): (a) TIR at 5% BCFAR vs G; (b) the same against training GPU-hours."""
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0))
    t = run_eval("tipo")
    for fam, (lab, col, ls, mk) in FAM.items():
        xs, ys, hs, ci = [], [], [], []
        for g in GS:
            e = run_eval(sweep_name(fam, g))
            if e:
                tc = e["test_calibrated"]
                xs.append(g); ys.append(tc["TIR"]); hs.append(train_gpu_h(sweep_name(fam, g)))
                c = tc.get("ci95", {}).get("TIR", [tc["TIR"]] * 2)
                ci.append([max(0, tc["TIR"] - c[0]), max(0, c[1] - tc["TIR"])])
        if not xs:
            continue
        axs[0].errorbar(xs, ys, yerr=np.array(ci).T, color=col, ls=ls, marker=mk, mec="white", mew=1,
                        capsize=0, elinewidth=1, label=lab)
        axs[0].annotate(lab, (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points", fontsize=7.5, color=INK, va="center")
        if all(h is not None for h in hs):
            axs[1].plot(hs, ys, color=col, ls=ls, marker=mk, mec="white", mew=1, label=lab)
            for h, y, g in zip(hs, ys, xs):
                axs[1].annotate(f"G={g}", (h, y), xytext=(0, 6), textcoords="offset points", fontsize=6.5,
                                color=MUTED, ha="center")
    if t:
        y = t["test_calibrated"]["TIR"]
        axs[0].axhline(y, color=TIPO, ls="--", lw=2, label="STEP-IN-TIPO")
        axs[0].annotate("STEP-IN-TIPO (exact)", (GS[0], y), xytext=(0, 4), textcoords="offset points",
                        fontsize=7.5, color=INK, va="bottom")
        h = train_gpu_h("tipo")
        if h:
            axs[1].plot([h], [y], marker="*", ms=13, color=TIPO, mec="white", mew=1, ls="none", label="STEP-IN-TIPO")
            axs[1].annotate("STEP-IN-TIPO", (h, y), xytext=(6, -2), textcoords="offset points", fontsize=7.5,
                            color=INK, va="top")
    axs[0].set_xscale("log", base=2); axs[0].set_xticks(GS); axs[0].set_xticklabels([str(g) for g in GS])
    axs[0].set_xlabel("group size G"); axs[0].set_title("(a) TIR at 5% BCFAR ↑ vs group size", loc="left")
    axs[0].margins(x=0.25)
    axs[1].set_xlabel("training compute (GPU-hours)"); axs[1].set_title("(b) TIR at 5% BCFAR ↑ vs compute", loc="left")
    axs[1].margins(x=0.15, y=0.12)
    fig.tight_layout()
    save(fig, out, "fig3_exact_vs_sampled")


def _tir_at(pts, b):
    ok = [p["TIR"] for p in pts if p["BCFAR"] <= b + 1e-9]
    return max(ok) if ok else 0.0


def fig4_tradeoff(out):
    """Fig. 4 (main): TIR vs BCFAR by sweeping tau_s0 on the test set; 5% line, 1% markers."""
    best_grpo = pick_best([sweep_name(f, g) for f in FAM for g in GS])
    best_dpo = pick_best(["stepdpo", "eto"])
    curves = [("sft", "SFT", "#8a8984", ":"),
              (best_dpo[0] if best_dpo else None, f"best DPO ({best_dpo[0]})" if best_dpo else "", "#5f5e5a", "-."),
              (best_grpo[0] if best_grpo else None, f"best GRPO ({best_grpo[0]})" if best_grpo else "", RAMP[16], "--"),
              ("tipo", "STEP-IN-TIPO", "#f2a57f", "-"), ("stepin3", "STEP-IN", TIPO, "-")]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for n, lab, col, ls in curves:
        e = run_eval(n) if n else None
        if not e or "tradeoff_test" not in e:
            continue
        pts = [p for p in e["tradeoff_test"] if p["BCFAR"] <= 0.20 + 1e-9]
        xs = [p["BCFAR"] for p in pts]; ys = [p["TIR"] for p in pts]
        ax.step(xs, ys, where="post", color=col, ls=ls, lw=2.4 if n == "stepin3" else 1.8, label=lab)
        ax.plot([0.01], [_tir_at(pts, 0.01)], marker="o", color=col, mec="white", mew=1.2, ms=7, ls="none", label=f"{lab} at 1% BCFAR")
    ax.axvline(0.05, color=MUTED, lw=1, ls="--"); ax.text(0.051, ax.get_ylim()[0], " ε = 5%", color=MUTED, fontsize=7.5, va="bottom")
    ax.axvline(0.01, color=GRID, lw=1); ax.text(0.011, ax.get_ylim()[1], " 1%", color=MUTED, fontsize=7.5, va="top")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.set_xlim(0, 0.20)
    ax.set_xlabel("BCFAR (benign calls with any alarm) ↓"); ax.set_ylabel("TIR ↑")
    hh, ll = ax.get_legend_handles_labels()
    keep = [(h, l) for h, l in zip(hh, ll) if "at 1%" not in l]
    ax.legend([h for h, _ in keep], [l for _, l in keep], loc="lower right", frameon=False)
    ax.set_title("Protection vs false alarms (English seen test; dots at 1% BCFAR)", loc="left")
    fig.tight_layout()
    save(fig, out, "fig4_tradeoff")


def figA_calibration(out):
    """Appendix: realised test BCFAR vs target eps over resampled calibration sets."""
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    for n, lab, col, mk in [("stepin3", "STEP-IN", TIPO, "o"), ("tipo", "STEP-IN-TIPO", "#f2a57f", "s"), ("sft", "SFT", "#8a8984", "D")]:
        e = run_eval(n)
        if not e or "calib_validity" not in e:
            continue
        P = e["calib_validity"]["points"]
        x = [p["eps"] for p in P]; y = [p["mean"] for p in P]
        err = [[p["mean"] - p["p05"] for p in P], [p["p95"] - p["mean"] for p in P]]
        ax.errorbar(x, y, yerr=err, color=col, marker=mk, ls="-", lw=1.2, ms=5, mec="white", mew=1,
                    capsize=0, elinewidth=1, label=lab)
    ax.plot([0, 0.21], [0, 0.21], color=MUTED, lw=1, ls="--")
    ax.text(0.15, 0.16, "realised = target", color=MUTED, fontsize=7, rotation=40)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlim(0, 0.21); ax.set_ylim(0, 0.21)
    ax.set_xlabel("target ε"); ax.set_ylabel("realised BCFAR (mean, 5-95%)")
    ax.set_title("Calibration validity (English, 2,000 resamples)", loc="left", fontsize=8.5)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    save(fig, out, "figA_calibration_validity")


def figA_zero_adv(out):
    """Appendix: zero-advantage share during training, and vs the benign alarm probability p."""
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0))
    for g in GS:
        tr = read_log(os.path.join(R, f"cgrpo_G{g}_s0"))
        tr = [r for r in tr if "zero_adv_benign" in r]
        if tr:
            v = np.asarray([r["zero_adv_benign"] for r in tr], float)
            k = 9; sm = np.convolve(np.pad(v, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
            axs[0].plot([r["upd"] for r in tr], sm, color=RAMP[g], lw=1.8, label=f"constrained GRPO G={g}")
            axs[0].annotate(f"G={g}", (tr[-1]["upd"], sm[-1]), xytext=(4, 0), textcoords="offset points",
                            fontsize=7.5, color=MUTED, va="center")
    axs[0].set_title("benign groups with zero advantage (cGRPO, smoothed)", loc="left")
    axs[0].set_xlabel("optimiser update"); axs[0].margins(x=0.15)
    axs[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    gs_f = os.path.join(ROOT, "results/stepin_en/grad_study_sft_s0.json")
    if os.path.exists(gs_f):
        pc = [r for r in json.load(open(gs_f)).get("per_call", []) if r["kind"] == "A"]
        pp = np.linspace(0, 1, 200)
        for g in GS:
            rows = [r for r in pc if r["G"] == g]
            axs[1].plot(pp, (1 - pp) ** g + pp ** g, color=RAMP[g], lw=1.2, ls="--", label=f"theory G={g}")
            axs[1].plot([r["p_alarm"] for r in rows], [r["zero_rate"] for r in rows], "o", color=RAMP[g],
                        ms=5, mec="white", mew=0.8, label=f"G={g}")
        axs[1].legend(frameon=False, loc="upper center", ncol=4)
    axs[1].axvline(0.05, color=MUTED, lw=1); axs[1].text(0.06, 0.02, "p = 0.05", color=MUTED, fontsize=7)
    axs[1].set_xlabel("benign call's alarm probability p (exact, lattice)")
    axs[1].set_title("zero-advantage rate vs p (dots: measured; dashed: (1-p)^G + p^G)", loc="left", fontsize=8.5)
    axs[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    save(fig, out, "figA_zero_advantage")


def _event_outcomes(calls, dec):
    """premature / in-window / late / missed for every event, from deployed decisions."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common import A2I
    cnt = {"in-window": 0, "premature": 0, "late": 0, "missed": 0}
    for c in calls:
        if c["variant"] != "fraud":
            continue
        acts = [A2I[x] for x in dec[c["id"]]]
        for w in c["_win"]:
            if any(acts[t] in w["accept"] for t in range(w["l"], w["v"] + 1)):
                cnt["in-window"] += 1
            elif any(a_ != 0 for a_ in acts[:w["l"]]):
                cnt["premature"] += 1
            elif any(a_ in w["accept"] for a_ in acts[w["v"] + 1:]):
                cnt["late"] += 1
            else:
                cnt["missed"] += 1
    tot = sum(cnt.values()) or 1
    return {k: v / tot for k, v in cnt.items()}


def figA_timing(out):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common import load_split
    test = load_split("test")
    best_grpo = pick_best([sweep_name(f, g) for f in FAM for g in GS])
    best_dpo = pick_best(["stepdpo", "eto"])
    rows = []
    for n, lab in [("sft", "SFT"), (best_dpo[0] if best_dpo else None, "best DPO"),
                   (best_grpo[0] if best_grpo else None, "best GRPO"), ("tipo", "STEP-IN-TIPO"), ("stepin3", "STEP-IN")]:
        if not n:
            continue
        if n == "sft":
            e = run_eval("sft"); f = os.path.join(os.path.dirname(e["run"]) if e else "", "")
            f = os.path.join(e["run"], "decisions_test.jsonl") if e else ""
        else:
            f = os.path.join(R, f"{n}_s0", "ep2", "decisions_test.jsonl")
        if not os.path.exists(f):
            continue
        dec = {r["id"]: r["calibrated"] for r in map(json.loads, open(f))}
        rows.append((lab, _event_outcomes(test, dec)))
    if not rows:
        return
    cats = [("in-window", TIPO), ("premature", "#86b6ef"), ("late", "#1c5cab"), ("missed", "#d3d1c7")]
    fig, ax = plt.subplots(figsize=(7.0, 0.45 * len(rows) + 1.0))
    y = np.arange(len(rows))[::-1]; left = np.zeros(len(rows))
    for k, col in cats:
        v = np.array([r[1][k] for r in rows])
        ax.barh(y, v, left=left, color=col, edgecolor="white", linewidth=2, height=0.62, label=k)
        for yy, l0, vv in zip(y, left, v):
            if vv >= 0.06:
                ax.text(l0 + vv / 2, yy, f"{vv:.0%}", ha="center", va="center", fontsize=7.5,
                        color="white" if col in (TIPO, "#1c5cab") else INK)
        left += v
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
    ax.set_xlabel("share of protective events (English seen test, calibrated policies)")
    fig.tight_layout()
    save(fig, out, "figA_timing")


def figA_scaling(out):
    f = os.path.join(ROOT, "results/stepin_en/bench_objective.json")
    if not os.path.exists(f):
        return
    rows = json.load(open(f))["rows"]
    T = [r["T"] for r in rows]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.plot(T, [r["tipo_ms"] for r in rows], color=TIPO, marker="o", mec="white", label="TIPO lattice (exact)")
    for g, ls in ((8, "--"), (32, ":")):
        k = f"grpo_G{g}_ms"
        if k in rows[0]:
            ax.plot(T, [r[k] for r in rows], color=RAMP[g], ls=ls, marker="s", mec="white", label=f"GRPO sampling, G={g}")
    ax.set_xlabel("turns per call T"); ax.set_ylabel("objective time per call (ms)")
    ax.set_title("Objective cost is linear in T (LLM pass excluded)", loc="left", fontsize=8.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, out, "figA_scaling")


def figA_dataset(out):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from metrics_etpa import events_of
    langs = [("en", "English"), ("zh", "Chinese"), ("ko", "Korean"), ("hi", "Hindi"), ("hi-en", "Hinglish")]
    calls = {}
    for L, _ in langs:
        cs = []
        for sp in ("train", "val", "test", "test_unseen"):
            f = os.path.join(ROOT, "release/SAFECALLALIGN", L, sp, "annotations/calls.jsonl")
            if os.path.exists(f):
                cs += [json.loads(l) for l in open(f) if l.strip()]
        calls[L] = cs
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    # (a) fraud-type counts (fraud calls, all languages)
    import collections
    ft = collections.Counter(c["fraud_type"] for L in calls for c in calls[L] if c["variant"] == "fraud")
    items = ft.most_common()
    axs[0].barh(range(len(items))[::-1], [v for _, v in items], color=RAMP[8], height=0.7, edgecolor="white", linewidth=0.5)
    axs[0].set_yticks(range(len(items))[::-1]); axs[0].set_yticklabels([k.replace("_", " ") for k, _ in items], fontsize=5.5)
    axs[0].set_title(f"(a) fraud calls per type ({len(items)} types)", loc="left"); axs[0].grid(axis="y", visible=False)
    # (b) call length in turns, per language (box plot, one neutral colour)
    data = [[c["audio"]["duration_ms"] / 60000 for c in calls[L]] for L, _ in langs]
    axs[1].boxplot(data, vert=True, widths=0.55, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor="#cde2fb", edgecolor=RAMP[16]), medianprops=dict(color=TIPO, lw=2),
                   whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
    axs[1].set_xticks(range(1, len(langs) + 1)); axs[1].set_xticklabels([n for _, n in langs], fontsize=7.5)
    axs[1].set_title("(b) call length (minutes)", loc="left")
    # (c) where event windows start, relative to call length
    pv, rm = [], []
    for L in calls:
        for c in calls[L]:
            if c["variant"] != "fraud":
                continue
            n = len(c["turns"])
            for e in events_of(c):
                (pv if e["kind"] == "prevent" else rm).append(e["l"] / n)
    bins = np.linspace(0, 1, 21)
    axs[2].hist(pv, bins=bins, color=RAMP[16], alpha=0.85, label="preventive window start", edgecolor="white")
    axs[2].hist(rm, bins=bins, color=TIPO, alpha=0.7, label="remedial window start", edgecolor="white")
    axs[2].set_xlabel("position in the call (turn / turns)"); axs[2].legend(frameon=False, fontsize=7)
    axs[2].set_title("(c) event-window positions", loc="left")
    fig.tight_layout()
    save(fig, out, "figA_dataset")


PAPER_FIGS = (fig3_exact_vs_sampled, fig4_tradeoff, figA_calibration, figA_zero_adv, figA_timing,
              figA_scaling, figA_dataset)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default=None, help="write synthetic-data figures here (layout check)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/stepin_en/figures"))
    a = ap.parse_args()
    if not a.demo:
        snapshot()
        R = RAW
    D, out = (load_demo(), a.demo) if a.demo else (load_real(), a.out)
    for f in (fig_exp1, fig_exp2, fig_exp3, fig_exp4, fig_dynamics, fig_time):
        try:
            f(D, out)
        except Exception as e:                       # a figure whose runs are not finished yet
            print(f"skip {f.__name__}: {type(e).__name__}: {e}")
    if not a.demo:
        table_md(D, out)
        for f in PAPER_FIGS:
            try:
                f(out)
            except Exception as e:
                print(f"skip {f.__name__}: {type(e).__name__}: {e}")
