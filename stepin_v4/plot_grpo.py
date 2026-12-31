# Fig A: TI-F1 (95% bootstrap CI) vs group size G for C-GRPO, with TIPO (exact, no sampling) as a reference band.
# Fig B: share of sampled groups with zero advantage (fraud / benign calls) per method; TIPO uses exact expectations (no groups).
import json, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/home/girish/Girish/SAFECALLALIGN/stepin_v3")
from metrics_tip import score
O = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v4_en"; R = "/media/mainNAS/DATASET/SAFECallAlign/en"
BLUE, ORANGE, GREY = "#2E6FBA", "#D9822B", "#6B6B6B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
CALLS = {s: [json.loads(l) for l in open(f"{R}/{s}/annotations/calls.jsonl")] for s in ("test", "test_unseen")}


def tif1(run, split, tuned_file):
    dec = {json.loads(l)["id"]: json.loads(l) for l in open(f"{O}/pol_C/{run}/decisions_{split}{tuned_file}.jsonl")}
    cs = CALLS[split]
    m, _ = score(cs, {(c["id"], t): dec[c["id"]]["calibrated"][t] for c in cs for t in range(len(c["turns"]))})
    return m["TI-F1"]["v"], m["TI-F1"]["ci"]


Gs = [4, 8, 16, 32]; cache = {}
for split in ("test", "test_unseen"):
    cache[split] = {"cgrpo": [tif1(f"cgrpo_G{g}", split, ".tuned") for g in Gs], "tipo": tif1("tipo_after_tdpo_m1", split, ""),
                    "grpo": tif1("grpo_G8", split, ".tuned"), "drgrpo": tif1("drgrpo_G8", split, ".tuned")}
json.dump(cache, open(f"{O}/figures/grpo_sweep_tif1_ci.json", "w"), indent=1)

fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6))
for ax, (split, title) in zip(axs, (("test", "Seen test"), ("test_unseen", "Unseen test"))):
    c = cache[split]; v = [x[0] for x in c["cgrpo"]]; lo = [x[1][0] for x in c["cgrpo"]]; hi = [x[1][1] for x in c["cgrpo"]]
    tv, (tl, th) = c["tipo"]
    ax.axhspan(tl, th, color=BLUE, alpha=0.12, lw=0); ax.axhline(tv, color=BLUE, lw=1.6, label="TIPO (exact, no sampling)")
    ax.fill_between(Gs, lo, hi, color=ORANGE, alpha=0.15, lw=0)
    ax.plot(Gs, v, color=ORANGE, lw=1.6, marker="s", ms=4.5, markeredgecolor="white", markeredgewidth=0.8, label="C-GRPO (95% CI)")
    for name, mk in (("grpo", "^"), ("drgrpo", "v")):
        ax.plot([8], [c[name][0]], marker=mk, ms=6, color=GREY, linestyle="none", markerfacecolor="none", markeredgewidth=1.1,
                label="GRPO (G=8)" if name == "grpo" else "Dr. GRPO (G=8)")
    ax.set_xscale("log", base=2); ax.set_xticks(Gs); ax.set_xticklabels([str(g) for g in Gs])
    ax.set_xlabel("Group size G"); ax.set_title(title, fontsize=9); ax.grid(color="#E6E6E6", lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("TI-F1 (%) ↑"); axs[0].legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{O}/figures/grpo_sweep_tif1.{ext}", dpi=300)
plt.close(fig)

# zero-advantage share
rows = [("GRPO\nG=8", "grpo_G8"), ("Dr. GRPO\nG=8", "drgrpo_G8")] + [(f"C-GRPO\nG={g}", f"cgrpo_G{g}") for g in Gs]
zf, zb = [], []
for _, r in rows:
    L = [json.loads(l) for l in open(f"{O}/pol_C/{r}/log.jsonl")]; ep = [x for x in L if "zero_adv_benign" in x]
    zf.append(100 * sum(x["zero_adv_fraud"] for x in ep) / len(ep)); zb.append(100 * sum(x["zero_adv_benign"] for x in ep) / len(ep))
json.dump({r: {"fraud": a, "benign": b} for (_, r), a, b in zip(rows, zf, zb)}, open(f"{O}/figures/zero_adv.json", "w"), indent=1)
fig, ax = plt.subplots(figsize=(4.6, 2.5)); x = list(range(len(rows))); w = 0.36
b1 = ax.bar([i - w / 2 - 0.01 for i in x], zf, w, color=ORANGE, label="Fraud calls", edgecolor="white", linewidth=1)
b2 = ax.bar([i + w / 2 + 0.01 for i in x], zb, w, color=BLUE, label="Benign calls", edgecolor="white", linewidth=1)
for i, v in enumerate(zb):
    ax.text(i + w / 2 + 0.01, v + 1.5, f"{v:.0f}", ha="center", fontsize=7, color="#333333")
ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=7.5); ax.set_ylim(0, 108)
ax.set_ylabel("Zero-advantage groups (%)"); ax.grid(axis="y", color="#E6E6E6", lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{O}/figures/zero_advantage.{ext}", dpi=300)
print(json.dumps({s: {"cgrpo": [round(x[0], 2) for x in cache[s]["cgrpo"]], "tipo": cache[s]["tipo"]} for s in cache}))
print("zero-adv benign", [round(v, 1) for v in zb], "fraud", [round(v, 1) for v in zf])
