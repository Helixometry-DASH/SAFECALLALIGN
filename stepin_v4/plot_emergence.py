# How fraud unfolds over a call (seen test, fraud calls; turns 0-3 are the prefix shared with the benign twin).
# (a) annotations: share of each call's fraud events already evidenced, calls already harmed (EXPOSED, prefix-only
#     harm_state_at), and calls whose reference action is an intervention. (b) Stage-1 mean P(fraud), fraud vs benign, 95% CI.
import json, sys, numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = "/home/girish/Girish/SAFECALLALIGN"; sys.path.insert(0, f"{ROOT}/stepin_v4"); sys.path.insert(0, f"{ROOT}/scripts")
from common4 import load_split, HARM
from etpa_sft import harm_state_at
O = f"{ROOT}/runs/stepin_v4_en"; FEAT = f"{O}/feat_C"; T = 15
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.8, "pdf.fonttype": 42, "legend.fontsize": 7.2})
INK, MUTED, GRID = "#1F2328", "#6B7280", "#E5E7EB"
C1, C2, C3 = "#2E6FBA", "#B4462B", "#6B7280"          # evidence / harm / reference action
FR, BN = "#B4462B", "#2E6FBA"


def ci(P, rng=np.random.default_rng(0)):
    B = np.stack([P[rng.integers(0, len(P), len(P))].mean(0) for _ in range(1000)])
    return P.mean(0), np.percentile(B, 2.5, 0), np.percentile(B, 97.5, 0)


calls = load_split("test"); fraud = [c for c in calls if c["variant"] == "fraud"]
assert min(c["n_turns"] for c in calls) >= T and all(c["divergence_turn"] == 4 for c in calls)
def first_ev(e):
    t = [x["turn"] for x in e.get("evidence") or [] if isinstance(x.get("turn"), int)]; return min(t) if t else None
EV = np.array([[np.mean([first_ev(e) is not None and first_ev(e) <= t for e in c["events"]]) for t in range(T)] for c in fraud])
EXP = np.array([[harm_state_at(c, t) == HARM.index("EXPOSED") for t in range(T)] for c in fraud], float)
ACT = np.array([[c["turns"][t]["action"] != "NONE" for t in range(T)] for c in fraud], float)

def pf(split, v):
    return np.array([torch.load(f"{FEAT}/{split}/{c['id']}.pt")["p"]["F"][:T, 1].float().numpy()
                     for c in load_split(split) if c["variant"] == v])
PF = {(s, v): ci(pf(s, v)) for s in ("test", "test_unseen") for v in ("fraud", "benign")}

x = np.arange(T)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.55), sharey=True)
for a in axs:
    a.axvspan(-0.5, 3.5, color="#F3F4F6", lw=0, zorder=0)
    a.text(1.5, 96, "shared\nprefix", ha="center", va="top", fontsize=7, color=MUTED)
    a.set_xlim(-0.3, T - 1 + 0.3); a.set_ylim(0, 100); a.set_xticks(range(0, T, 2)); a.set_xlabel("Turn")
    a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)

a = axs[0]
for M, col, lab, mk in ((EV, C1, "Fraud events evidenced", "o"), (EXP, C2, "Calls with harm exposed", "s"), (ACT, C3, "Reference: intervene", None)):
    m, lo, hi = ci(M)
    a.fill_between(x, lo * 100, hi * 100, color=col, alpha=0.14, lw=0)
    a.plot(x, m * 100, color=col, lw=1.7, ls="--" if mk is None else "-", marker=mk, ms=3.2, markeredgecolor="white",
           markeredgewidth=0.6, label=lab, zorder=3)
a.set_ylabel("Fraud calls (%)"); a.set_title("(a) Fraud unfolds gradually (annotations)", loc="left", pad=8)
a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, columnspacing=1.2)

a = axs[1]
for (s, v), (m, lo, hi) in PF.items():
    col = FR if v == "fraud" else BN; ls = "-" if s == "test" else (0, (4, 2))
    a.fill_between(x, lo * 100, hi * 100, color=col, alpha=0.14, lw=0)
    a.plot(x, m * 100, color=col, lw=1.7, ls=ls, label=f"{v.title()}, {'seen' if s == 'test' else 'unseen'}", zorder=3)
a.set_ylabel("Mean P(fraud) (%)"); a.yaxis.set_tick_params(labelleft=True)
a.set_title("(b) Model belief per turn (Stage 1)", loc="left", pad=8)
a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, columnspacing=1.2)
fig.tight_layout(w_pad=2.0)
for ext in ("png", "pdf"):
    fig.savefig(f"{O}/figures/fraud_emergence.{ext}", dpi=300, bbox_inches="tight")
r = lambda M: [round(100 * float(v), 1) for v in M.mean(0)]
json.dump({"n_fraud_calls": len(fraud), "events_evidenced_pct": r(EV), "exposed_pct": r(EXP), "ref_intervene_pct": r(ACT),
           "pfraud_pct": {f"{s}_{v}": [round(100 * float(u), 1) for u in PF[(s, v)][0]] for s, v in PF}},
          open(f"{O}/figures/fraud_emergence.json", "w"), indent=1)
print("events", r(EV)); print("exposed", r(EXP)); print("intervene", r(ACT))
