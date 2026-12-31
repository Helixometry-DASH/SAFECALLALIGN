# All-language data figures (en, hi, hi-en, ko, zh; train+val+test+test_unseen fraud calls; annotations only).
# 1) fraud_emergence_all_lang: per turn, share of each call's fraud events already evidenced, and calls already
#    harmed (EXPOSED, prefix-only harm_state_at) -- one thin line per language, pooled mean (95% CI) in bold.
# 2) fraud_type_*_all_lang: caller-language similarity between the 39 fraud types, character 2-3-gram TF-IDF computed
#    per language (script-agnostic), cosine similarity matrices averaged over the 5 languages.
import json, sys, collections, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = "/home/girish/Girish/SAFECALLALIGN"; sys.path.insert(0, f"{ROOT}/scripts")
from etpa_sft import harm_state_at
REL = "/media/mainNAS/DATASET/SAFECallAlign"; O = f"{ROOT}/runs/stepin_v4_en/figures"
LANGS = ["en", "hi", "hi-en", "ko", "zh"]; NAME = {"en": "English", "hi": "Hindi", "hi-en": "Hinglish", "ko": "Korean", "zh": "Chinese"}
LCOL = {"en": "#2E6FBA", "hi": "#D9822B", "hi-en": "#3A9D6E", "ko": "#8E5BB5", "zh": "#C2417A"}
SPLITS = ["train", "val", "test", "test_unseen"]; T = 14
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "legend.fontsize": 7.2})
MUTED, GRID, UNSEEN, SEEN = "#6B7280", "#E5E7EB", "#B4462B", "#2E6FBA"
calls = {l: [json.loads(x) for s in SPLITS for x in open(f"{REL}/{l}/{s}/annotations/calls.jsonl")] for l in LANGS}
EXPOSED = 5


def first_ev(e):
    t = [x["turn"] for x in e.get("evidence") or [] if isinstance(x.get("turn"), int)]; return min(t) if t else None


def ci(M, rng=np.random.default_rng(0)):
    B = np.stack([M[rng.integers(0, len(M), len(M))].mean(0) for _ in range(1000)])
    return M.mean(0), np.percentile(B, 2.5, 0), np.percentile(B, 97.5, 0)


EV, EX, N, NOEV = {}, {}, {}, {}
for l in LANGS:
    fr = [c for c in calls[l] if c["variant"] == "fraud"]; N[l] = len(fr)
    EV[l] = np.array([[np.mean([first_ev(e) is not None and first_ev(e) <= t for e in c["events"]]) for t in range(T)] for c in fr if c["events"]])
    NOEV[l] = [c["id"] for c in fr if not c["events"]]          # share of events undefined: excluded from (a) only
    EX[l] = np.array([[harm_state_at(c, t) == EXPOSED for t in range(T)] for c in fr], float)
x = np.arange(T)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for a, D, title in ((axs[0], EV, "(a) Fraud events already evidenced"), (axs[1], EX, "(b) Calls where harm has occurred")):
    a.axvspan(-0.5, 3.5, color="#F3F4F6", lw=0, zorder=0); a.text(1.5, 96, "shared\nprefix", ha="center", va="top", fontsize=7, color=MUTED)
    for l in LANGS:
        a.plot(x, D[l].mean(0) * 100, color=LCOL[l], lw=1.0, alpha=0.9, label=f"{NAME[l]} (n={N[l]:,})")
    m, lo, hi = ci(np.concatenate([D[l] for l in LANGS]))
    a.fill_between(x, lo * 100, hi * 100, color="#111827", alpha=0.12, lw=0)
    a.plot(x, m * 100, color="#111827", lw=2.0, label="All languages (95% CI)", zorder=4)
    a.set_xlim(-0.3, T - 1 + 0.3); a.set_ylim(0, 100); a.set_xticks(range(0, T, 2)); a.set_xlabel("Turn")
    a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True); a.set_title(title, loc="left", pad=8)
axs[0].set_ylabel("Fraud calls (%)"); axs[1].yaxis.set_tick_params(labelleft=True)
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3)
fig.tight_layout(w_pad=2.0)
for ext in ("png", "pdf"):
    fig.savefig(f"{O}/fraud_emergence_all_lang.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)
emerg = {"n_fraud_calls": N, "excluded_from_events_curve_no_events": NOEV, "events_evidenced_pct": {l: [round(100 * v, 1) for v in EV[l].mean(0)] for l in LANGS},
         "exposed_pct": {l: [round(100 * v, 1) for v in EX[l].mean(0)] for l in LANGS},
         "pooled_events_pct": [round(100 * v, 1) for v in np.concatenate([EV[l] for l in LANGS]).mean(0)],
         "pooled_exposed_pct": [round(100 * v, 1) for v in np.concatenate([EX[l] for l in LANGS]).mean(0)]}

# ---------------------------------------------------------------- fraud-type similarity, all languages
split_of = {}
def grams(s):
    s = " ".join(s.lower().split()); return [s[i:i + k] for k in (2, 3) for i in range(len(s) - k + 1)]
Ss = {}
for l in LANGS:
    docs = collections.defaultdict(list)
    for c in calls[l]:
        if c["variant"] != "fraud":
            continue
        docs[c["fraud_type"]].append(grams(" ".join(t["text"] for t in c["turns"] if t["speaker"] == "caller")))
        split_of[c["fraud_type"]] = "unseen" if c["split"] == "test_unseen" else split_of.get(c["fraud_type"], "seen")
    types = sorted(docs)
    df = collections.Counter(g for k in types for d in docs[k] for g in set(d)); nd = sum(len(docs[k]) for k in types)
    keep = sorted(g for g, n in df.items() if n >= 10); vi = {g: i for i, g in enumerate(keep)}
    idf = np.log(nd / np.array([df[g] for g in keep], float))
    def vec(d):
        v = np.zeros(len(vi))
        for g in d:
            j = vi.get(g)
            if j is not None: v[j] += 1
        v = np.log1p(v) * idf; return v / (np.linalg.norm(v) + 1e-12)
    C = np.stack([np.mean([vec(d) for d in docs[k]], 0) for k in types]); C /= np.linalg.norm(C, axis=1, keepdims=True)
    Ss[l] = (types, C @ C.T); print(l, "grams", len(vi), flush=True)
types = Ss["en"][0]; assert all(Ss[l][0] == types for l in LANGS)
S = np.mean([Ss[l][1] for l in LANGS], 0); D = 1 - S; n = len(types)
iu = np.triu_indices(n, 1)
consist = {f"{a}~{b}": round(float(np.corrcoef(Ss[a][1][iu], Ss[b][1][iu])[0, 1]), 3) for i, a in enumerate(LANGS) for b in LANGS[i + 1:]}

clusters = {i: [i] for i in range(n)}
while len(clusters) > 1:
    ks = list(clusters); best = None
    for a in range(len(ks)):
        for b in range(a + 1, len(ks)):
            d = D[np.ix_(clusters[ks[a]], clusters[ks[b]])].mean()
            if best is None or d < best[0]: best = (d, ks[a], ks[b])
    _, p, q = best; clusters[p] = clusters[p] + clusters.pop(q)
order = next(iter(clusters.values()))
J = np.eye(n) - 1 / n; Bm = -0.5 * J @ (D ** 2) @ J; w, V = np.linalg.eigh(Bm); idx = np.argsort(w)[::-1][:2]
X = V[:, idx] * np.sqrt(np.maximum(w[idx], 0))
pretty = lambda k: k.replace("_", " ")
seen_i = [i for i, k in enumerate(types) if split_of[k] == "seen"]


def style(labels, idxs):
    for t, i in zip(labels, idxs):
        u = split_of[types[i]] == "unseen"; t.set_color(UNSEEN if u else "#1F2328"); t.set_fontweight("bold" if u else "normal")


fig, ax = plt.subplots(figsize=(6.4, 5.9)); M = S[np.ix_(order, order)]; off = M[~np.eye(n, dtype=bool)]
im = ax.imshow(M, cmap="Blues", vmin=np.percentile(off, 2), vmax=np.percentile(off, 99.5), interpolation="nearest")
lab = [pretty(types[i]) for i in order]
ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.set_yticklabels(lab, fontsize=6.3); ax.set_xticklabels(lab, fontsize=6.3, rotation=90)
style(ax.get_yticklabels(), order); style(ax.get_xticklabels(), order)
ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("Caller-language similarity (mean over 5 languages)", fontsize=7)
cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False)
ax.set_title("Fraud-type similarity, all languages (clustered; held-out types in red)", loc="left", fontsize=8.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{O}/fraud_type_heatmap_all_lang.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 4.0))
for grp, col, mk in (("seen", SEEN, "o"), ("unseen", UNSEEN, "D")):
    ii = [i for i, k in enumerate(types) if split_of[k] == grp]
    ax.scatter(X[ii, 0], X[ii, 1], s=26 if grp == "seen" else 36, c=col, marker=mk, edgecolors="white", linewidths=0.8,
               label=f"{'Training' if grp == 'seen' else 'Held-out (unseen)'} fraud types ({len(ii)})", zorder=3)
show = set(i for i, k in enumerate(types) if split_of[k] == "unseen")
for i in list(show):
    j = max(seen_i, key=lambda j: S[i, j]); show.add(j)
    ax.plot([X[i, 0], X[j, 0]], [X[i, 1], X[j, 1]], color=UNSEEN, lw=0.6, alpha=0.45, zorder=2)
fig.canvas.draw(); r = fig.canvas.get_renderer(); placed = []; pts = [ax.transData.transform(X[i]) for i in range(n)]
for i in sorted(show, key=lambda i: -X[i, 1]):
    u = split_of[types[i]] == "unseen"; best = None
    for dx, dy, ha, va in ((5, 3, "left", "bottom"), (5, -3, "left", "top"), (-5, 3, "right", "bottom"), (-5, -3, "right", "top"),
                           (0, 7, "center", "bottom"), (0, -7, "center", "top"), (8, 10, "left", "bottom"), (-8, -10, "right", "top")):
        t = ax.annotate(pretty(types[i]), X[i], textcoords="offset points", xytext=(dx, dy), ha=ha, va=va, fontsize=6.4,
                        color=UNSEEN if u else "#374151", fontweight="bold" if u else "normal", zorder=4)
        bb = t.get_window_extent(r).expanded(1.05, 1.15)
        hit = sum(bb.overlaps(o) for o in placed) * 10 + sum(bb.contains(*p) for k, p in enumerate(pts) if k != i)
        if best is None or hit < best[0]:
            if best: best[1].remove()
            best = (hit, t, bb)
        else:
            t.remove()
        if hit == 0: break
    placed.append(best[2])
ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("MDS dimension 1"); ax.set_ylabel("MDS dimension 2")
ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
ax.set_title("Map of fraud types, all languages (closer = more similar)", loc="left", fontsize=8.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{O}/fraud_type_map_all_lang.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

near = {types[i]: sorted(((round(float(S[i, j]), 3), types[j]) for j in seen_i), reverse=True)[:3] for i in range(n) if split_of[types[i]] == "unseen"}
nn_seen = [max(S[i, j] for j in seen_i if j != i) for i in seen_i]; nn_un = [max(S[i, j] for j in seen_i) for i in range(n) if split_of[types[i]] == "unseen"]
per_lang = {l: {"seen_to_seen": round(float(np.mean([max(Ss[l][1][i, j] for j in seen_i if j != i) for i in seen_i])), 3),
                "unseen_to_seen": round(float(np.mean([max(Ss[l][1][i, j] for j in seen_i) for i in range(n) if split_of[types[i]] == "unseen"])), 3)} for l in LANGS}
res = {"emergence": emerg, "nearest_training_type_for_unseen": near, "mean_nn_sim_seen_to_seen": round(float(np.mean(nn_seen)), 3),
       "mean_nn_sim_unseen_to_seen": round(float(np.mean(nn_un)), 3), "per_language_nn": per_lang, "cross_language_matrix_corr": consist}
json.dump(res, open(f"{O}/all_lang_figures.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("emergence", "nearest_training_type_for_unseen")}, indent=1))
print("pooled events", emerg["pooled_events_pct"]); print("pooled exposed", emerg["pooled_exposed_pct"])
print({k: v[0] for k, v in near.items()})
