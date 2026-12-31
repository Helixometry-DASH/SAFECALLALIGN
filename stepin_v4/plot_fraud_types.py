# How far apart the fraud types are. Model-free: TF-IDF of the caller's words in fraud calls, one centroid per type
# (31 training types from train, 8 held-out types from test_unseen). (a) cosine-similarity heatmap ordered by
# average-linkage clustering; (b) 2-D classical-MDS map of the same distances. Nearest training type per unseen type -> json.
import json, re, sys, collections, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = "/home/girish/Girish/SAFECALLALIGN"; sys.path.insert(0, f"{ROOT}/stepin_v4")
from common4 import load_split
O = f"{ROOT}/runs/stepin_v4_en/figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 9, "pdf.fonttype": 42})
SEEN, UNSEEN, MUTED = "#2E6FBA", "#B4462B", "#6B7280"
TOK = re.compile(r"[a-z]+(?:'[a-z]+)?")
STOP = set("the a an and or to of in on for is are was be you your i we it this that with at as by from can will just me my our us have has do so if not".split())

docs = collections.defaultdict(list); split_of = {}
for sp in ("train", "test_unseen"):
    for c in load_split(sp):
        if c["variant"] != "fraud":
            continue
        txt = " ".join(t["text"] for t in c["turns"] if t["speaker"] == "caller").lower()
        docs[c["fraud_type"]].append([w for w in TOK.findall(txt) if w not in STOP and len(w) > 2])
        split_of[c["fraud_type"]] = "unseen" if sp == "test_unseen" else "seen"
types = sorted(docs, key=lambda k: (split_of[k] == "unseen", k))
all_calls = [d for k in types for d in docs[k]]
df = collections.Counter(w for d in all_calls for w in set(d))
vocab = {w: i for i, w in enumerate(sorted(w for w, n in df.items() if n >= 5))}
idf = np.log(len(all_calls) / np.array([df[w] for w in sorted(vocab)], float))
def vec(d):
    v = np.zeros(len(vocab)); 
    for w in d:
        if w in vocab: v[vocab[w]] += 1
    v = np.log1p(v) * idf; return v / (np.linalg.norm(v) + 1e-12)
C = np.stack([np.mean([vec(d) for d in docs[k]], 0) for k in types]); C /= np.linalg.norm(C, axis=1, keepdims=True)
S = C @ C.T; D = 1 - S; n = len(types)

# average-linkage ordering (leaf order of the dendrogram)
clusters = {i: [i] for i in range(n)}
while len(clusters) > 1:
    ks = list(clusters); best = None
    for a in range(len(ks)):
        for b in range(a + 1, len(ks)):
            d = D[np.ix_(clusters[ks[a]], clusters[ks[b]])].mean()
            if best is None or d < best[0]: best = (d, ks[a], ks[b])
    _, p, q = best; clusters[p] = clusters[p] + clusters.pop(q)
order = next(iter(clusters.values()))

# classical MDS
J = np.eye(n) - 1 / n; Bm = -0.5 * J @ (D ** 2) @ J; w, V = np.linalg.eigh(Bm); idx = np.argsort(w)[::-1][:2]
X = V[:, idx] * np.sqrt(np.maximum(w[idx], 0))
pretty = lambda k: k.replace("_", " ")

seen_i = [i for i, k in enumerate(types) if split_of[k] == "seen"]
def style_ticks(labels, idxs):
    for t, i in zip(labels, idxs):
        u = split_of[types[i]] == "unseen"; t.set_color(UNSEEN if u else "#1F2328"); t.set_fontweight("bold" if u else "normal")

# (a) heatmap, own figure
fig, ax = plt.subplots(figsize=(6.4, 5.9)); M = S[np.ix_(order, order)]; off = M[~np.eye(n, dtype=bool)]
im = ax.imshow(M, cmap="Blues", vmin=np.percentile(off, 2), vmax=np.percentile(off, 99.5), interpolation="nearest")
lab = [pretty(types[i]) for i in order]
ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.set_yticklabels(lab, fontsize=6.3); ax.set_xticklabels(lab, fontsize=6.3, rotation=90)
style_ticks(ax.get_yticklabels(), order); style_ticks(ax.get_xticklabels(), order)
ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("Cosine similarity of caller language (TF-IDF)", fontsize=7)
cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False)
ax.set_title("Fraud-type similarity (rows/columns clustered; held-out types in red)", loc="left", fontsize=8.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{O}/fraud_type_heatmap.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

# (b) MDS map, own figure; label held-out types and their nearest training type
fig, ax = plt.subplots(figsize=(5.2, 4.0))
for grp, col, mk in (("seen", SEEN, "o"), ("unseen", UNSEEN, "D")):
    ii = [i for i, k in enumerate(types) if split_of[k] == grp]
    ax.scatter(X[ii, 0], X[ii, 1], s=26 if grp == "seen" else 36, c=col, marker=mk, edgecolors="white", linewidths=0.8,
               label=f"{'Training' if grp == 'seen' else 'Held-out (unseen)'} fraud types ({len(ii)})", zorder=3)
show = set(i for i, k in enumerate(types) if split_of[k] == "unseen")
for i in list(show):
    j = max(seen_i, key=lambda j: S[i, j]); show.add(j)
    ax.plot([X[i, 0], X[j, 0]], [X[i, 1], X[j, 1]], color=UNSEEN, lw=0.6, alpha=0.45, zorder=2)
fig.canvas.draw(); r = fig.canvas.get_renderer(); placed = []
pts = [ax.transData.transform(X[i]) for i in range(n)]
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
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
ax.set_title("Map of fraud types by caller language (closer = more similar)", loc="left", fontsize=8.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{O}/fraud_type_map.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

near = {types[i]: sorted(((round(float(S[i, j]), 3), types[j]) for j in seen_i), reverse=True)[:3] for i, k in enumerate(types) if split_of[k] == "unseen"}
ss = S[np.ix_(seen_i, seen_i)][~np.eye(len(seen_i), dtype=bool)]
nn_seen = [max(S[i, j] for j in seen_i if j != i) for i in seen_i]; nn_unseen = [max(S[i, j] for j in seen_i) for i, k in enumerate(types) if split_of[k] == "unseen"]
res = {"vocab": len(vocab), "n_calls": {k: len(docs[k]) for k in types}, "nearest_training_type_for_unseen": near,
       "mean_nn_sim_seen_to_seen": round(float(np.mean(nn_seen)), 3), "mean_nn_sim_unseen_to_seen": round(float(np.mean(nn_unseen)), 3)}
json.dump(res, open(f"{O}/fraud_type_similarity.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "n_calls"}, indent=1))
