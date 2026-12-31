# Fraud taxonomy over the whole corpus (all languages, all splits; no split or language shown).
# 1) fraud_taxonomy: super-category -> fraud type -> requested action (100% stacked bar per type), call-pair counts.
# 2) fraud_type_map_taxonomy: 2-D MDS of caller-language similarity between fraud types (character 2-3-gram TF-IDF
#    per language, cosine matrices averaged), coloured by super-category with a hull per category.
import json, collections, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
REL = "/media/mainNAS/DATASET/SAFECallAlign"; O = "/home/girish/Girish/SAFECALLALIGN/runs/stepin_v4_en/figures"
LANGS = ["en", "hi", "hi-en", "ko", "zh"]; SPLITS = ["train", "val", "test", "test_unseen"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
INK, MUTED = "#1F2328", "#6B7280"
CAT = {"impersonation": ("Impersonation", "#2E6FBA"), "credential_compromise": ("Credential compromise", "#D9822B"),
       "investment_lure": ("Investment & reward lure", "#3A9D6E"), "coercion_threat": ("Coercion & threat", "#8E5BB5")}
ACT = [("transfer_or_pay_money", "Transfer / pay money", "#3B5B85"), ("otp_or_verification_code", "OTP / verification code", "#E0A040"),
       ("install_app_or_remote_access", "Install app / remote access", "#5FA37A"), ("card_or_bank_details", "Card / bank details", "#C8675F"),
       ("personal_identity_info", "Personal identity info", "#9C82C4"), ("password_or_pin", "Password / PIN", "#8A8F98"),
       ("hand_over_card_or_device", "Hand over card / device", "#C9A227")]
pretty = lambda k: {"trai_sim_disconnection": "TRAI SIM disconnection", "kyc_update": "KYC update", "upi_payment": "UPI payment",
                    "pix_payment": "PIX payment", "malicious_apk": "Malicious APK", "sim_swap": "SIM swap"}.get(k, k.replace("_", " ").capitalize())

pairs = [json.loads(x) for l in LANGS for x in open(f"{REL}/{l}/meta/pairs.jsonl")]
cat_of = {p["fraud_type"]: p["super_category"] for p in pairs}
cnt = collections.Counter(p["fraud_type"] for p in pairs)
acts = collections.defaultdict(collections.Counter)
for p in pairs:
    acts[p["fraud_type"]][p["requested_action"]] += 1
cats = sorted(CAT, key=lambda c: -sum(cnt[t] for t in cat_of if cat_of[t] == c))

# ---------------------------------------------------------------- 1) taxonomy
rows = []
for c in cats:
    ts = sorted([t for t in cat_of if cat_of[t] == c], key=lambda t: -cnt[t])
    rows += [(c, t) for t in ts]
n = len(rows); gap = 0.8
y, yy = [], 0.0
for i, (c, t) in enumerate(rows):
    if i and rows[i - 1][0] != c: yy += gap
    y.append(yy); yy += 1
y = np.array(y)
fig = plt.figure(figsize=(7.2, 7.6)); ax = fig.add_axes([0.36, 0.08, 0.40, 0.86]); axn = fig.add_axes([0.79, 0.08, 0.16, 0.86], sharey=ax)
for i, (c, t) in enumerate(rows):
    left = 0
    for k, lab, col in ACT:
        w = acts[t][k] / cnt[t] * 100
        if w > 0:
            ax.barh(y[i], w, left=left, height=0.78, color=col, edgecolor="white", linewidth=0.6)
        left += w
    axn.barh(y[i], cnt[t], height=0.78, color=CAT[c][1], alpha=0.85, edgecolor="white", linewidth=0.6)
    axn.text(cnt[t] + 4, y[i], f"{cnt[t]}", va="center", fontsize=6.3, color=MUTED)
ax.set_yticks(y); ax.set_yticklabels([pretty(t) for _, t in rows], fontsize=7)
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Requested action (% of call pairs)", fontsize=7.5)
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
axn.set_xlabel("Call pairs", fontsize=7.5); axn.tick_params(axis="y", left=False, labelleft=False); axn.spines["left"].set_visible(False)
axn.set_xlim(0, max(cnt.values()) * 1.25); axn.tick_params(axis="x", labelsize=6.5); ax.tick_params(axis="x", labelsize=6.5)
for c in cats:                                                     # level 1: bracket + category label on the far left
    ii = [i for i, (cc, _) in enumerate(rows) if cc == c]; y0, y1 = y[ii[0]] - 0.4, y[ii[-1]] + 0.4
    xb = -0.62
    ax.plot([xb, xb], [y0, y1], color=CAT[c][1], lw=2.2, transform=ax.get_yaxis_transform(), clip_on=False)
    ax.text(xb - 0.03, (y0 + y1) / 2, f"{CAT[c][0]}\n({len(ii)} types, {sum(cnt[t] for _, t in [rows[i] for i in ii]):,} pairs)",
            transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.3, color=CAT[c][1], fontweight="bold")
h = [plt.Rectangle((0, 0), 1, 1, color=col) for _, _, col in ACT]
fig.legend(h, [lab for _, lab, _ in ACT], frameon=False, ncol=4, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.56, 0.01), handlelength=1.0, columnspacing=1.0)
fig.text(0.02, 0.975, "Fraud taxonomy: category → fraud type → what the caller asks for", fontsize=9.5, color=INK, va="top")
for ext in ("png", "pdf"):
    fig.savefig(f"{O}/fraud_taxonomy.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 2) similarity map coloured by category
def grams(s):
    s = " ".join(s.lower().split()); return [s[i:i + k] for k in (2, 3) for i in range(len(s) - k + 1)]
Ss = []
for l in LANGS:
    docs = collections.defaultdict(list)
    for s in SPLITS:
        for x in open(f"{REL}/{l}/{s}/annotations/calls.jsonl"):
            c = json.loads(x)
            if c["variant"] == "fraud":
                docs[c["fraud_type"]].append(grams(" ".join(t["text"] for t in c["turns"] if t["speaker"] == "caller")))
    types = sorted(docs); df = collections.Counter(g for k in types for d in docs[k] for g in set(d)); nd = sum(len(docs[k]) for k in types)
    keep = sorted(g for g, m in df.items() if m >= 10); vi = {g: i for i, g in enumerate(keep)}; idf = np.log(nd / np.array([df[g] for g in keep], float))
    def vec(d):
        v = np.zeros(len(vi))
        for g in d:
            j = vi.get(g)
            if j is not None: v[j] += 1
        v = np.log1p(v) * idf; return v / (np.linalg.norm(v) + 1e-12)
    C = np.stack([np.mean([vec(d) for d in docs[k]], 0) for k in types]); C /= np.linalg.norm(C, axis=1, keepdims=True)
    Ss.append((types, C @ C.T)); print(l, flush=True)
types = Ss[0][0]; S = np.mean([m for _, m in Ss], 0); D = 1 - S; k = len(types)
J = np.eye(k) - 1 / k; Bm = -0.5 * J @ (D ** 2) @ J; w, V = np.linalg.eigh(Bm); idx = np.argsort(w)[::-1][:2]
X = V[:, idx] * np.sqrt(np.maximum(w[idx], 0)); X = X / np.abs(X).max()


def hull(P):
    P = sorted(map(tuple, P))
    if len(P) < 3: return np.array(P)
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


fig, ax = plt.subplots(figsize=(8.8, 7.0))
for c in cats:
    ii = [i for i, t in enumerate(types) if cat_of[t] == c]; P = X[ii]; ctr = P.mean(0)
    Hh = hull(ctr + (P - ctr) * 1.0); Hh = ctr + (Hh - ctr) * 1.12 if len(Hh) >= 3 else Hh
    if False and len(Hh) >= 3:                                  # hulls overlap heavily: colour alone marks the category
        ax.add_patch(Polygon(Hh, closed=True, facecolor=CAT[c][1], alpha=0.07, edgecolor=CAT[c][1], lw=0.8, ls=(0, (3, 2)), joinstyle="round"))
    ax.scatter(P[:, 0], P[:, 1], s=[60 + cnt[types[i]] / 4 for i in ii], c=CAT[c][1], edgecolors="white", linewidths=0.9, zorder=3,
               label=f"{CAT[c][0]} ({len(ii)})")
ax.margins(x=0.10, y=0.08); ax.set_xticks([]); ax.set_yticks([]); fig.tight_layout(); fig.canvas.draw(); r = fig.canvas.get_renderer(); placed = []; segs = []; pts = [ax.transData.transform(p) for p in X]
for i in np.argsort(-np.array([cnt[t] for t in types])):
    best = None
    MAN = {"Customs courier": (0, 9, "center", "bottom"), "Digital arrest": (-4, 9, "right", "bottom"), "Card pickup courier": (-6, 2, "right", "bottom"),
           "Courier collection": (0, 9, "center", "bottom"), "Kidnapping": (0, 9, "center", "bottom"),
           "Extortion sextortion": (0, -9, "center", "top"), "Government impersonation": (-6, -9, "right", "top"),
           "TRAI SIM disconnection": (14, 9, "center", "bottom"), "Immigration embassy": (0, -9, "center", "top")}   # crowded top-right: hand-placed
    CANDS = ((6, 2, "left", "bottom"), (6, -2, "left", "top"), (-6, 2, "right", "bottom"), (-6, -2, "right", "top"),
                           (0, 8, "center", "bottom"), (0, -8, "center", "top"), (10, 9, "left", "bottom"), (-10, -9, "right", "top"),
                           (10, -9, "left", "top"), (-10, 9, "right", "bottom"), (0, 14, "center", "bottom"), (0, -14, "center", "top"),
                           (16, 0, "left", "center"), (-16, 0, "right", "center"), (14, 16, "left", "bottom"), (-14, -16, "right", "top"),
                           (14, -16, "left", "top"), (-14, 16, "right", "bottom"),
                           (0, 24, "center", "bottom"), (0, -24, "center", "top"), (22, 18, "left", "bottom"), (-22, -18, "right", "top"),
                           (22, -18, "left", "top"), (-22, 18, "right", "bottom"), (26, 0, "left", "center"), (-26, 0, "right", "center"),
                           (0, 34, "center", "bottom"), (0, -34, "center", "top"), (30, 26, "left", "bottom"), (-30, -26, "right", "top"),
                           (30, -26, "left", "top"), (-30, 26, "right", "bottom"), (38, 0, "left", "center"), (-38, 0, "right", "center"),
                           (0, 44, "center", "bottom"), (0, -44, "center", "top"))
    for dx, dy, ha, va in ((MAN[pretty(types[i])],) if pretty(types[i]) in MAN else CANDS):
        t = ax.annotate(pretty(types[i]), X[i], textcoords="offset points", xytext=(dx, dy), ha=ha, va=va, fontsize=10.5, color="#1F2937", zorder=4)
        bb = t.get_window_extent(r).expanded(1.08, 1.25)
        bbp = bb.expanded(1.0, 1.0); pad = 5
        axb = ax.get_window_extent(r)
        out = (bb.x0 < axb.x0 + 6) or (bb.x1 > axb.x1 - 6) or (bb.y0 < axb.y0 + 6) or (bb.y1 > axb.y1 - 6)   # keep labels inside the frame
        hit = 50 * out + sum(bb.overlaps(o) for o in placed) * 40 + 40 * sum((bbp.x0 - pad <= p[0] <= bbp.x1 + pad) and (bbp.y0 - pad <= p[1] <= bbp.y1 + pad)
                                                               for j, p in enumerate(pts) if j != i)
        P0 = np.array(pts[i]); P1 = np.array([P0[0] + dx * fig.dpi / 72, P0[1] + dy * fig.dpi / 72])     # this label's connector
        segp = [P0 + (P1 - P0) * u for u in np.linspace(0.15, 1.0, 12)] if abs(dx) + abs(dy) > 9 else []
        hit += 30 * sum(any(o.x0 <= q[0] <= o.x1 and o.y0 <= q[1] <= o.y1 for q in segp) for o in placed)   # my line crosses old text
        hit += 30 * sum(any(bb.x0 <= q[0] <= bb.x1 and bb.y0 <= q[1] <= bb.y1 for q in sg) for sg in segs)  # my text sits on old line
        if best is None or hit < best[0]:
            if best: best[1].remove()
            best = (hit, t, bb, dx, dy, segp)
        else:
            t.remove()
        if hit == 0 or pretty(types[i]) in MAN: break
    placed.append(best[2]); segs.append(best[5])
    ax.annotate("", X[i], textcoords="offset points", xytext=(best[3], best[4]), zorder=2,     # connector, drawn after placement
                arrowprops=dict(arrowstyle="-", lw=0.45, color="#9CA3AF", shrinkA=0, shrinkB=3.5))
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values(): sp.set_visible(True); sp.set_color("#374151"); sp.set_linewidth(0.9)   # full box frame   # no axis text: MDS axes carry no units
ax.legend(frameon=True, fontsize=11.5, loc="lower left", ncol=1, markerscale=1.3, handletextpad=0.4, borderpad=0.8,
          title="Fraud category", title_fontsize=12, alignment="left", facecolor="white", edgecolor="#E5E7EB", framealpha=1.0)
for ext in ("png", "pdf"):
    fig.savefig(f"{O}/fraud_type_map_taxonomy.{ext}", dpi=300, bbox_inches="tight")
within = {CAT[c][0]: round(float(np.mean([S[i, j] for i in range(k) for j in range(k) if i != j and cat_of[types[i]] == c and cat_of[types[j]] == c])), 3) for c in cats}
between = round(float(np.mean([S[i, j] for i in range(k) for j in range(k) if cat_of[types[i]] != cat_of[types[j]]])), 3)
json.dump({"pairs_per_type": dict(cnt), "category_of": cat_of, "actions": {t: dict(v) for t, v in acts.items()},
           "within_category_similarity": within, "between_category_similarity": between}, open(f"{O}/fraud_taxonomy.json", "w"), indent=1)
print("within", within, "between", between)
