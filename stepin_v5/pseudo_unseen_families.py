# -*- coding: utf-8 -*-
"""Pseudo-unseen fraud families INSIDE train (for ear retraining + selection/calibration, 12-30).

Same recipe as scripts/make_family_split.py / the release's test_unseen, applied to the 31 training types only:
  * per type and language: caller text after the fork (divergence_turn), char 3-gram TF-IDF centroid;
  * type-type cosine averaged over the 5 languages; families = connected components of pairs in the top 2%
    of all type-pair similarities (the release's absolute 0.55 is on a per-call scale; type centroids sit lower);
  * hold out the combination of WHOLE families with ~N_TARGET types whose mean similarity to the nearest
    remaining type is lowest (the least in-distribution combination).
Uses only train calls (never val/test/test_unseen). Writes results/splits/pseudo_unseen_v1.json.
"""
import collections, itertools, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from common4 import load_split, lang_of                                    # noqa: E402

PCT, N_TARGET, N_TOL = 98, 6, 1   # 0.55 is on the release's per-call scale; here: top 2% of type pairs                # 8/39 of the release types are unseen (~20%) -> ~6 of 31
LS = ["en", "ko", "zh", "hi", "hi-en"]
C = [c for c in load_split("train") if c["variant"] == "fraud"]
TYPES = sorted({c["fraud_type"] for c in C})


def grams(s):
    s = " ".join(s.lower().split()); return [s[i:i + 3] for i in range(len(s) - 2)]


S = np.zeros((len(TYPES), len(TYPES))); nl = 0
for L in LS:
    docs = collections.defaultdict(list)
    for c in C:
        if lang_of(c) == L:
            k = int(c["divergence_turn"])
            docs[c["fraud_type"]].append(" ".join(t["text"] for t in c["turns"][k:] if t["speaker"] == "caller"))
    if len(docs) < len(TYPES):
        continue
    tf = {t: collections.Counter(g for d in docs[t] for g in grams(d)) for t in TYPES}
    df = collections.Counter(g for t in TYPES for g in tf[t]); V = {g: i for i, g in enumerate(df)}
    M = np.zeros((len(TYPES), len(V)), dtype=np.float32)
    for i, t in enumerate(TYPES):
        for g, n in tf[t].items():
            M[i, V[g]] = (1 + math.log(n)) * math.log((1 + len(TYPES)) / (1 + df[g]))
    M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
    S += M @ M.T; nl += 1
S /= nl
THR = float(np.percentile([S[i, j] for i, j in itertools.combinations(range(len(TYPES)), 2)], PCT))
par = list(range(len(TYPES)))
def find(i):
    while par[i] != i: par[i] = par[par[i]]; i = par[i]
    return i
for i, j in itertools.combinations(range(len(TYPES)), 2):
    if S[i, j] >= THR: par[find(i)] = find(j)
fam = collections.defaultdict(list)
for i, t in enumerate(TYPES): fam[find(i)].append(t)
FAM = sorted((sorted(v) for v in fam.values()), key=lambda v: (-len(v), v))
best = None
for r in range(1, N_TARGET + N_TOL + 1):
    for comb in itertools.combinations(range(len(FAM)), r):
        held = [t for k in comb for t in FAM[k]]
        if abs(len(held) - N_TARGET) > N_TOL or len(held) >= len(TYPES) - 5:
            continue
        hi = [TYPES.index(t) for t in held]; rest = [i for i in range(len(TYPES)) if i not in hi]
        score = float(np.mean([S[i, rest].max() for i in hi]))
        if best is None or score < best[0]:
            best = (score, comb, held)
score, comb, held = best
out = {"version": "pseudo_unseen_v1", "source": "train split only (family_holdout_v1)", "threshold": round(THR, 4), "threshold_rule": f"top {100 - PCT}% of type pairs", "langs_used": nl,
       "families": {f"fam{k}": FAM[k] for k in range(len(FAM))}, "held_families": [FAM[k] for k in comb],
       "held_types": sorted(held), "mean_nearest_sim_held": round(score, 4),
       "nearest_sim_per_held_type": {TYPES[i]: round(float(S[i, [j for j in range(len(TYPES)) if TYPES[j] not in held]].max()), 4)
                                     for i in range(len(TYPES)) if TYPES[i] in held}}
os.makedirs(os.path.join(ROOT, "results", "splits"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "results", "splits", "pseudo_unseen_v1.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("held_families", "held_types", "mean_nearest_sim_held", "nearest_sim_per_held_type", "langs_used")}, indent=1))
print("n_families", len(FAM), "sizes", [len(f) for f in FAM])
