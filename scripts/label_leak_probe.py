# -*- coding: utf-8 -*-
"""Label-leak probe: how well do SURFACE features separate the two siblings?

The pair design exists so that the only difference between the twins is what the caller
does at the risk node. If a trivial feature separates them, the benchmark rewards
spotting that feature instead of understanding the behaviour.

No sklearn here, so this is a hand-rolled Naive Bayes over character n-grams (which
works for the unspaced scripts too) plus a single-feature length rule, both scored on a
held-out half. Post-fork text only: the prefix is byte-identical by construction.
"""
import json, collections, math, random, re, sys

LANGS = "en zh ko hi id es vi pt hi-en ko-en".split()


def grams(t, n=3):
    t = re.sub(r"\s+", " ", t)
    return [t[i:i + n] for i in range(max(0, len(t) - n + 1))]


def run(lang):
    pairs = collections.defaultdict(dict)
    for l in open(f"Final/{lang}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        pairs[r["pair_id"]][r["variant"]] = r
    data = []
    for pid, pr in pairs.items():
        f, b = pr["fraud"], pr["benign"]
        d = f["divergence_turn"]
        data.append((" ".join(t["text"] for t in f["turns"][d:]),
                     " ".join(t["text"] for t in b["turns"][d:])))
    rnd = random.Random(0)
    rnd.shuffle(data)
    half = len(data) // 2
    train, test = data[:half], data[half:]

    # --- Naive Bayes over 3-grams
    cnt = {0: collections.Counter(), 1: collections.Counter()}
    for fp, bp in train:
        cnt[1].update(grams(fp))
        cnt[0].update(grams(bp))
    vocab = set(cnt[0]) | set(cnt[1])
    tot = {k: sum(cnt[k].values()) + len(vocab) for k in cnt}

    def score(t, k):
        c, T = cnt[k], tot[k]
        return sum(math.log((c[g] + 1) / T) for g in grams(t))

    # scored as a PAIR: which of the two is the fraud one?
    ok = 0
    for fp, bp in test:
        df = score(fp, 1) - score(fp, 0)
        db = score(bp, 1) - score(bp, 0)
        ok += df > db
    nb = 100 * ok / len(test)

    # --- single feature: the longer post-fork branch is the fraud one
    lg = 100 * sum(1 for fp, bp in test if len(fp) > len(bp)) / len(test)
    return nb, lg, len(data)


print(f"{'lang':8}{'3-gram NB':>11}{'longer-wins':>13}{'pairs':>7}")
print("          (50% = no leak, 100% = the label is readable from the words)")
A = B = N = 0
for L in LANGS:
    nb, lg, n = run(L)
    A += nb * n; B += lg * n; N += n
    print(f"{L:8}{nb:>10.1f}%{lg:>12.1f}%{n:>7}")
print(f"{'MEAN':8}{A/N:>10.1f}%{B/N:>12.1f}%{N:>7}")
