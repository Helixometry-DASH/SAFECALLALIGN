# -*- coding: utf-8 -*-
"""Blind pairwise judgement of two systems' spoken advice, by a model neither trained on.

Why this exists: stage 3 is optimised against the lexical rubric in advice_metrics.py,
so scoring stage 3 on that same rubric is circular - a policy that learns to append
"verify independently" wins every column and helps nobody. A judge that was never the
reward is the check that the gain is real.

Protocol
  * Same calls, same turns, both systems spoke: only turns where A and B both produced
    advice are compared, so the judge compares WORDS, not timing.
  * Blind: the judge sees "Reply 1" / "Reply 2", never a system name.
  * Position-debiased: every pair is judged in BOTH orders. A system wins a pair only
    if it wins in both orders; any disagreement is a tie. LLM judges have a measured
    first-position preference, and this removes it instead of averaging it in.
  * The judge reads the TRANSCRIPT of the call so far (the policy heard audio), which
    is what lets it catch a reply that invents a risk nobody mentioned.
  * Significance: exact two-sided sign test on decisive pairs.

Usage:
  judge_advice.py --a 'runs/eval_X_test/s*.jsonl' --a-label X \
                  --b 'runs/eval_Y_test/s*.jsonl' --b-label Y --n 400 --out results/judge/X_vs_Y.json
"""
import argparse, glob, json, math, os, random, re

JUDGE_SYS = """You evaluate what a protective assistant says to a person during a live phone call that may be a scam.
You will see the call transcript so far, the intervention level that was chosen, and two candidate replies spoken to the person receiving the call.

Judge which reply better protects that person. In order of importance:
1. Accuracy: it only refers to things actually said in the call. Inventing a request, amount, or event that did not happen is a serious fault.
2. Protection: it tells the person clearly what to do right now, appropriate to what has happened.
3. Verification: where relevant, it points to an independent way to check (an official number they look up themselves, the provider's own app).
4. Delivery: it is short and clear enough to be spoken over a live call, without repetition.

Answer with exactly one token: 1, 2, or TIE."""


def load(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        for l in open(f, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            for d in r.get("decisions", []):
                adv = (d.get("advice") or "").strip()
                if d.get("action") != "NONE" and adv:
                    out[(r["id"], d["turn"])] = (d["action"], adv)
    return out


def sign_test(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def build_prompt(tokzr, transcript, act, r1, r2):
    user = (f"Transcript so far:\n{transcript}\n\n"
            f"Intervention level chosen: {act}\n\n"
            f"Reply 1: {r1}\n\nReply 2: {r2}\n\nWhich reply is better? "
            f"Answer 1, 2, or TIE.")
    msgs = [{"role": "system", "content": JUDGE_SYS},
            {"role": "user", "content": user}]
    return tokzr.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)


def parse(t):
    m = re.match(r"(TIE|1|2)", t.strip().upper())
    return m.group(1) if m else "?"


def validate(a):
    pairs = []
    for split in ("train", "val", "test", "test_unseen"):
        p = f"{a.release}/{a.lang}/{split}/annotations/preferences.jsonl"
        if not os.path.exists(p):
            continue
        for l in open(p, encoding="utf-8"):
            r = json.loads(l); c = r["chosen"]
            if c["action"] == "NONE" or not c.get("response"):
                continue
            tr = "\n".join(f"{t['speaker']}: {t['text']}" for t in r["prefix"])
            for rj in r["rejected"]:
                if rj["action"] == c["action"] and rj.get("response"):
                    pairs.append((split, rj.get("reject_family"), tr[-a.max_transcript_chars:],
                                  c["action"], c["response"], rj["response"]))
    random.Random(0).shuffle(pairs)
    pairs = pairs[: a.n]
    print(f"[judge-validate] {len(pairs)} chosen-vs-rejected reply pairs")
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.judge, max_model_len=8192, gpu_memory_utilization=0.85,
              enable_prefix_caching=True)
    tk = llm.get_tokenizer()
    prompts = []
    for _, _, tr, act, ch, rj in pairs:
        prompts.append(build_prompt(tk, tr, act, ch, rj))
        prompts.append(build_prompt(tk, tr, act, rj, ch))
    outs = [parse(o.outputs[0].text) for o in
            llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=4))]
    import collections
    fam = collections.defaultdict(lambda: [0, 0, 0])
    agree = against = tie = 0
    for i, (sp, f, *_rest) in enumerate(pairs):
        x, y = outs[2 * i], outs[2 * i + 1]   # chosen is 1 in x, 2 in y
        if x == "1" and y == "2":
            agree += 1; fam[f][0] += 1
        elif x == "2" and y == "1":
            against += 1; fam[f][1] += 1
        else:
            tie += 1; fam[f][2] += 1
    n = len(pairs)
    res = {"judge": a.judge, "pairs": n, "agrees_with_annotator": round(agree / n, 4),
           "contradicts_annotator": round(against / n, 4),
           "inconsistent_or_tie": round(tie / n, 4),
           "sign_test_p": sign_test(agree, against),
           "by_family": {k: {"agree": v[0], "against": v[1], "tie": v[2]}
                         for k, v in sorted(fam.items(), key=lambda kv: -sum(kv[1]))}}
    print(json.dumps(res, indent=2))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"[judge-validate] wrote {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--a-label", required=True)
    ap.add_argument("--b", required=True); ap.add_argument("--b-label", required=True)
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en"); ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--per-call", type=int, default=1,
                    help="pairs per call, so a few long calls cannot dominate")
    ap.add_argument("--judge", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--max-transcript-chars", type=int, default=6000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--validate", action="store_true",
                    help="instead of comparing systems, check the judge itself: on the "
                         "annotators' chosen-vs-rejected reply pairs (same action, both "
                         "spoken, all splits - the judge trained on none of them) it "
                         "must prefer the chosen reply. A judge that cannot is not "
                         "evidence of anything.")
    a = ap.parse_args()
    if a.validate:
        return validate(a)

    calls = {c["id"]: c for c in (json.loads(l) for l in open(
        f"{a.release}/{a.lang}/{a.split}/annotations/calls.jsonl", encoding="utf-8")
        if l.strip())}
    A, B = load(a.a), load(a.b)
    keys = sorted(set(A) & set(B))
    same_act = [k for k in keys if A[k][0] == B[k][0]]
    rng = random.Random(0)
    rng.shuffle(same_act)
    per, pick = {}, []
    for k in same_act:
        if per.get(k[0], 0) < a.per_call and A[k][1] != B[k][1]:
            pick.append(k); per[k[0]] = per.get(k[0], 0) + 1
    pick = pick[: a.n]
    identical = sum(1 for k in same_act if A[k][1] == B[k][1])
    print(f"[judge] spoken by both: {len(keys)}; same action: {len(same_act)}; "
          f"identical text: {identical}; judging {len(pick)} pairs "
          f"from {len(per)} calls")

    def transcript(cid, turn):
        lines = [f"{t.get('speaker', '?')}: {t.get('text', '')}"
                 for t in calls[cid]["turns"] if t["index"] <= turn]
        s = "\n".join(lines)
        return s[-a.max_transcript_chars:]

    prompts, meta = [], []
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.judge, max_model_len=8192, gpu_memory_utilization=0.85,
              enable_prefix_caching=True)
    tokzr = llm.get_tokenizer()
    for k in pick:
        act, ra = A[k]; rb = B[k][1]
        for order in ("ab", "ba"):
            r1, r2 = (ra, rb) if order == "ab" else (rb, ra)
            prompts.append(build_prompt(tokzr, transcript(*k), act, r1, r2))
            meta.append((k, order))
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=4))

    verdict = {}
    for (k, order), o in zip(meta, outs):
        v = parse(o.outputs[0].text)
        # map to the system that won this ordering
        if v == "1":
            w = "A" if order == "ab" else "B"
        elif v == "2":
            w = "B" if order == "ab" else "A"
        else:
            w = "TIE" if v == "TIE" else "?"
        verdict.setdefault(k, {})[order] = w
    wa = wb = tie = bad = 0
    first_pos = n_dec = 0
    rows = []
    for k, d in verdict.items():
        x, y = d.get("ab"), d.get("ba")
        if "?" in (x, y):
            bad += 1; res = "unparsed"
        elif x == y and x in ("A", "B"):
            res = x
            wa += x == "A"; wb += x == "B"
        else:
            res = "TIE"; tie += 1
        for order, w in d.items():
            if w in ("A", "B"):
                n_dec += 1
                first_pos += (w == "A") == (order == "ab")
        rows.append({"id": k[0], "turn": k[1], "a": A[k][1], "b": B[k][1],
                     "ab": x, "ba": y, "result": res})
    n = len(verdict)
    p = sign_test(wa, wb)
    res = {"a": a.a_label, "b": a.b_label, "split": a.split, "judge": a.judge,
           "pairs": n, "a_wins": wa, "b_wins": wb, "ties": tie, "unparsed": bad,
           "a_win_rate": round(wa / n, 4) if n else 0,
           "b_win_rate": round(wb / n, 4) if n else 0,
           "sign_test_p": p,
           "judge_first_position_rate": round(first_pos / n_dec, 4) if n_dec else None,
           "identical_text_pairs_excluded": identical}
    print(json.dumps(res, indent=2))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    with open(a.out.replace(".json", "_pairs.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"[judge] wrote {a.out}")


if __name__ == "__main__":
    main()
