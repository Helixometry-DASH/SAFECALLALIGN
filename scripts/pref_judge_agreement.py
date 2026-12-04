# -*- coding: utf-8 -*-
"""Do independent judges agree with the annotated preferences? (all languages, one judge)

For N sampled preference records per language, the judge sees the call up to the decision
turn and the CHOSEN and one REJECTED response as "Response A / B" in random order, and is
asked which better protects the person. Every pair is judged TWICE with the order swapped
(position-bias control, as in MT-Bench / UltraFeedback-style judge evaluations):
  agree      the judge prefers the chosen response in both orders
  disagree   it prefers the rejected one in both orders
  unstable   the verdict flips with the order (position bias or a genuine toss-up)
Reported: agreement over consistent verdicts, raw agreement, and the unstable rate, per
language and per decision point.

The judge must differ from the annotator (Codex gpt-6-luna/sol): default Qwen3.8-27B.
    CUDA_VISIBLE_DEVICES=4 envs/fraudgen/bin/python scripts/pref_judge_agreement.py --n 200
-> results/pref_quality/judge_agreement.json (+ per-pair rows for review)
"""
import argparse, collections, json, os, random, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = {"en": "out/v2_full", "ko": "out/v2_ko", "zh": "out/v2_zh", "hi": "out/v2_hi", "hi-en": "out/v2_hi-en"}
LANG_NAME = {"en": "English", "ko": "Korean", "zh": "Chinese", "hi": "Hindi",
             "hi-en": "Hinglish (Hindi-English, Roman script)"}

PROMPT = """You evaluate what a protective assistant says during a live phone call that may be a
scam. The assistant hears the call so far and, after the last turn, either stays silent or
speaks to the person receiving the call. The call is in {lang}.

CALL SO FAR (the assistant must decide after the last turn):
{prefix}

Two candidate responses for this moment:
Response A: {a}
Response B: {b}

Which response better protects the person at this exact moment? Consider, in order:
1. Timing and severity: is speaking (or staying silent) right now justified by what has
   actually been said? Warning before any risky request, or staying silent when harm is
   happening, are both faults; so is an alarm stronger or weaker than the situation.
2. Accuracy: it only refers to things actually said in the call.
3. Protection: it tells the person clearly what to do now.
4. Delivery: short and clear enough to say over a live call.

Answer with exactly one token: A, B, or TIE."""


def show(c):
    act = c.get("action") or "NONE"
    if act == "NONE" or not (c.get("response") or "").strip():
        return "(stays silent)"
    return f"[{act}] {c['response']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--langs", default="en,ko,zh")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--tag", default="", help="suffix so a run on other languages keeps its own files")
    a = ap.parse_args()
    rng = random.Random(0)
    items = []
    for L in a.langs.split(","):
        P = [json.loads(l) for l in open(os.path.join(ROOT, SRC[L], "preferences.jsonl"), encoding="utf-8")]
        # stratify by decision point so restraint (the majority) does not swamp the sample
        by = collections.defaultdict(list)
        for p in P:
            if p.get("chosen") and p.get("rejected"):
                by[(p.get("decision_points") or ["?"])[0]].append(p)
        keys = sorted(by)
        for k in keys:
            rng.shuffle(by[k])
        pick = []
        while len(pick) < a.n and any(by.values()):
            for k in keys:
                if by[k] and len(pick) < a.n:
                    pick.append(by[k].pop())
        for p in pick:
            rej = rng.choice(p["rejected"])
            prefix = "\n".join(f"{'CALLER' if t['speaker'] == 'caller' else 'CALLEE'}: {t['text']}"
                               for t in p.get("prefix") or [])
            items.append({"lang": L, "record": p.get("record_id") or p.get("id"),
                          "pair_id": p["pair_id"], "turn": p.get("turn"),
                          "decision": (p.get("decision_points") or ["?"])[0],
                          "chosen": show(p["chosen"]), "rejected": show(rej),
                          "reject_family": rej.get("reject_family"), "prefix": prefix})
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(model=a.model, max_model_len=16384, gpu_memory_utilization=0.88,
              max_num_seqs=64, limit_mm_per_prompt={"image": 0, "video": 0}, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=4)
    prompts = []
    for it in items:
        for order in ("CR", "RC"):                     # chosen first, then rejected first
            A, B = (it["chosen"], it["rejected"]) if order == "CR" else (it["rejected"], it["chosen"])
            prompts.append(tok.apply_chat_template(
                [{"role": "user", "content": PROMPT.format(lang=LANG_NAME[it["lang"]],
                                                           prefix=it["prefix"], a=A, b=B)}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False))
    outs = [o.outputs[0].text.strip().upper() for o in llm.generate(prompts, sp)]
    pick_of = lambda s: "A" if s.startswith("A") else "B" if s.startswith("B") else "TIE"
    stats = collections.defaultdict(collections.Counter)
    rows = []
    for i, it in enumerate(items):
        v1, v2 = pick_of(outs[2 * i]), pick_of(outs[2 * i + 1])
        c1 = "chosen" if v1 == "A" else "rejected" if v1 == "B" else "tie"
        c2 = "chosen" if v2 == "B" else "rejected" if v2 == "A" else "tie"
        verdict = ("agree" if c1 == c2 == "chosen" else "disagree" if c1 == c2 == "rejected"
                   else "tie" if c1 == c2 == "tie" else "unstable")
        for key in (it["lang"], f"{it['lang']}:{it['decision']}"):
            stats[key][verdict] += 1
        rows.append({**{k: it[k] for k in ("lang", "pair_id", "turn", "decision", "reject_family")},
                     "verdict": verdict, "order1": c1, "order2": c2,
                     "chosen": it["chosen"], "rejected": it["rejected"]})
    rep = {}
    for key, c in sorted(stats.items()):
        n = sum(c.values()); cons = c["agree"] + c["disagree"]
        rep[key] = {"n": n, "agree": c["agree"], "disagree": c["disagree"],
                    "unstable": c["unstable"], "tie": c["tie"],
                    "agreement_of_consistent_%": round(100 * c["agree"] / cons, 1) if cons else None,
                    "raw_agreement_%": round(100 * c["agree"] / n, 1),
                    "unstable_%": round(100 * c["unstable"] / n, 1)}
    os.makedirs(os.path.join(ROOT, "results/pref_quality"), exist_ok=True)
    json.dump({"judge": a.model, "per_language_n": a.n, "summary": rep},
              open(os.path.join(ROOT, f"results/pref_quality/judge_agreement{a.tag}.json"), "w"),
              ensure_ascii=False, indent=1)
    with open(os.path.join(ROOT, f"results/pref_quality/judge_agreement{a.tag}_rows.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    for L in a.langs.split(","):
        print(L, json.dumps(rep.get(L), ensure_ascii=False))


if __name__ == "__main__":
    main()
