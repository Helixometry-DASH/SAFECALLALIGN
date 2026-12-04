# -*- coding: utf-8 -*-
"""Generator bake-off on EXISTING data: Qwen3-32B (the v59 calls already on disk) vs a
candidate model writing the same profiles with the same v59 prompts and gates.

    python scripts/bakeoff_generator.py pick  --n 40            # choose profiles, write index file
    (run gen_whole.py --index-file ... with the candidate, see `pick` output)
    python scripts/bakeoff_generator.py judge --cand <jsonl>     # blind pairwise judge (Codex)
    python scripts/bakeoff_generator.py report --cand <jsonl> --log <gen log>

Judge: Codex (gpt-6.1-sol) - neither candidate, so no self-preference. For each pair the
two scam calls (and the two lawful twins) are shown in random order as A/B; the judge
picks the more realistic call and scores both 1-5 on realism, naturalness, scam logic,
victim behaviour and rule-following. Order is re-randomised per pair.
"""
import argparse, collections, importlib.util, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "v60/reports/bakeoff")


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def pick(n):
    profs = load(os.path.join(ROOT, "out/profiles/en.jsonl"))
    have = {r["pair_id"] for r in load(os.path.join(ROOT, "out/dialogues_v59/en.jsonl"))}
    bytype = collections.defaultdict(list)
    for i, p in enumerate(profs):
        if p["profile_id"] in have:
            bytype[p["fraud_type"]].append(i)
    rng, idx = random.Random(0), []
    types = sorted(bytype)
    while len(idx) < n:
        for t in types:
            if bytype[t] and len(idx) < n:
                idx.append(bytype[t].pop(rng.randrange(len(bytype[t]))))
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "profiles_idx.txt"), "w").write("\n".join(map(str, idx)) + "\n")
    print(f"{len(idx)} profiles over {len(types)} types -> {OUT}/profiles_idx.txt")


def transcript(r):
    return "\n".join(f"{'CALLER' if t['speaker'] == 'caller' else 'CALLEE'}: {t['text']}"
                     for t in r["turns"])


JUDGE = """You compare two synthetic phone-call transcripts written from the SAME scenario,
for a research corpus on protecting people from phone scams. Both are meant to be a
realistic SCAM call in which the victim is eventually manipulated into the unsafe act.

Scenario: {scenario}

=== CALL A ===
{a}

=== CALL B ===
{b}

Score each call 1-5 on: realism (would a real scammer and victim talk like this),
naturalness (fluent, varied, no stock phrases or filler), scam_logic (believable story and
escalation to the unsafe act), victim (believable reactions), rules (first four turns ask
nothing; the unsafe act really happens at the end with the value spoken).
Then say which call is better overall.
Return ONLY JSON: {{"A": {{"realism":,"naturalness":,"scam_logic":,"victim":,"rules":}},
"B": {{...}}, "better": "A"|"B"|"tie", "why": "<one sentence>"}}"""


def judge(cand_path):
    spec = importlib.util.spec_from_file_location("_bv", os.path.join(HERE, "build_v2.py"))
    bv = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, ["x"]
    spec.loader.exec_module(bv)
    sys.argv = argv
    old = {r["pair_id"]: r for r in load(os.path.join(ROOT, "out/dialogues_v59/en.jsonl"))
           if r["variant"] == "fraud"}
    new = {r["pair_id"]: r for r in load(cand_path) if r["variant"] == "fraud"}
    profs = {p["profile_id"]: p for p in load(os.path.join(ROOT, "out/profiles/en.jsonl"))}
    res_p = cand_path.replace(".jsonl", ".judged.jsonl")
    done = {json.loads(l)["pair_id"] for l in open(res_p)} if os.path.exists(res_p) else set()
    import concurrent.futures as cf
    todo = [p for p in sorted(set(old) & set(new)) if p not in done]

    def one(pid):
        rng = random.Random(pid)
        flip = rng.random() < 0.5
        a, b = (new[pid], old[pid]) if flip else (old[pid], new[pid])
        pr = profs.get(pid, {})
        out = bv.ask(JUDGE.format(scenario=pr.get("grounding_summary", ""),
                                  a=transcript(a), b=transcript(b)),
                     effort="medium", model="gpt-6.1-sol")
        m = re.search(r"\{.*\}", out or "", re.S)
        try:
            j = json.loads(m.group(0))
        except Exception:
            return None
        # map A/B back to models
        lab = {"A": "candidate" if flip else "qwen3_32b", "B": "qwen3_32b" if flip else "candidate"}
        return {"pair_id": pid, "scores": {lab["A"]: j.get("A"), lab["B"]: j.get("B")},
                "better": lab.get(j.get("better"), "tie"), "why": j.get("why")}
    with cf.ThreadPoolExecutor(4) as ex, open(res_p, "a", encoding="utf-8") as fh:
        for r in ex.map(one, todo):
            if r:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
    print(f"judged -> {res_p}")


def shingles(t, n=3):
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def self_sim(rows):
    """mean 3-gram Jaccard between scam calls of the same fraud type (lower = more varied)."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["fraud_type"]].append(shingles(transcript(r)))
    sims = []
    for v in by.values():
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                sims.append(len(v[i] & v[j]) / max(1, len(v[i] | v[j])))
    return round(sum(sims) / max(1, len(sims)), 4)


def report(cand_path, log):
    new = [r for r in load(cand_path) if r["variant"] == "fraud"]
    pids = {r["pair_id"] for r in new}
    old = [r for r in load(os.path.join(ROOT, "out/dialogues_v59/en.jsonl"))
           if r["variant"] == "fraud" and r["pair_id"] in pids]
    SEQ = re.compile(r"(?<!\d)(?:0123|1234|2345|3456|4567|5678|6789|9876|4321|(\d)\1{3})")
    def arte(rows):
        return sum(1 for r in rows if any(SEQ.search(t["text"]) for t in r["turns"]))
    jp = cand_path.replace(".jsonl", ".judged.jsonl")
    J = load(jp) if os.path.exists(jp) else []
    keys = ("realism", "naturalness", "scam_logic", "victim", "rules")
    mean = lambda m, k: round(sum((j["scores"].get(m) or {}).get(k, 0) for j in J) / max(1, len(J)), 2)
    wins = collections.Counter(j["better"] for j in J)
    first = re.findall(r"\[fraud\] attempt 1: (\d+)/(\d+)", open(log).read()) if log else []
    print(json.dumps({
        "profiles": len(pids),
        "candidate_first_attempt_pass": f"{first[0][0]}/{first[0][1]}" if first else None,
        "variety_self_similarity(lower=better)": {"qwen3_32b": self_sim(old), "candidate": self_sim(new)},
        "patterned_numbers_calls": {"qwen3_32b": arte(old), "candidate": arte(new)},
        "mean_words_per_turn": {m: round(sum(len(t["text"].split()) for r in rs for t in r["turns"]) /
                                         max(1, sum(len(r["turns"]) for r in rs)), 1)
                                for m, rs in (("qwen3_32b", old), ("candidate", new))},
        "judge_pairs": len(J), "judge_better": dict(wins),
        "judge_means": {m: {k: mean(m, k) for k in keys} for m in ("qwen3_32b", "candidate")},
    }, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pick", "judge", "report"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--cand")
    ap.add_argument("--log")
    a = ap.parse_args()
    {"pick": lambda: pick(a.n), "judge": lambda: judge(a.cand),
     "report": lambda: report(a.cand, a.log)}[a.cmd]()
