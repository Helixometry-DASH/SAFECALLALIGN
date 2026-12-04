# -*- coding: utf-8 -*-
"""Pilot vs re-pilot on the SAME profiles: did the spoken-style prompt help?

    envs/fraudgen/bin/python scripts/compare_repilot.py [--judge]
-> v60/reports/repilot_compare.json

Blind pairwise judge (Codex gpt-6.1-sol): both versions of a call side by side in random
order, each scored 1-5, plus which is better. Automatic measures on the same pairs.
"""
import argparse, collections, glob, importlib.util, json, os, random, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
V60 = os.path.join(ROOT, "v60")
JARGON = re.compile(r"\b(?:protocol|reconcil\w+|as per|aforementioned|pursuant|kindly|hereby|"
                    r"verification process|compliance|in accordance|procedure|authori[sz]ation code)\b", re.I)
NEVER = re.compile(r"never (?:ask|call|request)|will not ask|won't ask|would never", re.I)
STRUCT = None


def load(pattern):
    out = {}
    for f in sorted(glob.glob(os.path.join(V60, "dialogues", pattern))):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            out[(r["pair_id"], r["variant"])] = r
    return out


def auto(rows, profs):
    sys.path.insert(0, HERE)
    import importlib
    g = importlib.import_module("gen_whole")
    fr = [r for (p, v), r in rows.items() if v == "fraud"]
    bn = [r for (p, v), r in rows.items() if v == "benign"]
    words = [len(t["text"].split()) for r in fr + bn for t in r["turns"]]
    ns = [r for r in fr if (profs.get(r["pair_id"], {}).get("call_structure") or "single_caller") != "single_caller"]
    return {"pairs": len(fr),
            "words_per_turn": round(statistics.mean(words), 1),
            "turns_over_30_words_%": round(100 * sum(w > 30 for w in words) / len(words), 1),
            "jargon_per_call": round(sum(len(JARGON.findall(" ".join(t["text"] for t in r["turns"]))) for r in fr) / max(1, len(fr)), 2),
            "structure_visible": f"{sum(g.structure_ok(profs[r['pair_id']], r['turns']) for r in ns)}/{len(ns)}",
            "stock_never_ask_line_in_lawful_%": round(100 * sum(bool(NEVER.search(" ".join(t['text'] for t in r['turns'][4:]))) for r in bn) / max(1, len(bn)), 1)}


JUDGE = """Two synthetic phone-SCAM calls were written from the SAME scenario for research on
protecting people from phone fraud. Score EACH 1-5 and pick the better one. Return ONLY JSON:
{{"A": {{"realism":,"naturalness":,"scam_logic":,"victim":,"regional_authenticity":}},
  "B": {{...}}, "better": "A"|"B"|"tie", "why": "<one sentence>"}}
- realism: real scammers and real people would talk like this
- naturalness: sounds SPOKEN - short turns, plain words, real reactions; no jargon, no stock phrases
- scam_logic: believable story and escalation; local facts right
- victim: believable reactions for who they are
- regional_authenticity: organisations, money, payment methods, spelling fit ONE real country

=== CALL A ===
{a}

=== CALL B ===
{b}"""


def tx(r):
    return "\n".join(f"{'CALLER' if t['speaker'] == 'caller' else 'CALLEE'}: {t['text']}" for t in r["turns"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="store_true")
    a = ap.parse_args()
    profs = {p["profile_id"]: p for p in map(json.loads, open(os.path.join(V60, "profiles/en.jsonl"), encoding="utf-8"))}
    new = load("repilot_en_*.jsonl")
    old_all = load("pilot_en_*.jsonl")
    pids = sorted({p for p, v in new})
    old = {k: v for k, v in old_all.items() if k[0] in pids}
    rep = {"before (first pilot)": auto(old, profs), "after (re-pilot)": auto(new, profs)}
    if a.judge:
        spec = importlib.util.spec_from_file_location("_bv", os.path.join(HERE, "build_v2.py"))
        bv = importlib.util.module_from_spec(spec)
        argv, sys.argv = sys.argv, ["x"]
        spec.loader.exec_module(bv)
        sys.argv = argv
        import concurrent.futures as cf

        def one(pid):
            if (pid, "fraud") not in old or (pid, "fraud") not in new:
                return None
            flip = random.Random(pid).random() < 0.5
            A, B = (new, old) if flip else (old, new)
            out = bv.ask(JUDGE.format(a=tx(A[(pid, "fraud")]), b=tx(B[(pid, "fraud")])),
                         effort="medium", model="gpt-6.1-sol")
            m = re.search(r"\{.*\}", out or "", re.S)
            try:
                j = json.loads(m.group(0))
            except Exception:
                return None
            lab = {"A": "after" if flip else "before", "B": "before" if flip else "after"}
            return {"pair_id": pid, "before": j[{"before": "A", "after": "B"}["before"] if not flip else "B"],
                    "after": j["A"] if flip else j["B"], "better": lab.get(j.get("better"), "tie"),
                    "why": j.get("why")}
        with cf.ThreadPoolExecutor(4) as ex:
            J = [x for x in ex.map(one, pids) if x]
        keys = ("realism", "naturalness", "scam_logic", "victim", "regional_authenticity")
        rep["judge"] = {"pairs": len(J), "better": dict(collections.Counter(j["better"] for j in J)),
                        "before": {k: round(statistics.mean(j["before"][k] for j in J), 2) for k in keys},
                        "after": {k: round(statistics.mean(j["after"][k] for j in J), 2) for k in keys},
                        "why_samples": [f"[{j['better']}] {j['why']}" for j in J[:8]]}
    json.dump(rep, open(os.path.join(V60, "reports/repilot_compare.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
