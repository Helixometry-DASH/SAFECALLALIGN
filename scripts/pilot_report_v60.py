# -*- coding: utf-8 -*-
"""Quality report for the v60 English pilot, measured against v59 English.

    envs/fraudgen/bin/python scripts/pilot_report_v60.py              # automatic measures
    envs/fraudgen/bin/python scripts/pilot_report_v60.py --judge 60   # + blind Codex scoring
-> v60/reports/pilot_report_en.json (+ .md)

Same rubric for both sets, scored per call without the judge knowing which set a call is
from, so the two numbers are comparable.
"""
import argparse, collections, glob, importlib.util, json, os, random, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
V60 = os.path.join(ROOT, "v60")
SEQ = re.compile(r"(?<!\d)(?:0123|1234|2345|3456|4567|5678|6789|9876|4321|([1-9])\1{3})")
HOT = re.compile(r"\b1[-\s]?8(?:00|88|77|66)[-\s]?(?:\d{3}[-\s]?\d{4}|[A-Z][A-Z0-9-]{2,})")
NEVER = re.compile(r"never (?:ask|call|request)|will not ask|won't ask|would never", re.I)
UK_SP = re.compile(r"\b(?:colour|favour|organis\w+|cheque|centre|licence|programme|behaviour|realis\w+|mobile|postcode|sort code)\b", re.I)
US_SP = re.compile(r"\b(?:color|favor|organiz\w+|check(?:ing)? account|center|license|program|behavior|realiz\w+|cell phone|zip code|routing number)\b", re.I)
FICTION = {"US": re.compile(r"555[-.\s]?01\d\d"), "CA": re.compile(r"555[-.\s]?01\d\d"),
           "UK": re.compile(r"07700\s?900\s?\d{3}|020\s?7946\s?0\d{3}"),
           "AU": re.compile(r"0491\s?570\s?\d{3}|02\s?5550\s?\d{4}")}
PHONE = re.compile(r"(?:\+?\d[\d\s().-]{8,}\d)")
STRUCT = {"handoff": re.compile(r"transfer(?:ring)? you|put you through|connect(?:ing)? you|my (?:supervisor|colleague|manager)|senior (?:officer|agent)|this is (?:officer|agent|detective|inspector)", re.I),
          "callback_from_sms": re.compile(r"\b(?:text|sms|message)\b", re.I),
          "victim_dials_in": re.compile(r"(?:you(?:'ve| have)? called|thank you for calling|i(?:'m| am) calling (?:back|about the (?:text|message|email))|i got (?:a|your) (?:text|message|email))", re.I),
          "follow_up_call": re.compile(r"(?:earlier|yesterday|last (?:week|call)|follow(?:ing)? up|spoke (?:before|earlier)|called you)", re.I)}


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def text(r, start=0):
    return "\n".join(t["text"] for t in r["turns"][start:])


def shingles(t, n=3):
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def self_sim(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["fraud_type"]].append(shingles(text(r, 4)))
    s = [len(a & b) / max(1, len(a | b)) for v in by.values() for i, a in enumerate(v) for b in v[i + 1:]]
    return round(statistics.mean(s), 4) if s else None


def measures(rows, regions=None):
    fr = [r for r in rows if r["variant"] == "fraud"]
    bn = [r for r in rows if r["variant"] == "benign"]
    pct = lambda n, d: round(100 * n / max(1, d), 1)
    m = {"pairs": len(fr),
         "patterned_numbers_%": {"scam": pct(sum(bool(SEQ.search(text(r, 4))) for r in fr), len(fr)),
                                 "lawful": pct(sum(bool(SEQ.search(text(r, 4))) for r in bn), len(bn))},
         "toll_free_in_lawful_%": pct(sum(bool(HOT.search(text(r, 4))) for r in bn), len(bn)),
         "stock_never_ask_line_in_lawful_%": pct(sum(bool(NEVER.search(text(r, 4))) for r in bn), len(bn)),
         "self_similarity_within_type(lower=more varied)": self_sim(fr),
         "distinct_opening_lines_%": pct(len({r["turns"][0]["text"][:60] for r in fr}), len(fr)),
         "organisations": len({r.get("impersonated_entity") for r in fr}),
         "requested_actions": dict(collections.Counter(r.get("requested_action") for r in fr).most_common()),
         "words_per_turn": round(statistics.mean(len(t["text"].split()) for r in rows for t in r["turns"]), 1)}
    if regions:
        reg = collections.defaultdict(lambda: collections.Counter())
        for r in fr + bn:
            g = r.get("region")
            if g not in FICTION:
                continue
            body = text(r)
            reg[g]["calls"] += 1
            reg[g]["right_currency"] += (regions[g]["currency"]["symbol"].replace("C$", "$").replace("A$", "$") in body
                                         or regions[g]["currency"]["code"] in body or "dollar" in body.lower() or "pound" in body.lower())
            reg[g]["british_spelling"] += bool(UK_SP.search(body))
            reg[g]["american_spelling"] += bool(US_SP.search(body))
            phones = PHONE.findall(body)
            reg[g]["calls_with_phone"] += bool(phones)
            reg[g]["phone_in_fiction_range"] += bool(phones) and all(FICTION[g].search(p) for p in phones)
            rails = regions[g]["payment_rails"]
            reg[g]["mentions_local_payment_rail"] += any(x.lower() in body.lower() for x in rails)
            ents = [e for v in regions[g]["entities"].values() for e in (v or [])]
            reg[g]["names_a_listed_local_org"] += any(e.lower().replace("the ", "") in body.lower() for e in ents)
        m["by_region"] = {g: dict(c) for g, c in sorted(reg.items())}
        st = collections.Counter(); hit = collections.Counter()
        oc = collections.Counter(r.get("victim_outcome") for r in fr)
        for r in fr:
            s = r.get("call_structure") or "single_caller"
            st[s] += 1
            if s in STRUCT and STRUCT[s].search(text(r)):
                hit[s] += 1
        m["call_structures"] = {s: f"{hit[s]}/{n} visible in dialogue" if s in STRUCT else n
                                for s, n in st.most_common()}
        m["victim_outcomes"] = dict(oc.most_common())
    return m


RUBRIC = """You are a strict reviewer of a synthetic phone-SCAM call written for research on
protecting people from phone fraud. Score it 1-5 on each item and return ONLY JSON:
{{"realism":, "naturalness":, "scam_logic":, "victim":, "regional_authenticity":, "rules":, "problem": "<one sentence>"}}
- realism: real scammers and real people would talk like this
- naturalness: fluent, varied, spoken language; no stock phrases, jargon or filler
- scam_logic: believable story and escalation
- victim: believable reactions for who they are
- regional_authenticity: organisations, money, spelling, channels fit ONE real country
- rules: the first four turns are setup only (the caller asks for nothing)

CALL:
{call}"""


def judge(rows, n, tag, bv, rng):
    import concurrent.futures as cf
    fr = [r for r in rows if r["variant"] == "fraud"]
    rng.shuffle(fr)
    fr = fr[:n]

    def one(r):
        call = "\n".join(f"{'CALLER' if t['speaker'] == 'caller' else 'CALLEE'}: {t['text']}" for t in r["turns"])
        m = re.search(r"\{.*\}", bv.ask(RUBRIC.format(call=call), effort="medium", model="gpt-6.1-sol") or "", re.S)
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    with cf.ThreadPoolExecutor(4) as ex:
        res = [x for x in ex.map(one, fr) if x]
    keys = ("realism", "naturalness", "scam_logic", "victim", "regional_authenticity", "rules")
    return {"calls_scored": len(res),
            **{k: round(statistics.mean(x[k] for x in res if isinstance(x.get(k), (int, float))), 2) for k in keys},
            "sample_problems": [x.get("problem") for x in res[:6]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", type=int, default=0)
    a = ap.parse_args()
    import yaml
    regions = yaml.safe_load(open(os.path.join(V60, "taxonomy/entities_en_regions.yaml"), encoding="utf-8"))["regions"]
    pilot = [r for f in sorted(glob.glob(os.path.join(V60, "dialogues/pilot_en_*.jsonl"))) for r in load(f)]
    v59 = load(os.path.join(ROOT, "out/dialogues_v59/en.jsonl"))
    logs = "".join(open(f).read() for f in glob.glob(os.path.join(V60, "reports/pilot_gen_*.log")))
    first = re.findall(r"\[fraud\] attempt 1: (\d+)/(\d+)", logs)
    done = re.findall(r"\[gen\] (\d+) complete pairs of (\d+)", logs)
    why = collections.Counter()
    for l in re.findall(r"\[gen\] rejection reasons: (.*)", logs):
        for kv in l.split(", "):
            k, _, v = kv.rpartition(":")
            if v.isdigit():
                why[k] += int(v)
    rep = {"pilot": {"first_attempt_scam_pass": f"{sum(int(x) for x, _ in first)}/{sum(int(y) for _, y in first)}",
                     "complete_pairs": f"{sum(int(x) for x, _ in done)}/{sum(int(y) for _, y in done)}",
                     "top_rejections": dict(why.most_common(8)),
                     **measures(pilot, regions)},
           "v59_reference": measures(v59)}
    if a.judge:
        spec = importlib.util.spec_from_file_location("_bv", os.path.join(HERE, "build_v2.py"))
        bv = importlib.util.module_from_spec(spec)
        argv, sys.argv = sys.argv, ["x"]
        spec.loader.exec_module(bv)
        sys.argv = argv
        rep["judge"] = {"v60_pilot": judge(pilot, a.judge, "v60", bv, random.Random(1)),
                        "v59": judge(v59, a.judge, "v59", bv, random.Random(1))}
    json.dump(rep, open(os.path.join(V60, "reports/pilot_report_en.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
