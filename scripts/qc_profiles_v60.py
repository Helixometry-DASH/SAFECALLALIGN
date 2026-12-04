# -*- coding: utf-8 -*-
"""v60 profile quality gate: deterministic checks -> no repeats -> strict judge.

    envs/fraudgen/bin/python scripts/qc_profiles_v60.py --lang en               # stages 1-2
    envs/fraudgen/bin/python scripts/qc_profiles_v60.py --lang en --judge       # + stage 3
        judge backend: SCA_BACKEND=openrouter + SCA_OR_MODEL (preferred: a different,
        stronger model than the generator) or SCA_BACKEND=local (scripts/serve_annotator.sh)
    ... --apply   keep only passing profiles in v60/profiles/<lang>.jsonl (original backed up),
                  then re-run run_profile_generation.py --seeds v60 to top back up

Report: v60/reports/profile_qc_<lang>.json
"""
import argparse, collections, concurrent.futures as cf, importlib.util, json, os, re, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
V60 = os.path.join(ROOT, "v60")
ACTIONS = {"transfer_or_pay_money", "buy_gift_cards_or_vouchers", "crypto_transfer",
           "otp_or_verification_code", "password_or_pin", "card_or_bank_details",
           "personal_identity_info", "install_app_or_remote_access",
           "click_link_or_visit_site", "hand_over_card_or_device"}
REQ = ["grounding_summary", "impersonated_entity", "caller_role", "receiver_profile",
       "initial_event", "risk_node", "requested_action", "safe_verification_channel",
       "benign_resolution", "fraud_type", "seed_id"]
SEQ = re.compile(r"(?<!\d)(?:0123|1234|2345|3456|4567|5678|6789|9876|8765|7654|6543|5432|"
                 r"4321|(\d)\1{3})")
URL = re.compile(r"https?://|www\.[a-z0-9-]+\.[a-z]{2,}", re.I)
WRONG = {"ko": re.compile(r"[一-鿿぀-ヿ]"),
         "zh": re.compile(r"[가-힣぀-ヿ]"),
         "en": re.compile(r"[一-鿿가-힣぀-ヿऀ-ॿ]")}
VAGUE = re.compile(r"^\s*(a |an |the )?(customer|user|victim|person|individual|client)\.?\s*$", re.I)

JUDGE = """You are a strict quality auditor for a phone-fraud research corpus. Score this
SCENARIO PROFILE (a blueprint; the dialogue is written from it later) for language "{lang}".

Seed scenario it must follow:
{seed}

Profile:
{profile}

Score each 1-5 (5 = excellent) and return ONLY JSON:
{{"realism": , "regional_authenticity": , "fits_seed": , "logic": , "lawful_twin": ,
  "persona": , "novelty": , "problems": "<one short sentence, or empty>"}}
- realism: a real scammer in this region would plausibly make exactly this call.
- regional_authenticity: real, locally recognised organisation, channel, amounts, idiom.
- fits_seed: same story, ask, call structure and tactics as the seed.
- logic: opening -> story -> smaller asks -> the unsafe moment flow naturally; the
  requested_action really is the unsafe moment.
- lawful_twin: the same opening can be completed by a GENUINE caller who asks for nothing.
- persona: the victim is specific and believable and would change how the call goes.
- novelty: clearly different from these sibling profiles of the same seed:
{siblings}"""


def load_entities(lang):
    import yaml
    E = yaml.safe_load(open(os.path.join(V60, "taxonomy/entities.yaml"), encoding="utf-8"))
    names = set()
    for v in (E.get("entities", {}).get({"hi-en": "hi", "ko-en": "ko"}.get(lang, lang), {}) or {}).values():
        for x in v or []:
            names.add(str(x).lower())
    cur = E.get("currency", {}).get(lang, {}).get("symbol", "")
    return names, cur


def text_of(p):
    return " ".join(str(p.get(k) or "") for k in ("grounding_summary", "caller_role",
                                                   "initial_event", "risk_node",
                                                   "receiver_profile", "benign_resolution"))


def shingles(t, n=3):
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def stage1(p, seeds, ents, cur, lang):
    bad = [f"missing:{k}" for k in REQ if not p.get(k)]
    s = seeds.get(p.get("seed_id"))
    if p.get("requested_action") not in ACTIONS:
        bad.append("bad_action")
    if s and s.get("requested_action") and p.get("requested_action") != s["requested_action"]:
        bad.append("action_not_from_seed")
    blob = " ".join(str(v) for v in p.values() if isinstance(v, str))
    if SEQ.search(blob):
        bad.append("patterned_number")
    if URL.search(blob):
        bad.append("url")
    if WRONG.get(lang) and WRONG[lang].search(blob):
        bad.append("wrong_script")
    if VAGUE.match(str(p.get("receiver_profile") or "")) or len(str(p.get("receiver_profile") or "")) < 12:
        bad.append("vague_persona")
    ent = str(p.get("impersonated_entity") or "").lower()
    p["_entity_listed"] = bool(ents) and any(e and (e in ent or ent in e) for e in ents)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    ap.add_argument("--jaccard", type=float, default=0.55)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--min-score", type=int, default=4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    path = os.path.join(V60, "profiles", f"{a.lang}.jsonl")
    P = [json.loads(l) for l in open(path, encoding="utf-8")]
    seeds = {json.loads(l)["case_id"]: json.loads(l)
             for f in ("seeds/seeds_v60.jsonl", f"seeds/sources/{a.lang}.jsonl")
             if os.path.exists(os.path.join(V60, f))
             for l in open(os.path.join(V60, f), encoding="utf-8")}
    ents, cur = load_entities(a.lang)
    why = collections.Counter()
    fail = {}
    # stage 1: deterministic
    for p in P:
        b = stage1(p, seeds, ents, cur, a.lang)
        if b:
            fail[p["profile_id"]] = b
            why.update(x.split(":")[0] for x in b)
    # stage 2: no repeats - within a seed, and against v59
    v59 = [shingles(text_of(json.loads(l))) for l in
           open(os.path.join(V60, "profiles/v59_source", f"{a.lang}.jsonl"), encoding="utf-8")] \
        if os.path.exists(os.path.join(V60, "profiles/v59_source", f"{a.lang}.jsonl")) else []
    by_seed = collections.defaultdict(list)
    for p in P:
        if p["profile_id"] in fail:
            continue
        sh = shingles(text_of(p))
        if any(jacc(sh, o) >= a.jaccard for o in by_seed[p.get("seed_id")]):
            fail[p["profile_id"]] = ["near_duplicate"]; why["near_duplicate"] += 1; continue
        if any(jacc(sh, o) >= a.jaccard for o in v59):
            fail[p["profile_id"]] = ["copies_v59"]; why["copies_v59"] += 1; continue
        by_seed[p.get("seed_id")].append(sh)
    # stage 3: strict judge
    scores = {}
    if a.judge:
        spec = importlib.util.spec_from_file_location("_bv", os.path.join(HERE, "build_v2.py"))
        bv = importlib.util.module_from_spec(spec)
        argv, sys.argv = sys.argv, ["x"]
        spec.loader.exec_module(bv)
        sys.argv = argv
        sib = collections.defaultdict(list)
        for p in P:
            sib[p.get("seed_id")].append(p)
        keys = ("realism", "regional_authenticity", "fits_seed", "logic", "lawful_twin",
                "persona", "novelty")

        def judge(p):
            s = seeds.get(p.get("seed_id"), {})
            others = [o for o in sib[p.get("seed_id")] if o is not p][:4]
            prof = {k: v for k, v in p.items() if not k.startswith("_")}
            prompt = JUDGE.format(lang=a.lang, seed=json.dumps(s, ensure_ascii=False)[:1500],
                                  profile=json.dumps(prof, ensure_ascii=False),
                                  siblings="\n".join("- " + str(o.get("grounding_summary")) for o in others) or "(none)")
            m = re.search(r"\{.*\}", bv.ask(prompt) or "", re.S)
            try:
                return p["profile_id"], json.loads(m.group(0)) if m else None
            except ValueError:
                return p["profile_id"], None
        todo = [p for p in P if p["profile_id"] not in fail]
        with cf.ThreadPoolExecutor(a.workers) as ex:
            for pid, sc in ex.map(judge, todo):
                scores[pid] = sc
                if not sc or any(not isinstance(sc.get(k), (int, float)) or sc[k] < a.min_score
                                 for k in keys):
                    low = [k for k in keys if not sc or not isinstance(sc.get(k), (int, float))
                           or sc[k] < a.min_score]
                    fail[pid] = ["judge:" + ",".join(low)]
                    why.update("judge_low_" + k for k in low)
    ok = [p for p in P if p["profile_id"] not in fail]
    rep = {"lang": a.lang, "profiles": len(P), "pass": len(ok), "fail": len(fail),
           "fail_reasons": dict(why.most_common()), "entity_in_list": sum(p["_entity_listed"] for p in P),
           "judge_means": {k: round(sum(s[k] for s in scores.values() if s and isinstance(s.get(k), (int, float)))
                                    / max(1, sum(1 for s in scores.values() if s and isinstance(s.get(k), (int, float)))), 2)
                           for k in ("realism", "regional_authenticity", "fits_seed", "logic",
                                     "lawful_twin", "persona", "novelty")} if scores else {},
           "failed": fail}
    os.makedirs(os.path.join(V60, "reports"), exist_ok=True)
    json.dump(rep, open(os.path.join(V60, "reports", f"profile_qc_{a.lang}.json"), "w"),
              ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "failed"}, ensure_ascii=False, indent=1))
    if a.apply:
        shutil.copy2(path, path + ".pre_qc")
        with open(path, "w", encoding="utf-8") as fh:
            for p in ok:
                fh.write(json.dumps({k: v for k, v in p.items() if not k.startswith("_")},
                                    ensure_ascii=False) + "\n")
        print(f"[qc] kept {len(ok)}; original in {path}.pre_qc - re-run the generator to top up")


if __name__ == "__main__":
    main()
