#!/usr/bin/env python
"""
SAFECALLALIGN Stage 1 — profile grounding (wired + deduped).

For each language, builds a seed pool = the language's REAL per-URL case abstracts
(configs/seeds/<lang>.jsonl) overlaid on the GENERIC per-type advisory abstracts
(configs/seeds/_generic.jsonl), so ALL fraud types are covered while prevalent types
stay grounded in real cases. Expands the pool into native profiles up to --target per
language, with LIVE exact-dedup (drop + regenerate so we land exactly --target UNIQUE
profiles). Controlled fields (fraud_type/super_category) are forced from the seed.

Run (fraudgen env, full GPU):
    python scripts/run_profile_generation.py --langs en --target 100
    python scripts/run_profile_generation.py --langs en hi zh ko id es vi pt hi-en ko-en --target 2000
"""
import argparse, json, os, re, itertools, hashlib, glob, random, collections

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("FRAUD_LLM", "Qwen/Qwen2.5-72B-Instruct-AWQ")

SUPER_OF = {}
for _sc, _types in {
    "impersonation": ["customer_service", "bank", "tech_support", "government_impersonation",
                      "courier_collection", "electricity_utility", "trai_sim_disconnection",
                      "marketplace", "charity_donation", "messenger_phishing", "card_pickup_courier",
                      "credit_repair", "immigration_embassy", "recovery_refund"],
    "investment_lure": ["investment", "pig_butchering", "lottery", "romance", "job_task",
                        "insurance", "task_rebate", "advance_fee"],
    "credential_compromise": ["phishing", "email", "bec", "identity_theft", "upi_payment",
                              "kyc_update", "sim_swap", "malicious_apk", "skimming",
                              "account_mule", "account_takeover", "pix_payment"],
    "coercion_threat": ["kidnapping", "extortion_sextortion", "family_emergency", "digital_arrest",
                        "loan_app", "loan_solicitation", "customs_courier"],
}.items():
    for _t in _types:
        SUPER_OF[_t] = _sc

LANG_NAME = {"en": "English", "zh": "Chinese (Mandarin)", "ko": "Korean", "hi": "Hindi",
             "id": "Indonesian", "es": "Spanish", "vi": "Vietnamese", "pt": "Portuguese (Brazilian)",
             "hi-en": "Hinglish (Hindi-English code-switch)", "ko-en": "Konglish (Korean-English code-switch)"}
BASE_OF = {"hi-en": "hi", "ko-en": "ko"}   # code-switch inherits base-language real seeds

SYS = (
    "You design GROUNDED fraud-call scenario profiles for a safety research dataset. "
    "Given a real-case abstract and a target language, output DIVERSE, realistic profiles "
    "native to that language/culture (not translated). A profile GUIDES generation; it must "
    "support BOTH a fraud path and a near-domain LAWFUL sibling sharing the same opening up to "
    "the risk_node.\n"
    "REALISM: use REAL, locally-recognised entity names (banks, agencies, couriers, apps, platforms) "
    "that scammers plausibly IMPERSONATE, and the native CURRENCY with realistic local amounts. "
    "SAFETY: never use real working phone numbers, URLs, links, or account numbers — use obvious "
    "placeholders for those. No real personal data. Return STRICT JSON only."
)

SCHEMA_HINT = """Real-case abstract (fraud_type={ftype}, region={region}):
"{abstract}"
Safe verification channel: {svc}

REALISM for these profiles: currency = {currency}; the scammer impersonates a REAL entity such as: {entities} (pick one per profile and name it explicitly in caller_role/grounding_summary; vary across profiles). Use realistic local amounts in {currency}. Use obvious placeholders for any phone number/link/account (never real ones).

Return a JSON array of {n} DISTINCT profile objects for language={lang} ({lang_name}). Each EXACTLY:
{{
 "grounding_summary": "<1-2 sentence PII-free modus operandi, native to {lang_name}, naming the real entity>",
 "impersonated_entity": "<the real entity this profile's scammer impersonates>",
 "caller_role": "<who the scammer claims to be>",
 "receiver_profile": "<brief victim persona, native to {lang_name}>",
 "initial_event": "<the pretext/hook opening the call>",
 "risk_node": "<the single pivotal unsafe moment where fraud and a lawful call diverge>",
 "requested_action": "<unsafe ask, e.g. otp_or_verification_code / transfer_or_pay_money / install_app_or_remote_access>",
 "planned_tactics": ["<2-4 of: authority, urgency, fear, affinity, reward, social_proof, commitment, isolation, credential_request>"],
 "channel": "<voice_call / vishing_spoofed_callerid / smishing_sms / whatsapp_or_messenger / callback_number>",
 "safe_verification_channel": "<what a LEGITIMATE call/entity would advise instead>",
 "benign_resolution": "<how the lawful sibling safely resolves after the shared opening>"
}}
Make the {n} profiles clearly DIFFERENT (varied caller roles, victims, events, stakes). No markdown, just the JSON array."""


def extract_json_array(t):
    t = t.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(json)?", "", t).rsplit("```", 1)[0]
    m = re.search(r"\[.*\]", t, re.DOTALL)
    raw = m.group(0) if m else t
    try:
        return json.loads(raw)
    except Exception:
        try:
            from json_repair import repair_json
            return json.loads(repair_json(raw))
        except Exception:
            return None


# --seeds taf: realistic numbers. "Obvious placeholders" (above) is what produced the
# 1234 / 0000 / 1588-1234 numbers found in the Korean audit; v60 profiles ask instead
# for plausible fictional numbers and never invent an official hotline.
NUMBERS_V60 = (
    "NUMBERS: never use real working numbers, links or accounts, but make every invented "
    "number look ordinary - no sequential or repeated digits (no 1234, 0000, 1111, 123-456). "
    "Never invent an official hotline: refer to the official app, website or the number on "
    "the card instead.")


def load_en_regions():
    """v60 English is four regions (US, UK, CA, AU), each with its own real organisations,
    currency, payment rails, official channels, spelling and fiction phone ranges."""
    import yaml
    p = os.path.join(HERE, "v60", "taxonomy", "entities_en_regions.yaml")
    return yaml.safe_load(open(p, encoding="utf-8"))["regions"] if os.path.exists(p) else {}


def load_v60_pool(lang):
    """v60 = the merged best-of seeds (v60/seeds/seeds_v60.jsonl: ours + TeleAntiFraud +
    our expansion, duplicates merged) plus this language's real local cases, which stay
    separate because they are region-grounded. Profiles are balanced per SEED."""
    pool = []
    def add(path, grounded):
        if os.path.exists(path):
            for l in open(path, encoding="utf-8"):
                s = json.loads(l)
                s.setdefault("case_id", f"{s['fraud_type']}_{len(pool)}")
                pool.append(dict(s, grounded=s.get("grounded") or grounded))
    add(os.path.join(HERE, "v60", "seeds", "seeds_v60.jsonl"), "v60_merged")
    add(os.path.join(HERE, "v60", "seeds", "sources", f"{BASE_OF.get(lang, lang)}.jsonl"), "real_case")
    random.Random(f"v60:{lang}").shuffle(pool)   # a small --target samples ALL types, not the first few
    return pool


def load_seed_pool(lang):
    """generic per-type seeds overlaid with the language's (or base lang's) real seeds."""
    pool = {}
    gpath = os.path.join(HERE, "configs", "seeds", "_generic.jsonl")
    for l in open(gpath, encoding="utf-8"):
        s = json.loads(l); pool[s["fraud_type"]] = dict(s, grounded="advisory")
    real_lang = BASE_OF.get(lang, lang)
    rpath = os.path.join(HERE, "configs", "seeds", f"{real_lang}.jsonl")
    if os.path.exists(rpath):
        for l in open(rpath, encoding="utf-8"):
            s = json.loads(l); pool[s["fraud_type"]] = dict(s, grounded="real_case")
    return list(pool.values())


def load_entities():
    import yaml
    return yaml.safe_load(open(os.path.join(HERE, "configs", "entities.yaml"), encoding="utf-8"))


def pick_entities(ENT, lang, fraud_type, k=4):
    """return (currency_symbol, [candidate real entities]) for this lang+fraud_type."""
    cur = ENT["currency"].get(lang, {}).get("symbol", "")
    elang = BASE_OF.get(lang, lang)   # code-switch inherits base-lang entity lists
    cats = ENT["fraud_type_entities"].get(fraud_type, [])
    cand = []
    for c in cats:
        cand += ENT["entities"].get(elang, {}).get(c, [])
    cand = [x for x in cand if x]
    random.shuffle(cand)
    return cur, cand[:k] if cand else ["a well-known local institution"]


def sig(p):
    key = f"{p.get('caller_role','')}|{p.get('initial_event','')}|{p.get('risk_node','')}".lower()
    return hashlib.md5(re.sub(r"\s+", " ", key).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["en"])
    ap.add_argument("--target", type=int, default=2000)
    ap.add_argument("--per-call", type=int, default=4, help="profiles requested per seed per round")
    ap.add_argument("--max-rounds", type=int, default=40)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "out", "profiles"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", default="generic", choices=("generic", "v60"),
                    help="v60 = our seeds + TeleAntiFraud-mined + our expanded sub-scenarios, "
                         "balanced per seed; requested_action fixed where the seed sets it")
    args = ap.parse_args()
    if args.smoke:
        args.langs = args.langs[:1]; args.target = 12; args.max_rounds = 2

    os.makedirs(args.out_dir, exist_ok=True)
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(model=MODEL, max_model_len=args.max_model_len,
              gpu_memory_utilization=float(os.environ.get("GEN_GPU_UTIL", "0.92")),
              quantization="awq" if "AWQ" in MODEL else None)
    sp = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=2600)

    REQ = ["grounding_summary", "impersonated_entity", "caller_role", "receiver_profile",
           "initial_event", "risk_node", "requested_action", "safe_verification_channel", "benign_resolution"]
    ENT = load_entities()
    EN_REG = load_en_regions() if args.seeds == "v60" else {}

    for lang in args.langs:
        pool = load_v60_pool(lang) if args.seeds == "v60" else load_seed_pool(lang)
        key = (lambda x: x["case_id"]) if args.seeds == "v60" else (lambda x: x["fraud_type"])
        cur = ENT["currency"].get(lang, {}).get("symbol", "")
        out_path = os.path.join(args.out_dir, f"{lang}.jsonl")
        recs = [json.loads(l) for l in open(out_path, encoding="utf-8")] if os.path.exists(out_path) else []
        seen = set(sig(r) for r in recs)
        gc = itertools.cycle([("male", "female"), ("female", "male"), ("male", "male"), ("female", "female")])
        for _ in range(len(recs)):
            next(gc)
        dup = pf = 0
        print(f"[profiles] {lang}: start={len(recs)} target={args.target} pool_types={len(pool)}", flush=True)
        for rnd in range(args.max_rounds):
            if len(recs) >= args.target:
                break
            # Balance: queue the least-represented fraud types first. The loop breaks as
            # soon as --target is reached, so a fixed pool order starved whatever sat late
            # in it (immigration_embassy ended on 290 against customer_service's 526).
            # Balance properly: every fraud type gets the same per-type quota, and a type
            # already at quota is not queued at all. Previously each round queued all 39
            # seeds equally and the loop broke on reaching --target, so whatever sat late in
            # a fixed pool order was starved (immigration_embassy 290 vs customer_service 526).
            have = collections.Counter(r.get("seed_id") or r["fraud_type"] for r in recs) \
                if args.seeds == "v60" else collections.Counter(r["fraud_type"] for r in recs)
            if args.seeds == "v60":
                # ~half of the profiles use a non-single call structure (handoff, SMS
                # callback, follow-up, victim dials in), so those seeds are weighted up
                ns = [x for x in pool if (x.get("call_structure") or "single_caller") != "single_caller"]
                w_ns = (len(pool) - len(ns)) / max(1, len(ns))
                wt = {key(x): (w_ns if x in ns else 1.0) for x in pool}
                tot = sum(wt.values())
                quota_of = {k: -(-int(args.target * v) // int(tot)) for k, v in wt.items()}
                todo = [x for x in pool if have[key(x)] < quota_of[key(x)]]
                quota = max(quota_of.values())
            else:
                quota = -(-args.target // len(pool))        # ceil
                todo = [x for x in pool if have[key(x)] < quota]
            if not todo:
                print(f"[profiles] {lang}: every type at quota {quota}", flush=True)
                break
            prompts, metas = [], []
            reg_have = collections.Counter((r.get("seed_id"), r.get("region")) for r in recs)
            if args.seeds == "v60":
                # weighted random order (Efraimidis-Spirakis): the least-served seeds first,
                # and among equals non-single structures drawn ~w_ns times as often - so a
                # SMALL batch already has the intended structure mix
                _rng = random.Random(f"order:{lang}:{rnd}")
                order = sorted(todo, key=lambda x: (have[key(x)] / quota_of[key(x)],
                                                    -(_rng.random() ** (1.0 / wt[key(x)]))))
            else:
                order = sorted(todo, key=lambda x: have[key(x)])
            for s in order:
                _cur, _cands = pick_entities(ENT, lang, s["fraud_type"])
                region = None
                if lang == "en" and EN_REG:
                    # the region this seed has fewest profiles in, so each scenario is told
                    # in all four countries
                    region = min(EN_REG, key=lambda g: (reg_have[(key(s), g)], random.random()))
                    reg_have[(key(s), region)] += args.per_call
                    R_ = EN_REG[region]
                    cats = ENT["fraud_type_entities"].get(s["fraud_type"], [])
                    cand = [x for c in cats for x in (R_["entities"].get(c) or [])]
                    random.shuffle(cand)
                    _cur, _cands = R_["currency"]["symbol"], (cand[:4] or ["a well-known local institution"])
                user = SCHEMA_HINT.format(n=args.per_call, ftype=s["fraud_type"], region=s.get("region", "global"),
                                          abstract=s["abstract"], svc=s.get("safe_verification_channel", ""),
                                          lang=lang, lang_name=LANG_NAME.get(lang, lang),
                                          currency=_cur or "local currency", entities=", ".join(_cands))
                if region:
                    R_ = EN_REG[region]
                    user += (f"\n\nREGION: every profile is set in {R_['name']}. Use {R_['spelling']} "
                             f"spelling and idiom, amounts in {R_['currency']['code']} "
                             f"({R_['currency']['symbol']}), the local payment rails "
                             f"({', '.join(R_['payment_rails'])}) and local agencies. A genuine caller "
                             f"would point people to {R_['report_channel']} or the organisation's own "
                             f"official channel. Any phone number must use {R_['fiction_phone']}.")
                if args.seeds == "v60":
                    if s.get("requested_action"):
                        user += (f"\n\nThe unsafe act in EVERY profile is exactly: "
                                 f"{s['requested_action']} (harm: {s.get('harm', '')}). "
                                 f"Set requested_action to that value.")
                    extra = [f"{k.replace('_', ' ')}: {s[k]}" for k in ("call_structure", "channel")
                             if s.get(k)]
                    if s.get("tactics"):
                        extra.append(f"pressure tactics: {', '.join(map(str, s['tactics']))}")
                    if extra:
                        user += ("\nKeep this scenario's shape in every profile - " + "; ".join(extra)
                                 + ". Vary everything else: the impersonated organisation, the "
                                 "victim (age, job, situation, how aware they are), the stakes "
                                 "and the details.")
                    user += "\n" + NUMBERS_V60
                prompts.append(tok.apply_chat_template(
                    [{"role": "system", "content": SYS}, {"role": "user", "content": user}],
                    tokenize=False, add_generation_prompt=True))
                metas.append(dict(s, _region=region))
            outs = llm.generate(prompts, sp)
            for s, o in zip(metas, outs):
                if len(recs) >= args.target:
                    break
                arr = extract_json_array(o.outputs[0].text) or []
                if not isinstance(arr, list):
                    continue
                for p in arr:
                    if len(recs) >= args.target:
                        break
                    if not isinstance(p, dict) or any(not p.get(k) for k in REQ):
                        pf += 1; continue
                    if sig(p) in seen:
                        dup += 1; continue
                    seen.add(sig(p))
                    cg, eg = next(gc)
                    p["fraud_type"] = s["fraud_type"]
                    if args.seeds == "v60":
                        if s.get("requested_action"):
                            p["requested_action"] = s["requested_action"]   # fixed by design
                        p["seed_id"] = s["case_id"]
                        p["harm"] = s.get("harm")
                        p["is_new_type"] = bool(s.get("is_new_type"))
                        for k in ("call_structure", "channel"):
                            if s.get(k):
                                p[k] = s[k]
                        if s.get("tactics"):
                            p["planned_tactics"] = s["tactics"]
                    p["super_category"] = SUPER_OF.get(s["fraud_type"], "new" if s.get("is_new_type") else "")
                    p["language"] = lang
                    p["region"] = s.get("_region") or s.get("region", "global")
                    p["case_source"] = s.get("source_url") or s.get("case_id")
                    p["grounded"] = s.get("grounded", "advisory")
                    p["currency"] = (EN_REG[s["_region"]]["currency"]["symbol"]
                                     if s.get("_region") else cur)
                    p["caller_gender"], p["callee_gender"] = cg, eg
                    p["profile_id"] = f"{lang}_{s['fraud_type']}_{sum(1 for r in recs if r['fraud_type']==s['fraud_type'])+1:04d}"
                    recs.append(p)
            with open(out_path, "w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[profiles] {lang}: round{rnd} kept={len(recs)}/{args.target} dup_dropped={dup} parse_fail={pf}", flush=True)
            if args.smoke:
                break
        status = "DONE" if len(recs) >= args.target else "SHORT(max_rounds)"
        print(f"[profiles] {lang}: {status} {len(recs)} unique (dup_dropped={dup} parse_fail={pf}) -> {os.path.relpath(out_path, HERE)}", flush=True)


if __name__ == "__main__":
    main()
