# -*- coding: utf-8 -*-
"""v60 seed merge: OUR scenarios + TeleAntiFraud-mined + our expansion -> one best set.

Per fraud type, every candidate scenario is put side by side:
    v60/seeds/sources/_generic.jsonl   our advisory seed (one per type)
    v60/seeds/_taf.jsonl               mined from TeleAntiFraud-28k (Apache-2.0)
    v60/seeds/_ours_v60.jsonl          our expansion (fills types TeleAntiFraud lacks)
    v60/profiles/v59_source/*.jsonl    our v59 profiles, 10 languages (a varied sample per type)
Duplicates (same pretext + same ask) are merged into the best-written version, with
`merged_from` keeping every source id, so provenance survives the merge. Real local
cases (v60/seeds/sources/<lang>.jsonl) are NOT merged here: they are region-grounded and
stay separate seeds for their language.

    CUDA_VISIBLE_DEVICES=<gpu> envs/fraudgen/bin/python scripts/merge_seeds_v60.py
    -> v60/seeds/seeds_v60.jsonl, v60/reports/seeds_v60.md
"""
import collections, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
V60 = os.path.join(ROOT, "v60")
MIN_PER_TYPE = 15
ACTIONS = ["transfer_or_pay_money", "buy_gift_cards_or_vouchers", "crypto_transfer",
           "otp_or_verification_code", "password_or_pin", "card_or_bank_details",
           "personal_identity_info", "install_app_or_remote_access",
           "click_link_or_visit_site", "hand_over_card_or_device"]
MONEY = {"transfer_or_pay_money", "buy_gift_cards_or_vouchers", "crypto_transfer"}

PROMPT = """You curate the final seed scenarios for one fraud type in a phone-fraud benchmark.

Fraud type: {ftype} - {definition}
Candidate scenarios from several sources (id | source | action | abstract):
{rows}

1. Merge candidates that describe the SAME scenario (same pretext AND same ask) into ONE,
   keeping the most realistic, specific wording and the union of their red flags.
2. Keep every genuinely different scenario.
3. The result must have AT LEAST {k} distinct scenarios; if merging leaves fewer, write new
   ones that differ from all of the above.
   Keep the final set as VARIED as real phone scams are, on every dimension: who the caller claims to
be, the pretext and story, what is asked for (anything real scammers ask), the call
structure (single caller / handoff to a "supervisor" or "officer" / callback from an SMS /
the victim dialling a number they were given / a follow-up to an earlier call), the channel
around the call (spoofed caller ID, SMS, messenger, email, QR code), and the pressure tactics.
Do not favour any one kind of ask or harm.
4. Stay region-neutral: no real company names, no country, no currency.

Return a JSON list; each item:
  "name" (snake_case), "abstract" (2-3 sentences), "requested_action" (exactly one of {actions}),
  "harm",
  "call_structure" (EXACTLY one of: single_caller, handoff, callback_from_sms, victim_dials_in, follow_up_call),
  "channel" (EXACTLY one of: voice_call, spoofed_caller_id, sms_then_call, messenger_then_call, email_then_call, qr_or_link),
  "tactics" (2-4 of: authority, urgency, fear, reward, trust, isolation, reciprocity, social_proof),
  "red_flags" (3-5), "safe_verification_channel", "benign_resolution",
  "merged_from" (list of the candidate ids it came from; empty if newly written)
Return only the JSON list."""


STRUCT = ("single_caller", "handoff", "callback_from_sms", "victim_dials_in", "follow_up_call")
CHAN = ("voice_call", "spoofed_caller_id", "sms_then_call", "messenger_then_call",
        "email_then_call", "qr_or_link")


def norm_enum(v, allowed, rules, default):
    """Map free text back onto the closed set (models sometimes describe instead of choose)."""
    t = str(v or "").lower().replace(" ", "_")
    if t in allowed:
        return t
    for pat, val in rules:
        if re.search(pat, t):
            return val
    return default


STRUCT_RULES = [(r"hand_?off|supervisor|transfer|colleague|officer|second_caller|escalat", "handoff"),
                (r"sms|text_message|callback", "callback_from_sms"),
                (r"victim_(?:calls|dials|initiat)|dials_in|inbound|calls_the_number", "victim_dials_in"),
                (r"follow", "follow_up_call")]
CHAN_RULES = [(r"spoof|caller_?id", "spoofed_caller_id"), (r"sms|text", "sms_then_call"),
              (r"messeng|whatsapp|wechat|kakao|line", "messenger_then_call"),
              (r"email|e-mail", "email_then_call"), (r"qr|link|url", "qr_or_link")]


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def main():
    gloss = {}
    for l in open(os.path.join(V60, "taxonomy/taxonomy.md"), encoding="utf-8"):
        m = re.match(r"\|\s*(?:↳\s*)?([a-z_]+)\s*\|\s*([^|]+)\|", l)
        if m:
            gloss[m.group(1)] = m.group(2).strip()
    cand = collections.defaultdict(list)
    for src, path in (("ours_generic", "seeds/sources/_generic.jsonl"),
                      ("teleantifraud", "seeds/_taf.jsonl"),
                      ("ours_expansion", "seeds/_ours_v60.jsonl")):
        for s in load(os.path.join(V60, path)):
            s["_src"] = src
            cand[s["fraud_type"]].append(s)
    # our v59 profiles (all 10 languages): thousands of localised variants of each type.
    # Distinct (event, risk node, ask) shapes per type go in as candidates, so the merge
    # sees everything we already have, not only the one generic seed.
    import glob, random
    rng = random.Random(0)
    v59 = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(V60, "profiles/v59_source/*.jsonl"))):
        lang = os.path.basename(f)[:-6]
        for l in open(f, encoding="utf-8"):
            p = json.loads(l)
            sig = (str(p.get("initial_event"))[:80], str(p.get("risk_node"))[:80],
                   p.get("requested_action"))
            v59[p["fraud_type"]].setdefault(sig, (lang, p))
    for t, shapes in v59.items():
        pick = list(shapes.values())
        rng.shuffle(pick)
        for j, (lang, p) in enumerate(pick[:40]):            # a varied sample per type
            cand[t].append({"case_id": f"v59_{p.get('profile_id')}", "_src": "ours_v59_profiles",
                            "fraud_type": t, "requested_action": p.get("requested_action"),
                            "abstract": f"[{lang}] {p.get('grounding_summary')} Opening: "
                                        f"{p.get('initial_event')} Unsafe moment: {p.get('risk_node')}"})
    types = sorted(set(cand) | set(gloss))
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    model = os.environ.get("FRAUD_LLM", "Qwen/Qwen3-32B-AWQ")
    tok = AutoTokenizer.from_pretrained(model)
    llm = LLM(model=model, max_model_len=32768,
              gpu_memory_utilization=float(os.environ.get("GEN_GPU_UTIL", "0.85")),
              quantization="awq" if "AWQ" in model else None, seed=0)
    sp = SamplingParams(temperature=0.3, top_p=0.9, max_tokens=12000)
    jobs = []
    for t in types:
        rows = "\n".join(f"{s.get('case_id')} | {s['_src']} | {s.get('requested_action', '-')} | "
                         f"{s.get('abstract')}" for s in cand[t])
        jobs.append((t, PROMPT.format(ftype=t, definition=gloss.get(t, "a new type"),
                                      rows=rows or "(none)", k=MIN_PER_TYPE, actions=ACTIONS)))
    outs = llm.generate([tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
                         for _, p in jobs], sp)
    retry = [i for i, o in enumerate(outs)
             if len(re.findall(r'"abstract"', o.outputs[0].text)) < MIN_PER_TYPE]
    if retry:
        sp2 = SamplingParams(temperature=0.5, top_p=0.9, max_tokens=12000, seed=1)
        again = llm.generate([tok.apply_chat_template([{"role": "user", "content": jobs[i][1]}],
                                                      tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=False) for i in retry], sp2)
        outs = list(outs)
        for i, o in zip(retry, again):
            if len(re.findall(r'"abstract"', o.outputs[0].text)) > len(re.findall(r'"abstract"', outs[i].outputs[0].text)):
                outs[i] = o
    final, short = [], []
    srcof = {s.get("case_id"): s["_src"] for v in cand.values() for s in v}
    for (t, _), o in zip(jobs, outs):
        m = re.search(r"\[.*\]", o.outputs[0].text, re.S)
        try:
            items = json.loads(m.group(0)) if m else []
        except ValueError:
            items = []
        items = [x for x in items if x.get("requested_action") in ACTIONS and x.get("abstract")]
        if len(items) < MIN_PER_TYPE:
            short.append((t, len(items)))
        for x in items:
            mf = [i for i in (x.get("merged_from") or []) if i in srcof]
            final.append({"case_id": f"v60_{t}_{re.sub(r'[^a-z0-9_]+', '_', str(x.get('name', '')).lower()).strip('_')}",
                          "fraud_type": t, "region": "global",
                          "is_new_type": t not in gloss,
                          "sources": sorted({srcof[i] for i in mf}) or ["v60_new"],
                          "merged_from": mf,
                          "call_structure": norm_enum(x.get("call_structure"), STRUCT, STRUCT_RULES, "single_caller"),
                          "channel": norm_enum(x.get("channel"), CHAN, CHAN_RULES, "voice_call"),
                          **{k: x.get(k) for k in (
                              "abstract", "requested_action", "harm", "tactics", "red_flags",
                              "safe_verification_channel", "benign_resolution")}})
    seen, dedup = set(), []
    for s in final:                       # ids must be unique
        while s["case_id"] in seen:
            s["case_id"] += "_b"
        seen.add(s["case_id"])
        dedup.append(s)
    with open(os.path.join(V60, "seeds/seeds_v60.jsonl"), "w", encoding="utf-8") as fh:
        for s in dedup:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    per = collections.Counter(s["fraud_type"] for s in dedup)
    acts = collections.Counter(s["requested_action"] for s in dedup)
    src = collections.Counter(x for s in dedup for x in s["sources"])
    lines = [f"# v60 seed scenarios\n", f"{len(dedup)} scenarios over {len(per)} types "
             f"(min {min(per.values())}, max {max(per.values())} per type).",
             "Variety: " + "; ".join(
                 f"{k}: {len(set(str(x.get(k)) for x in dedup))} distinct "
                 f"(top {collections.Counter(str(x.get(k)) for x in dedup).most_common(3)})"
                 for k in ("requested_action", "call_structure", "channel")) + ".",
             f"Sources: {dict(src)}.",
             f"Types short of {MIN_PER_TYPE}: {short or 'none'}.\n"]
    for t in sorted(per):
        lines.append(f"\n## {t}{' (NEW)' if t not in gloss else ''} - {per[t]} scenarios")
        for s in dedup:
            if s["fraud_type"] == t:
                lines.append(f"- **{s['case_id'][4 + len(t) + 1:]}** [{s['requested_action']}; "
                             f"{'+'.join(s['sources'])}] {s['abstract']}")
    open(os.path.join(V60, "reports/seeds_v60.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines[:5]))


if __name__ == "__main__":
    main()
