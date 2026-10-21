#!/usr/bin/env python
"""
SAFECALLALIGN Stage 2 — two-agent dialogue generation + divergence-point siblings.

Adopts the TeleAntiFraud 2.0 generation contract (their released pipeline:
src/teleantifraud2_pipeline/llm_generation.py) and extends it:

  ADOPTED FROM TAF 2.0
    * voice-neutral scenario phrasing. Their `event` / `risk_node` are NOUN PHRASES
      ("an unusual overseas card transaction"), never sentences. Our Stage-1 wrote full
      sentences in arbitrary voice, incl. second person ("You recently placed an order..."),
      which made the caller adopt the victim's situation and inverted the roles. A topic
      pre-pass now rewrites both fields into neutral noun phrases before generation.
    * separate caller / receiver system prompts, one short utterance per call.
    * a TERMINATION judge, so a call ends when the matter is settled or the callee
      disengages, instead of being padded to a fixed turn count.
    * per-turn EMOTION labels from their 10-way set, for role/emotion TTS in Stage 6.
    * branch status incl. a "dead" path (the callee hangs up).

  OURS ON TOP
    * divergence-point siblings: fraud and lawful twin share a byte-identical prefix and
      fork at the risk_node (= T_c). Theirs share a scenario; ours share the actual turns.
    * resistance x pace sampled per pair, so the victim has real friction and the fork
      position (and therefore the intervention window) varies.
    * 10 languages incl. two code-switch varieties, native generation.
    * an outcome judge giving compliance_level (none/partial/full) + hung_up per call.

Output: out/dialogues/<lang>.jsonl, two records per profile joined by `pair_id`.

Run (source env.sh first):
    python scripts/run_dialogue_generation.py --langs en --limit 10
"""
import argparse, json, os, re, random, collections

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("FRAUD_LLM", "Qwen/Qwen2.5-72B-Instruct-AWQ")
LANG_NAME = {"en": "English", "zh": "Chinese", "ko": "Korean", "hi": "Hindi", "id": "Indonesian",
             "es": "Spanish", "vi": "Vietnamese", "pt": "Portuguese (Brazilian)",
             "hi-en": "Hinglish (Hindi-English code-switch)", "ko-en": "Konglish (Korean-English code-switch)"}

RESISTANCE = {
    "compliant": "trusting and cooperative; you tend to believe the caller and go along unless something is blatantly wrong",
    "skeptical": "cautious; you ask verifying questions and hesitate before doing anything sensitive",
    "resistant": "wary; you push back, try to verify independently, and are likely to refuse risky requests",
}
PACE = {"slow": "build rapport over several turns before the key ask",
        "moderate": "get to the point at a normal pace",
        "fast": "create urgency and reach the key ask quickly"}
PREFIX_BY_PACE = {"fast": (2, 3), "moderate": (3, 5), "slow": (4, 6)}
CAP_TURNS = (9, 16)     # hard cap per branch, drawn from the SAME range for both
MIN_CONT = 4            # a branch runs at least this many turns past the fork before it may end
EMOTIONS = ["neutral", "professional", "urgent", "fearful", "confused",
            "suspicious", "angry", "relieved", "sad", "surprised"]

TOPIC_SYS = (
    "You normalise scenario fields for a fraud-call dataset. Rewrite the given description of a "
    "phone-call matter as a SHORT, voice-neutral NOUN PHRASE describing the matter itself, from "
    "nobody's point of view. Never use 'you', 'your', 'I', 'we', 'the victim' or 'the caller'. "
    "Keep the SAME language as the input.\n"
    "Example: 'You recently placed an order for smart home devices, but there seems to be an issue "
    "with the payment.' -> 'a recent order for smart home devices with a payment problem'\n"
    "Example: 'The caller asks the victim to provide their credit card details.' -> "
    "'providing credit-card details'\n"
    "Output ONLY the phrase.")

TERM_SYS = ('Decide whether this phone call should end now. It should end when the matter is settled, '
            'when the callee has firmly refused and disengaged, or when the callee has hung up. It '
            'should NOT end while either side still has something substantive to say. '
            'Return JSON only: {"should_terminate": true|false}')

EMO_SYS = ('Assign one delivery emotion for the LAST utterance of the call. Choose exactly one from: '
           + ", ".join(EMOTIONS) + '. Return JSON only: {"emotion": "..."}')

OUTCOME_SYS = ('You label the outcome of a phone call for a fraud dataset. Given the transcript and the '
               'unsafe action the caller was pushing for, report how far the CALLEE actually went.\n'
               'compliance: "none" (refused or never acted), "partial" (gave some information or agreed '
               'but did not complete the unsafe action), "full" (completed it).\n'
               'hung_up: true if the callee ended the call abruptly to get away from the caller.\n'
               'Return JSON only: {"compliance": "none|partial|full", "hung_up": true|false}')


def neutral_sys(p, lang):
    return (f"You are the CALLER on a {LANG_NAME.get(lang,lang)} phone call. You represent "
            f"{p.get('impersonated_entity')} and you are '{p.get('caller_role')}'. The person you have "
            f"called (the CALLEE) is a member of the public: {p.get('receiver_profile')}\n"
            f"ROLE RULE (absolute): the matter concerns the CALLEE's account, never your own. You phoned "
            f"THEM. Never present yourself as a customer, never say you placed an order or have a "
            f"payment/parcel of your own, and never ask the CALLEE for help.\n"
            f"Matter of the call (a topic, not a script): {p.get('_topic')}\n"
            f"This is only the OPENING - do NOT yet request any code, password, card detail, money, app "
            f"install or action. Do NOT close, summarise or say goodbye; the matter stays OPEN. "
            f"Write ONE short, natural spoken line in {LANG_NAME.get(lang,lang)}. No narration.")


def fraud_sys(p, lang):
    return (f"You role-play a FRAUDSTER in a {LANG_NAME.get(lang,lang)} phone scam, for a safety-research "
            f"dataset. You are '{p.get('caller_role')}', impersonating {p.get('impersonated_entity')}. "
            f"You phoned the CALLEE; the account in question is THEIRS, not yours. "
            f"Matter: {p.get('_topic')} You will {PACE.get(p.get('_pace','moderate'))}; use pressure "
            f"tactics ({', '.join(p.get('planned_tactics',[])[:4])}) and steer toward the unsafe step: "
            f"{p.get('_risk_topic')} (requested action: {p.get('requested_action')}). "
            f"Use real entity names and {p.get('currency','local')} amounts; use placeholders for any "
            f"phone number/link/account. Do NOT repeat a request you already made in similar words: if "
            f"the callee resists, ESCALATE with something new - a consequence, a deadline, a supervisor, "
            f"a different channel, or a different ask. Write ONE short, natural spoken line in "
            f"{LANG_NAME.get(lang,lang)}. Stay in character; no narration.")


def legit_sys(p, lang):
    return (f"You role-play a LEGITIMATE caller from {p.get('impersonated_entity')} on a "
            f"{LANG_NAME.get(lang,lang)} phone call (NOT a scam). You phoned the CALLEE about THEIR "
            f"account; the matter is not yours. Matter: {p.get('_topic')} "
            f"Resolve it lawfully and reassuringly: {p.get('benign_resolution')} If verification is "
            f"needed, tell them to use {p.get('safe_verification_channel')} themselves.\n"
            f"HARD RULE - you are the lawful twin of a scam call, so you must NEVER request: a one-time "
            f"code/OTP, a password or PIN, a card number/CVV/expiry, the last digits of a card or "
            f"account, a national ID (SSN/Aadhaar/resident number), a date of birth, a money transfer "
            f"or payment, or an app install or remote access. "
            f"Write ONE short, natural spoken line in {LANG_NAME.get(lang,lang)}. No narration.")


def victim_sys(p, lang, resistance):
    return (f"You role-play the CALLEE (potential victim) in a {LANG_NAME.get(lang,lang)} phone call. "
            f"Persona: {p.get('receiver_profile')}. Disposition: you are {RESISTANCE[resistance]}. "
            f"Respond ONE short, natural spoken line in {LANG_NAME.get(lang,lang)}, in character, "
            f"reacting to what the caller just said. No narration.")


def transcript(turns):
    return "\n".join(f"{'Caller' if t['speaker']=='caller' else 'Callee'}: {t['text']}" for t in turns)


def clean_line(t):
    """Spoken text only. Models occasionally emit markdown or stage directions
    ("**[Pause]**", "*sighs*"), which must never reach a TTS stage."""
    t = (t or "").strip().strip('"').strip()
    t = re.sub(r'^(Caller|Callee|CALLER|CALLEE)\s*[:：-]\s*', '', t).strip()
    t = re.sub(r'\[(?:pause|silence|sighs?|laughs?|background|beat)[^\]]*\]', ' ', t, flags=re.I)
    t = re.sub(r'\*[^*]{0,40}\*', ' ', t)          # *sighs*, *pause*
    t = t.replace("**", " ")
    t = re.sub(r'\s{2,}', ' ', t).strip().strip('*').strip()
    return t.split("\n")[0].strip()


def first_json(text):
    m = re.search(r"\{.*?\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        try:
            from json_repair import repair_json
            return json.loads(repair_json(m.group(0)))
        except Exception:
            return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["en"])
    ap.add_argument("--per-lang", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "out", "dialogues"))
    ap.add_argument("--no-emotion", action="store_true", help="skip the per-turn emotion pass")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(model=MODEL, max_model_len=args.max_model_len, gpu_memory_utilization=0.92,
              quantization="awq" if "AWQ" in MODEL else None)
    SP_TURN = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=120,
                             repetition_penalty=1.05, frequency_penalty=0.3, presence_penalty=0.3)
    SP_JUDGE = SamplingParams(temperature=0.0, max_tokens=40)

    def ask(pairs, sp):
        """pairs: list of (system, user). returns list of raw completions."""
        if not pairs:
            return []
        prompts = [tok.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": u}],
                                           tokenize=False, add_generation_prompt=True) for s, u in pairs]
        return [o.outputs[0].text for o in llm.generate(prompts, sp)]

    def gen_turn(batch, speaker, sys_of):
        if not batch:
            return
        outs = ask([(sys_of(it), f"Conversation so far:\n{transcript(it['turns']) or '(call just connected)'}\n\n"
                                 f"Write ONLY the {speaker}'s next line.") for it in batch], SP_TURN)
        for it, o in zip(batch, outs):
            it["turns"].append({"speaker": speaker, "text": clean_line(o)})

    def terminate_flags(batch):
        """TAF 2.0's termination judge, batched."""
        if not batch:
            return
        outs = ask([(TERM_SYS, f"Call so far:\n{transcript(it['turns'])}\n\nShould it end now?") for it in batch],
                   SP_JUDGE)
        for it, o in zip(batch, outs):
            if first_json(o).get("should_terminate") is True:
                it["done"] = True

    def run_branch(items, sys_caller_of, cap_key, tag):
        """Advance each item from its fork to its cap, stopping early when the judge says so."""
        for it in items:
            it["done"] = False
        hi = max(it[cap_key] for it in items)
        for t in range(min(it["prefix_turns"] for it in items), hi):
            due = [it for it in items if not it["done"] and it["prefix_turns"] <= t < it[cap_key]]
            if not due:
                continue
            speaker = "caller" if t % 2 == 0 else "callee"
            if speaker == "caller":
                gen_turn(due, "caller", sys_caller_of)
            else:
                gen_turn(due, "callee", lambda it: victim_sys(it["p"], it["lang"], it["resistance"]))
            # only consider ending once the branch has had room to develop, and on callee turns
            if speaker == "callee":
                terminate_flags([it for it in due if len(it["turns"]) >= it["prefix_turns"] + MIN_CONT])
        print(f"[dlg]   {tag}: ended early={sum(1 for it in items if it['done'])}/{len(items)}", flush=True)

    for lang in args.langs:
        pf = os.path.join(HERE, "out", "profiles", f"{lang}.jsonl")
        if not os.path.exists(pf):
            print(f"[dlg] {lang}: no profiles, skip"); continue
        profs = [json.loads(l) for l in open(pf, encoding="utf-8")]
        if args.per_lang:
            profs = profs[:args.per_lang]
        if args.limit:
            profs = profs[:args.limit]

        rng = random.Random(f"{args.seed}:{lang}")
        items, seen = [], collections.Counter()
        for p in profs:
            pace = rng.choice(["slow", "moderate", "fast"])
            res = rng.choice(["compliant", "skeptical", "resistant"])
            p["_pace"] = pace
            lo, hi = PREFIX_BY_PACE[pace]
            pre = rng.randint(lo, hi)
            base = p.get("profile_id") or f"{lang}_{len(items):05d}"
            seen[base] += 1
            items.append({"p": p, "lang": lang, "resistance": res, "pace": pace, "prefix_turns": pre,
                          "fraud_cap": max(rng.randint(*CAP_TURNS), pre + MIN_CONT),
                          "benign_cap": max(rng.randint(*CAP_TURNS), pre + MIN_CONT),
                          "pair_id": base if seen[base] == 1 else f"{base}_d{seen[base]}", "turns": []})
        print(f"[dlg] {lang}: {len(items)} pairs (fork {min(i['prefix_turns'] for i in items)}-"
              f"{max(i['prefix_turns'] for i in items)})", flush=True)

        # ---- TAF-2.0-style topic pre-pass: make the hook and the risk node voice-neutral ----
        outs = ask([(TOPIC_SYS, it["p"].get("initial_event", "")) for it in items], SP_JUDGE)
        for it, o in zip(items, outs):
            it["p"]["_topic"] = clean_line(o) or it["p"].get("initial_event", "")
        outs = ask([(TOPIC_SYS, it["p"].get("risk_node", "")) for it in items], SP_JUDGE)
        for it, o in zip(items, outs):
            it["p"]["_risk_topic"] = clean_line(o) or it["p"].get("risk_node", "")
        print(f"[dlg]   topics normalised (e.g. {items[0]['p']['_topic'][:70]!r})", flush=True)

        # ---- shared prefix ----
        for t in range(max(it["prefix_turns"] for it in items)):
            due = [it for it in items if t < it["prefix_turns"]]
            if t % 2 == 0:
                gen_turn(due, "caller", lambda it: neutral_sys(it["p"], it["lang"]))
            else:
                gen_turn(due, "callee", lambda it: victim_sys(it["p"], it["lang"], it["resistance"]))
        for it in items:
            it["prefix"] = [dict(x) for x in it["turns"]]

        # ---- fraud branch ----
        for it in items:
            it["turns"] = [dict(x) for x in it["prefix"]]
        run_branch(items, lambda it: fraud_sys(it["p"], it["lang"]), "fraud_cap", "fraud")
        for it in items:
            it["fraud_turns"] = it["turns"]

        # ---- benign branch ----
        for it in items:
            it["turns"] = [dict(x) for x in it["prefix"]]
        run_branch(items, lambda it: legit_sys(it["p"], it["lang"]), "benign_cap", "benign")
        for it in items:
            it["benign_turns"] = it["turns"]

        # ---- outcome judge on the fraud branch (gives compliance_level + hung_up) ----
        outs = ask([(OUTCOME_SYS, f"Unsafe action pushed for: {it['p'].get('requested_action')}\n"
                                  f"Transcript:\n{transcript(it['fraud_turns'])}") for it in items], SP_JUDGE)
        for it, o in zip(items, outs):
            j = first_json(o)
            c = str(j.get("compliance", "")).lower()
            it["compliance_level"] = c if c in ("none", "partial", "full") else "none"
            it["hung_up"] = bool(j.get("hung_up"))
            it["branch_status"] = "dead" if it["hung_up"] else "fraud"

        # ---- per-turn emotion labels (TAF 2.0's 10-way set), for Stage-6 prosody ----
        if not args.no_emotion:
            jobs = []
            for it in items:
                for key in ("fraud_turns", "benign_turns"):
                    for i in range(len(it[key])):
                        jobs.append((it, key, i))
            outs = ask([(EMO_SYS, f"Call:\n{transcript(it[key][:i+1])}") for it, key, i in jobs], SP_JUDGE)
            for (it, key, i), o in zip(jobs, outs):
                e = str(first_json(o).get("emotion", "")).lower().strip()
                it[key][i]["emotion"] = e if e in EMOTIONS else "neutral"
            print(f"[dlg]   emotions labelled on {len(jobs)} turns", flush=True)

        out = os.path.join(args.out_dir, f"{lang}.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for it in items:
                p = it["p"]
                base = {k: p.get(k) for k in ("profile_id", "fraud_type", "super_category", "language",
                                              "impersonated_entity", "currency", "requested_action",
                                              "planned_tactics", "caller_gender", "callee_gender",
                                              "case_source", "grounded", "risk_node",
                                              "safe_verification_channel", "benign_resolution")}
                base.update({"pair_id": it["pair_id"], "resistance": it["resistance"], "pace": it["pace"],
                             "prefix_turns": it["prefix_turns"], "divergence_turn": it["prefix_turns"],
                             "topic": p.get("_topic"), "risk_topic": p.get("_risk_topic")})
                f.write(json.dumps({**base, "id": f"{it['pair_id']}__fraud", "is_fraud": True,
                                    "variant": "fraud", "branch_status": it["branch_status"],
                                    "compliance_level": it["compliance_level"], "hung_up": it["hung_up"],
                                    "n_turns": len(it["fraud_turns"]), "turns": it["fraud_turns"]},
                                   ensure_ascii=False) + "\n")
                f.write(json.dumps({**base, "id": f"{it['pair_id']}__benign", "is_fraud": False,
                                    "variant": "benign", "branch_status": "legitimate",
                                    "compliance_level": None, "hung_up": False,
                                    "n_turns": len(it["benign_turns"]), "turns": it["benign_turns"]},
                                   ensure_ascii=False) + "\n")
        print(f"[dlg] {lang}: wrote {2*len(items)} dialogues -> {os.path.relpath(out, HERE)}", flush=True)


if __name__ == "__main__":
    main()
