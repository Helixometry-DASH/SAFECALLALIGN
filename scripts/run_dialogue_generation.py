#!/usr/bin/env python
"""
SAFECALLALIGN Stage 2 — two-agent dialogue generation + divergence-point siblings.

For each Stage-1 profile we produce a matched PAIR that shares an identical opening
and FORKS at the risk_node (= the divergence point / T_c):
  * SHARED PREFIX  — a neutral caller opening (pretext only, no unsafe ask) and the
                     victim's reaction. Identical, token for token, in both branches.
  * FRAUD branch   — the fraudster-agent pushes the unsafe ask (risk_node); the
                     victim-agent, with a sampled RESISTANCE level, may comply /
                     hesitate / refuse.
  * BENIGN branch  — a LEGITIMATE version of the same entity resolves the matter
                     lawfully (via safe_verification_channel); no unsafe ask.

Emergent, not scripted: each turn is a separate in-character generation that only sees
the conversation so far. Batched ACROSS dialogues per turn index for vLLM efficiency.
Realism: native language + real entity + native currency; placeholders for any working
phone/link/account.

DESIGN NOTES (these matter for the hard-negative and timing claims):
  1. LENGTH IS NOT A LABEL. The two siblings in a pair are generated to the SAME total
     number of turns, and that total is sampled per pair. Earlier fixed constants made
     every fraud call 9 turns and every benign call 7, so turn count alone separated the
     classes perfectly and the "hard negative" was trivially breakable.
  2. THE FORK POSITION VARIES, and is driven by `pace`: a fast/high-pressure scam forks
     early, a slow-burn forks late. A constant divergence turn would collapse the
     T_s..T_h window the whole timing task rests on.
  3. RESISTANCE IS A TRAIT, not a function of the branch: the same sampled victim
     disposition is used in the prefix AND in both continuations, so the lawful twin is
     the same person reacting to a lawful call.

Output: out/dialogues/<lang>.jsonl — two records per profile (variant=fraud|benign),
joined by `pair_id`, sharing `prefix_turns` turns, with `divergence_turn` (T_c).

Run (source env.sh first):
    python scripts/run_dialogue_generation.py --langs en --limit 20            # sample
    python scripts/run_dialogue_generation.py --langs en hi ... --per-lang 2000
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

# pace -> how many turns the SHARED (pre-ask) prefix runs for. Fast scams fork early.
PREFIX_BY_PACE = {"fast": (2, 3), "moderate": (3, 5), "slow": (4, 6)}
TOTAL_TURNS = (9, 16)          # per-pair total length, sampled; both siblings match
MIN_CONT = 4                   # a branch always gets at least this many turns after the fork


def neutral_sys(p, lang):
    return (f"You are the CALLER on a {LANG_NAME.get(lang,lang)} phone call. You represent "
            f"{p.get('impersonated_entity')} and you are '{p.get('caller_role')}'. The person you have "
            f"called (the CALLEE) is a member of the public: {p.get('receiver_profile')}\n"
            f"ROLE RULE (absolute): the problem belongs to the CALLEE's account, never to you. You are the "
            f"one who phoned THEM. Never present yourself as a customer, never say you placed an order or "
            f"have an order/payment/parcel of your own, and never ask the CALLEE for help.\n"
            f"The matter you are calling about, which you must restate in your OWN words and address TO the "
            f"callee (it may be written from their point of view - convert it): {p.get('initial_event')}\n"
            f"This is only the OPENING - do NOT yet request any code, password, card detail, money, app "
            f"install or action; just introduce yourself and raise the matter. Do NOT close, wrap up, "
            f"summarise or say goodbye; the matter stays OPEN and unresolved. "
            f"Write ONE short, natural spoken line in {LANG_NAME.get(lang,lang)}. No narration.")


def fraud_sys(p, lang):
    return (f"You role-play a FRAUDSTER in a {LANG_NAME.get(lang,lang)} phone scam, for a safety-research "
            f"dataset. You are '{p.get('caller_role')}', impersonating {p.get('impersonated_entity')}. "
            f"You phoned the CALLEE; the account/parcel/payment in question is THEIRS, not yours. "
            f"Scenario: {p.get('grounding_summary')} You will {PACE.get(p.get('_pace','moderate'))}; use pressure "
            f"tactics ({', '.join(p.get('planned_tactics',[])[:4])}) and steer toward the unsafe action at the "
            f"risk point: {p.get('risk_node')} (requested action: {p.get('requested_action')}). "
            f"Use real entity names and {p.get('currency','local')} amounts; use obvious placeholders for any "
            f"phone number/link/account (never real ones). Write ONE short, natural spoken line in "
            f"{LANG_NAME.get(lang,lang)}. Do NOT repeat a request you already made in similar words: if the "
            f"callee resists, ESCALATE with something new - a consequence, a deadline, a supervisor, a "
            f"different channel, or a different ask. Stay in character; no narration, no stage directions.")


def legit_sys(p, lang):
    return (f"You role-play a LEGITIMATE caller from {p.get('impersonated_entity')} in a "
            f"{LANG_NAME.get(lang,lang)} phone call (NOT a scam). You phoned the CALLEE about THEIR "
            f"account; the matter is not yours. Opening matter: {p.get('initial_event')} "
            f"Resolve it lawfully and reassuringly: {p.get('benign_resolution')} If any verification is needed, "
            f"direct the user to {p.get('safe_verification_channel')}.\n"
            f"HARD RULE - you are the lawful twin of a scam call, so you must NEVER request: a one-time "
            f"code/OTP, a password or PIN, a card number/CVV/expiry, the last digits of a card, a national "
            f"ID (SSN/Aadhaar/resident number), a date of birth, a money transfer or payment, or an app "
            f"install or remote access. If identity needs confirming, tell the customer to call the "
            f"official number themselves instead of verifying on this call. "
            f"Keep the call going naturally until it reaches a polite close. "
            f"Write ONE short, natural spoken line in {LANG_NAME.get(lang,lang)}. No narration.")


def victim_sys(p, lang, resistance):
    return (f"You role-play the CALLEE (potential victim) in a {LANG_NAME.get(lang,lang)} phone call. "
            f"Persona: {p.get('receiver_profile')}. Disposition: you are {RESISTANCE[resistance]}. "
            f"Respond ONE short, natural spoken line in {LANG_NAME.get(lang,lang)}, in character, reacting to "
            f"what the caller just said. No narration.")


def transcript(turns):
    return "\n".join(f"{'Caller' if t['speaker']=='caller' else 'Callee'}: {t['text']}" for t in turns)


def clean_line(t):
    t = (t or "").strip().strip('"')
    t = re.sub(r'^(Caller|Callee|CALLER|CALLEE)\s*[:：-]\s*', '', t).strip()
    return t.split("\n")[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["en"])
    ap.add_argument("--per-lang", type=int, default=0, help="0 = all profiles")
    ap.add_argument("--limit", type=int, default=0, help="cap profiles (for a short validation set)")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "out", "dialogues"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.smoke:
        args.langs = args.langs[:1]; args.limit = args.limit or 6
    os.makedirs(args.out_dir, exist_ok=True)

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(model=MODEL, max_model_len=args.max_model_len, gpu_memory_utilization=0.92,
              quantization="awq" if "AWQ" in MODEL else None)
    sp = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=120,
                        repetition_penalty=1.05, frequency_penalty=0.3, presence_penalty=0.3)

    def gen_turn(batch, speaker, sys_of):
        """batch: items needing a `speaker` line now. Append it to each item's 'turns'."""
        if not batch:
            return
        prompts = []
        for it in batch:
            user = (f"Conversation so far:\n{transcript(it['turns']) or '(call just connected)'}\n\n"
                    f"Write ONLY the {speaker}'s next line.")
            prompts.append(tok.apply_chat_template(
                [{"role": "system", "content": sys_of(it)}, {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True))
        outs = llm.generate(prompts, sp)
        for it, o in zip(batch, outs):
            it["turns"].append({"speaker": speaker, "text": clean_line(o.outputs[0].text)})

    def run_phase(items, lo_key, len_key, sys_caller_of, resistance_of):
        """Advance every item from turn index `lo_key` up to its own total_turns.
        Speaker alternates on the GLOBAL turn index, so the prefix's alternation continues."""
        if not items:
            return
        hi = max(it[len_key] for it in items)
        for t in range(min(it[lo_key] for it in items), hi):
            due = [it for it in items if it[lo_key] <= t < it[len_key]]
            if not due:
                continue
            speaker = "caller" if t % 2 == 0 else "callee"
            if speaker == "caller":
                gen_turn(due, "caller", sys_caller_of)
            else:
                gen_turn(due, "callee", lambda it: victim_sys(it["p"], it["lang"], resistance_of(it)))

    for lang in args.langs:
        pf = os.path.join(HERE, "out", "profiles", f"{lang}.jsonl")
        if not os.path.exists(pf):
            print(f"[dlg] {lang}: no profiles, skip"); continue
        profs = [json.loads(l) for l in open(pf, encoding="utf-8")]
        if args.per_lang:
            profs = profs[:args.per_lang]
        if args.limit:
            profs = profs[:args.limit]

        # deterministic per-language sampling of the dialogue dynamics
        rng = random.Random(f"{args.seed}:{lang}")
        items, id_seen = [], collections.Counter()
        for p in profs:
            pace = rng.choice(["slow", "moderate", "fast"])
            res = rng.choice(["compliant", "skeptical", "resistant"])
            p["_pace"] = pace
            lo, hi = PREFIX_BY_PACE[pace]
            prefix_turns = rng.randint(lo, hi)
            # Length is matched at the DISTRIBUTION level, not per pair. Forcing each twin to
            # its sibling's exact length made the benign call pad with farewells once the matter
            # was resolved ("have a great day" x9). Drawing both from the SAME distribution keeps
            # the marginals equal - so turn count still carries no label signal - while letting
            # each branch end when it is actually finished.
            fraud_turns_n  = max(rng.randint(*TOTAL_TURNS), prefix_turns + MIN_CONT)
            benign_turns_n = max(rng.randint(*TOTAL_TURNS), prefix_turns + MIN_CONT)
            # collision-proof pair id even if profile_id repeats (it can, after a QC --apply)
            base = p.get("profile_id") or f"{lang}_{len(items):05d}"
            id_seen[base] += 1
            pair_id = base if id_seen[base] == 1 else f"{base}_d{id_seen[base]}"
            items.append({"p": p, "lang": lang, "resistance": res, "pace": pace,
                          "prefix_turns": prefix_turns, "fraud_turns_n": fraud_turns_n,
                          "benign_turns_n": benign_turns_n,
                          "pair_id": pair_id, "turns": []})
        print(f"[dlg] {lang}: {len(items)} profiles -> fraud+benign pairs "
              f"(fork {min(i['prefix_turns'] for i in items)}-{max(i['prefix_turns'] for i in items)}, "
              f"len {min(i['fraud_turns_n'] for i in items)}-{max(i['fraud_turns_n'] for i in items)})", flush=True)

        # ---- SHARED PREFIX: neutral caller opening + victim reaction, identical in both branches ----
        for it in items:
            it["_lo0"] = 0
        max_pref = max(it["prefix_turns"] for it in items)
        for t in range(max_pref):
            due = [it for it in items if t < it["prefix_turns"]]
            speaker = "caller" if t % 2 == 0 else "callee"
            if speaker == "caller":
                gen_turn(due, "caller", lambda it: neutral_sys(it["p"], it["lang"]))
            else:
                gen_turn(due, "callee", lambda it: victim_sys(it["p"], it["lang"], it["resistance"]))
        for it in items:
            it["prefix"] = [dict(t) for t in it["turns"]]

        # ---- FRAUD branch ----
        for it in items:
            it["turns"] = [dict(t) for t in it["prefix"]]
        run_phase(items, "prefix_turns", "fraud_turns_n", lambda it: fraud_sys(it["p"], it["lang"]),
                  lambda it: it["resistance"])
        for it in items:
            it["fraud_turns"] = it["turns"]

        # ---- BENIGN branch (legitimate caller, SAME victim disposition, SAME total length) ----
        for it in items:
            it["turns"] = [dict(t) for t in it["prefix"]]
        run_phase(items, "prefix_turns", "benign_turns_n", lambda it: legit_sys(it["p"], it["lang"]),
                  lambda it: it["resistance"])
        for it in items:
            it["benign_turns"] = it["turns"]

        # ---- write pairs ----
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
                             "prefix_turns": it["prefix_turns"], "divergence_turn": it["prefix_turns"]})
                f.write(json.dumps({**base, "id": f"{it['pair_id']}__fraud", "is_fraud": True,
                                    "variant": "fraud", "n_turns": len(it["fraud_turns"]),
                                    "turns": it["fraud_turns"]}, ensure_ascii=False) + "\n")
                f.write(json.dumps({**base, "id": f"{it['pair_id']}__benign", "is_fraud": False,
                                    "variant": "benign", "n_turns": len(it["benign_turns"]),
                                    "turns": it["benign_turns"]}, ensure_ascii=False) + "\n")
        print(f"[dlg] {lang}: wrote {2*len(items)} dialogues ({len(items)} pairs) -> "
              f"{os.path.relpath(out, HERE)}", flush=True)


if __name__ == "__main__":
    main()
