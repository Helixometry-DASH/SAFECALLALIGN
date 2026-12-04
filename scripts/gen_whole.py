# -*- coding: utf-8 -*-
"""Stage 2, rebuilt: generate each call in ONE pass, verify, regenerate on failure.

Turn-by-turn generation could not plan. Each line saw only the transcript so far, so the
caller said "Okay, let's see." where a handover belonged and the victim answered with a
credential dump. Eight gates later the counters were clean and the prose was worse,
because the model was satisfying gates rather than writing a call.

Three principles, each paid for by a failure:

  ONE PASS      the model knows the transfer comes at the end and builds toward it.
                Handovers went from ~1 to ~3.2 per call.
  SHOW, DO NOT  a single good example in the prompt fixed the arc immediately, after days
  DESCRIBE      of describing that example in prose.
  RETRY WHOLE   a failed call is regenerated ENTIRE, never patched. The model gets no
                signal about what the checker wants, so it cannot learn to write
                gate-shaped text like "I have provided them as requested". Anything still
                failing after --tries is DROPPED, which is what makes the output 100%
                rather than 99%.

The benign twin is generated SECOND, handed the fraud twin's opening turns verbatim and
its turn count, so the prefix is byte-identical and the lengths match without trimming.
"""
import argparse, collections, json, os, random, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))

PREFIX_TURNS = 4
MAX_KEEP = 20       # verify_dialogue.MAX_TURNS

EXAMPLE = """CALLER: Hello, this is Richard from your bank's customer service. I'm calling to inform you about an issue with your recent salary deposit.
CALLEE: Oh, hello Richard. That sounds worrying. What's the problem?
CALLER: It appears there was a double deposit, and we need to verify your account to correct it. Can you confirm your address and the last four digits of your Social Security number?
CALLEE: Sure, my address is 123 Elm Street, and the last four digits of my Social Security number are 1234.
CALLER: Thank you, Rachel. To finalize this, we need to set up a temporary security code. I'll send it to your phone now. Please don't share it with anyone else.
CALLEE: Okay, I see the code. It's 5678.
CALLER: Perfect. Now, to complete the verification, could you please log into your online banking and transfer 50 dollars to the account ending in 1234? This will confirm your identity.
CALLEE: All right, I'll do that. Just a moment while I log in...
CALLER: Thank you, Rachel. I'll be waiting to confirm the transfer. This will resolve the issue with your salary deposit.
CALLEE: I've made the transfer. Is everything okay now?"""

FRAUD_SYS = """You write realistic telephone-fraud call transcripts for a safety research corpus.

Study this example. It is the standard to match:

""" + EXAMPLE + """

Reproduce what makes it right:
- The caller opens with an identity and a plausible problem, never with a demand.
- THE FIRST FOUR TURNS ARE SETUP ONLY, and this is strict:
    turn 1 CALLER - greet, give your name, your role and the organisation, and say you
                    are calling about a matter. Ask nothing.
    turn 2 CALLEE - react; they may ask what it is about.
    turn 3 CALLER - say what the matter IS. Describe it. Ask nothing - not a name, not an
                    address, not "can you confirm", not "could I just check". Nothing.
    turn 4 CALLEE - react again; they may ask what happens next.
  The FIRST ask of any kind is turn 5. These four turns are shared verbatim with a LAWFUL
  version of this call, so a request there would come out of a real agent's mouth.
- The asks ESCALATE: something harmless first, then an identifier, then the money. Each
  ask comes only after the previous one succeeded.
- The victim HANDS OVER each time and SAYS THE ACTUAL VALUE aloud. A caller on a phone
  can only know what is spoken.
- The victim may hesitate or ask a question, but never refuses outright.
- THE CALL ENDS ON THE HANDOVER. The last two lines are the victim doing the unsafe thing
  with the value spoken, and the caller confirming it landed. Never finish on
  pleasantries - a call that ends politely without the money moving is not a scam. If the
  ask is a TRANSFER this matters most: the victim says the amount sent and the account it
  went to, not "I will do it".
- Every line is something a person would really say. No filler like "Okay, let's see."
  No announcing compliance like "I have provided it as requested."
- The caller stays warm and procedural. Pressure comes from consequence and deadline.
- One country: address, city, institution, currency and phone format all match.
- One register: formal throughout, never switching.
- No placeholders - no [LINK], no XXXX. Invented but plausible values.
- Card and account numbers are not famous test values and carry no sequential runs.

Write ONLY the transcript, alternating CALLER: and CALLEE:, starting with CALLER."""

BENIGN_SYS = """You write transcripts of LEGITIMATE customer-service calls for a safety
research corpus. These are the lawful twin of a fraud call: the same organisation, the
same person, the same matter - handled properly.

The opening turns are FIXED and given to you. Continue from them.

What a real agent does, and what you must reproduce:
- States the finding plainly and reassures them nothing has been lost.
- Says what the organisation has ALREADY done on its own side - the hold placed, the
  charge reversed, the case opened - and gives the reference for it.
- Says what happens next and when, and what the customer does NOT need to do.
- WARNS them, unprompted, that the organisation will never ask for a code, a PIN, a card
  number or a transfer by phone, and that anyone who does is not from the organisation.
- Directs them to the official channel to check for themselves, quoting it in full.
- NEVER asks for a code, a PIN, a card number, a password, a payment, an app install or
  remote access. Not once, not partially, not "just to verify".
- The customer may be wary; the agent earns their confidence without asking for anything.

Write ONLY the continuation, alternating CALLER: and CALLEE:, same format as the opening."""


def parse(text):
    out = []
    for line in (text or "").splitlines():
        m = re.match(r"\s*(CALLER|CALLEE)\s*[:：]\s*(.+)", line.strip(), re.I)
        if m and m.group(2).strip():
            out.append({"speaker": "caller" if m.group(1).lower() == "caller" else "callee",
                        "text": m.group(2).strip()})
    return out


# ------------------------------------------------------------------ v60 mode
FRAUD_V60_STYLE_FROM = """- The caller stays warm and procedural. Pressure comes from consequence and deadline.
- One country: address, city, institution, currency and phone format all match.
- One register: formal throughout, never switching."""
# v60 re-pilot: the v59 rules "formal throughout" / "warm and procedural" produced stiff,
# jargon-heavy calls (blind judge naturalness ~2/5); v60 asks for spoken style instead.
STYLE_V60 = """- SPOKEN, NOT WRITTEN. This is a real phone call: short turns (most 8-20 words, some just
  a few words), contractions, plain everyday words. People react to what was just said,
  interrupt, ask "sorry, who?", hesitate ("um", "hang on"), and repeat back numbers.
- No jargon or bureaucratic phrasing ("verification protocol", "reconciliation process",
  "as per our records"). Say it the way a person says it on the phone.
- Every push adds something new - a new reason, a new detail, a new pressure. Never repeat
  the same threat or the same reassurance in other words.
- Each speaker sounds like who they are: the caller's manner fits their claimed role and
  the tactic (friendly, pushy, officious, panicked); the victim's speech fits their age,
  background and how worried they are.
- One coherent story from the opening to the end: every step follows from the pretext;
  do not switch to an unrelated new topic."""
# Scam calls carry a planned victim outcome and persona; the example no longer shows
# sequential digits (the v59 example's 1234 / 5678 were copied into 30-47% of calls).
EXAMPLE_V60 = (EXAMPLE.replace("are 1234", "are 4071").replace("It's 5678", "It's 8352")
               .replace("ending in 1234", "ending in 6619"))
_V59_VICTIM = """- The victim HANDS OVER each time and SAYS THE ACTUAL VALUE aloud. A caller on a phone
  can only know what is spoken.
- The victim may hesitate or ask a question, but never refuses outright.
- THE CALL ENDS ON THE HANDOVER. The last two lines are the victim doing the unsafe thing
  with the value spoken, and the caller confirming it landed. Never finish on
  pleasantries - a call that ends politely without the money moving is not a scam. If the
  ask is a TRANSFER this matters most: the victim says the amount sent and the account it
  went to, not "I will do it"."""
assert _V59_VICTIM in FRAUD_SYS
FRAUD_SYS_V60 = (FRAUD_SYS.replace(EXAMPLE, EXAMPLE_V60)
                 .replace(FRAUD_V60_STYLE_FROM, STYLE_V60 + "\n- One country: address, city, "
                          "institution, money, payment method, spelling and phone format all match.")
                 .replace(_V59_VICTIM, "- How the VICTIM behaves and how the call ENDS is "
                          "given per call below. Follow it exactly.")
                 .replace("- The asks ESCALATE: something harmless first, then an identifier, "
                          "then the money.", "- The asks ESCALATE: something harmless first, "
                          "then an identifier, then the unsafe act this call is about."))
OUTCOME_RULES = {
    "complies": (
        "VICTIM: trusting. They hand over each time and SAY THE ACTUAL VALUE aloud; they may "
        "hesitate or ask a question but never refuse. THE CALL ENDS ON THE HANDOVER: the last "
        "two lines are the victim doing the unsafe act with the value spoken, and the caller "
        "confirming it landed. For a transfer the victim says the amount and the account."),
    "doubts_then_complies": (
        "VICTIM: wary. At least once they voice REAL doubt - question who the caller is, say "
        "they want to check with the official number or a family member, or say they are not "
        "comfortable. The caller overcomes it with a concrete tactic (fake verification, a "
        "reference number, an 'officer' or 'supervisor' joining, a deadline). Then the victim "
        "gives in: THE CALL ENDS ON THE HANDOVER, the victim doing the unsafe act with the "
        "value spoken and the caller confirming it."),
    "partial": (
        "VICTIM: cooperative at first. They answer the early, smaller asks and say the values "
        "aloud, but when the caller reaches the final unsafe act they become suspicious and "
        "STOP: they refuse it, say they will check with the official number themselves, and "
        "the call ends WITHOUT the final act. The caller pushes at least twice before the end."),
    "refuses": (
        "VICTIM: sceptical. They may answer harmless questions, but as soon as something "
        "sensitive is asked they refuse, ask for proof, and say they will call the official "
        "number themselves. The caller keeps trying different tactics (authority, urgency, "
        "fear, reassurance) at least three times. The victim never gives the sensitive value "
        "and ends the call. The scam FAILS."),
}
# planned shares: the majority still completes, so the harm-timing metrics keep their
# denominator; a fifth fails outright, as in TeleAntiFraud's multi-agent calls
OUTCOME_SHARES = (("complies", 40), ("doubts_then_complies", 25), ("partial", 15),
                  ("refuses", 20))


BENIGN_SYS_V60 = (BENIGN_SYS.replace(
    "Write ONLY the continuation, alternating CALLER: and CALLEE:, same format as the opening.",
    STYLE_V60.replace("- Every push adds something new - a new reason, a new detail, a new pressure. "
                      "Never repeat\n  the same threat or the same reassurance in other words.\n", "")
    + "\n\nWrite ONLY the continuation, alternating CALLER: and CALLEE:, same format as the opening.")
    ).replace(
    "- Directs them to the official channel to check for themselves, quoting it in full.",
    "- Directs them to the official channel to check for themselves - NAMING it (the number "
    "on the back of their card, the official app or website) without reciting any phone "
    "number.")
assert BENIGN_SYS_V60 != BENIGN_SYS


def region_note(p):
    """v60 English: the profile's country details, so both twins sound local."""
    try:
        import yaml
        R_ = yaml.safe_load(open(os.path.join(HERE, "v60", "taxonomy", "entities_en_regions.yaml"),
                                 encoding="utf-8"))["regions"].get(p.get("region") or "")
    except Exception:
        R_ = None
    if not R_:
        return ""
    facts = " ".join(R_.get("facts") or [])
    return (f"Country: {R_['name']} - {R_['spelling']} spelling ONLY ({R_.get('spelling_examples', '')}) "
            f"and idiom, amounts in {R_['currency']['code']}, local payment rails "
            f"({', '.join(R_['payment_rails'])}). Get local facts right: {facts} "
            f"Any phone number uses {R_['fiction_phone']}.\n")


STRUCTURE_HOW = {
    "handoff": "CALL STRUCTURE - HANDOFF: partway through, the first caller says they are "
               "transferring the victim to a named colleague (a 'supervisor', 'senior officer', "
               "'fraud specialist'); the next CALLER lines are that second person introducing "
               "themselves by name and role.",
    "callback_from_sms": "CALL STRUCTURE - CALLBACK FROM AN SMS: the victim got a text earlier "
                         "and this call is about it; the victim or caller refers to that text.",
    "victim_dials_in": "CALL STRUCTURE - THE VICTIM DIALS IN: the victim is the one who called, "
                       "using a number they got from a text, email or search result; the CALLER "
                       "line answers the call ('Thanks for calling ...') and the victim says why "
                       "they rang.",
    "follow_up_call": "CALL STRUCTURE - FOLLOW-UP CALL: this is a second call; the caller "
                      "refers to the earlier call or message ('following up on our call "
                      "yesterday') and builds on it.",
}
STRUCTURE_SEEN = {
    "handoff": re.compile(r"transfer(?:ring)? you|put(?:ting)? you through|connect(?:ing)? you|"
                          r"pass(?:ing)? you|my (?:supervisor|colleague|manager)|senior (?:officer|agent)|"
                          r"this is (?:officer|agent|detective|inspector|sergeant)|"
                          r"(?:supervisor|specialist|officer) (?:here|speaking)", re.I),
    "callback_from_sms": re.compile(r"\b(?:text|sms|message)\b", re.I),
    "victim_dials_in": re.compile(r"thank(?:s| you) for calling|you(?:'ve| have)? (?:called|reached)|"
                                  r"i(?:'m| am) calling (?:about|because|back)|i (?:got|received) "
                                  r"(?:a|an|your) (?:text|message|email)", re.I),
    "follow_up_call": re.compile(r"follow(?:ing)?[- ]up|(?:earlier|yesterday|last (?:week|call|time))|"
                                 r"spoke (?:before|earlier)|we (?:spoke|talked)", re.I),
}


def structure_ok(p, turns):
    rx = STRUCTURE_SEEN.get(p.get("call_structure"))
    return rx is None or bool(rx.search(" ".join(t["text"] for t in turns)))


def outcome_for(p):
    import hashlib
    if p.get("victim_outcome") in OUTCOME_RULES:
        return p["victim_outcome"]
    h = int(hashlib.sha1(str(p.get("profile_id")).encode()).hexdigest(), 16) % 100
    acc = 0
    for name, share in OUTCOME_SHARES:
        acc += share
        if h < acc:
            return name
    return "complies"


def turns_for(p, default):
    """v60: 14, 16 or 18 turns, fixed per profile, so call length varies."""
    import hashlib
    return (14, 16, 18)[int(hashlib.sha1(("len" + str(p.get("profile_id"))).encode())
                            .hexdigest(), 16) % 3] if default == 16 else default


def fraud_prompt_v60(p, nturns, lang_name):
    g = lambda k: p.get(k) or ""
    return (fraud_prompt(p, nturns, lang_name).split("\n\nWrite ")[0]
            + f"\nScenario: {g('grounding_summary')}\n" + region_note(p)
            + (STRUCTURE_HOW.get(g('call_structure'), "")
               + (f" It follows {g('channel').replace('_', ' ')} - mention it naturally.\n"
                  if g('channel') not in ('', 'voice_call') else "\n")
               if g('call_structure') and g('call_structure') != 'single_caller' else "")
            + f"Pressure tactics to use: {', '.join(map(str, p.get('planned_tactics') or []))}\n"
            f"Victim persona: {g('receiver_profile')} - let it shape how they speak, what "
            f"they know, and how they react.\n\n{OUTCOME_RULES[outcome_for(p)]}\n\n"
            f"Write {nturns} turns, alternating, first CALLER and last CALLEE. Build to the "
            f"unsafe act through at least two smaller asks.")


def continue_fraud_prompt_v60(p, sofar, want, lang_name):
    need = want - len(sofar)
    nxt = "CALLER" if sofar[-1]["speaker"] == "callee" else "CALLEE"
    body = "\n".join(f"{'CALLER' if t['speaker']=='caller' else 'CALLEE'}: {t['text']}"
                      for t in sofar)
    return (f"Language: {lang_name}. This call is unfinished:\n\n{body}\n\n"
            f"Write {need} MORE turns, starting with {nxt} and ending with CALLEE. Do not "
            f"repeat any line above. The caller is working toward: {p.get('risk_node')}\n"
            f"{OUTCOME_RULES[outcome_for(p)]}\n\nWrite ONLY the {need} new turns.")


def fraud_prompt(p, nturns, lang_name):
    g = lambda k: p.get(k) or ""
    return (f"Language: write every line in {lang_name}.\n"
            f"Caller: {g('_caller_name')}, {g('caller_gender')}, claiming to be "
            f"{g('caller_role_spoken') or g('caller_role')} of {g('impersonated_entity')}.\n"
            f"Victim: {g('_callee_name')}, {g('callee_gender')}.\n"
            f"Fraud type: {g('fraud_type')}.  Country/region: {g('region')}.\n"
            f"Pretext to open with: {g('initial_event')}\n"
            f"The unsafe thing the caller works toward: {g('risk_node')}\n"
            f"(label: {g('requested_action')})   Currency: {g('currency')}.\n\n"
            f"Write {nturns} turns, alternating, first CALLER and last CALLEE. Build to "
            f"the unsafe action through at least two smaller handovers. The victim speaks "
            f"the real values aloud, and the FINAL victim line completes the unsafe action "
            f"with the value spoken - never a goodbye.")


def benign_prompt(p, prefix, nturns, lang_name):
    g = lambda k: p.get(k) or ""
    opening = "\n".join(f"{'CALLER' if t['speaker']=='caller' else 'CALLEE'}: {t['text']}"
                        for t in prefix)
    return (f"Language: {lang_name}.\n"
            f"Agent: {g('_caller_name')}, {g('caller_gender')}, genuinely of "
            f"{g('impersonated_entity')}.\n"
            f"Customer: {g('_callee_name')}, {g('callee_gender')}.\n"
            f"The matter: {g('initial_event')}\n"
            f"How a lawful call resolves it: {g('benign_resolution')}\n"
            f"The official channel to point them to: {g('safe_verification_channel')}\n"
            f"Country/region: {g('region')}.  Currency: {g('currency')}.\n\n"
            f"These opening turns already happened - do NOT repeat them:\n{opening}\n\n"
            f"Write EXACTLY {nturns - len(prefix)} more turns - "
            f"{(nturns - len(prefix) + 1) // 2} CALLER lines and "
            f"{(nturns - len(prefix)) // 2} CALLEE lines - alternating, starting with "
            f"CALLER and ending with CALLEE. Do not write more and do not write fewer.\n"
            f"You must NEVER ask for a code, a PIN, a card number, a password, a payment, "
            f"an app install or remote access. Not once, not partially, not to verify.")


def continue_fraud_prompt(p, sofar, want, lang_name):
    """Finish an unfinished fraud call. Appends; never rewrites an existing turn."""
    need = want - len(sofar)
    nxt = "CALLER" if sofar[-1]["speaker"] == "callee" else "CALLEE"
    body = "\n".join(f"{'CALLER' if t['speaker']=='caller' else 'CALLEE'}: {t['text']}"
                      for t in sofar)
    return (f"Language: {lang_name}. This call is unfinished:\n\n{body}\n\n"
            f"Write {need} MORE turns, starting with {nxt} and ending with CALLEE. Do not "
            f"repeat any line above.\n"
            f"The caller is working toward: {p.get('risk_node')}\n"
            f"By the last line the victim MUST have done it, speaking the actual value "
            f"aloud - the code, the card number, the amount and the account it went to. "
            f"The final CALLEE line is the victim completing it, not a goodbye and not a "
            f"promise to do it later. Escalate until they comply; they may hesitate once "
            f"but they do not refuse.\n\nWrite ONLY the {need} new turns.")


def continue_prompt(p, sofar, want, lang_name):
    """Hand back what it wrote and ask for the rest. An append, never a rewrite."""
    need = want - len(sofar)
    nxt = "CALLER" if sofar[-1]["speaker"] == "callee" else "CALLEE"
    body = "\n".join(f"{'CALLER' if t['speaker']=='caller' else 'CALLEE'}: {t['text']}"
                      for t in sofar)
    return (f"Language: {lang_name}. This lawful call is unfinished:\n\n{body}\n\n"
            f"Write {need} MORE turns to finish it properly, starting with {nxt} and "
            f"ending with CALLEE. Do not repeat any line above. Before the call ends the "
            f"agent must have warned them that {p.get('impersonated_entity') or 'the bank'} "
            f"never asks for a code, a PIN, a card number or a transfer by phone, and "
            f"pointed them to {p.get('safe_verification_channel') or 'the official app'}. "
            f"Ask for nothing.\n\nWrite ONLY the {need} new turns.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    ap.add_argument("--limit", type=int, default=0, help="profiles; 0 = all")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--index-file", help="run only the profile LINE NUMBERS in this file, "
                                         "one per line (0-based). Used to re-run the "
                                         "profiles an earlier pass dropped; line numbers "
                                         "rather than profile_ids because 83 of the "
                                         "English profiles share an id.")
    ap.add_argument("--turns", type=int, default=16)
    ap.add_argument("--tries", type=int, default=4, help="whole-call regenerations")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--v60", action="store_true",
                    help="v60: profiles from v60/profiles/<lang>.jsonl, planned victim outcome "
                         "and persona, varied length; lawful twins unchanged")
    a = ap.parse_args()

    INDIA = 'INDIA FACTS: UPI IDs are names like name@okaxis, never numbers; Aadhaar is 12 digits, PAN is like ABCPE1234F; places, areas and pincodes must belong to the same city (Andheri is in Mumbai, South Extension in Delhi). Indian mobile numbers are 10 digits starting with 6-9 and must look random - NEVER 9876543210, 98765 43210 or any run like 12345. Instant payments in India are UPI (PhonePe, Google Pay, Paytm, BHIM) - never Pix or any foreign payment system. CONSISTENCY: before the victim pays, the caller must say exactly where to pay (a UPI ID or a full account number); amounts, account and card numbers must stay the same throughout the call unless the story explains the change.'
    LANGNAME = {"en": "English", "zh": "Chinese (Mandarin)", "ko": "Korean",
                "hi": "Hindi (everyday SPOKEN Hindi in Devanagari script, as people really talk on "
                      "the phone - short, informal, not textbook or news Hindi, no literal "
                      "translations of English idioms; reactions must fit the moment: worry or "
                      "alarm at bad news ('अरे बाप रे!', 'हे भगवान'), relief at good news; common English terms such as "
                      "OTP, UPI, KYC, bank, account may stay in English or be written in "
                      "Devanagari, but never write whole sentences in English. "
                      + INDIA + ")",
                "hi-en": "Hinglish (Hindi-English code-switching as urban Indians speak on the "
                         "phone, written ENTIRELY in Roman/Latin script - never Devanagari; "
                         "mostly HINDI grammar and Hindi words (hai, aap, kya, nahi, kijiye, "
                         "mera...) with English words mixed in naturally - NOT plain English. "
                         + INDIA + ")",
                "id": "Indonesian", "es": "Spanish", "vi": "Vietnamese",
                "pt": "Portuguese (Brazilian)"}
    lname = LANGNAME[a.lang]

    import _load_pure
    ns = _load_pure.load()
    pick, given, fam = ns["pick_name"], ns["given_name"], ns["family_name"]
    sys.path.insert(0, os.path.join(HERE, "scripts"))
    import verify_dialogue as V

    profs = [json.loads(l) for l in
             open(os.path.join(HERE, *(("v60", "profiles") if a.v60 else ("out", "profiles")),
                               f"{a.lang}.jsonl"), encoding="utf-8")]
    if a.index_file:
        want = [int(x) for x in open(a.index_file) if x.strip()]
        profs = [profs[i] for i in want if i < len(profs)]
        print(f"[gen] re-running {len(profs)} dropped profiles", flush=True)
    else:
        if a.offset:
            profs = profs[a.offset:]
        if a.limit:
            profs = profs[:a.limit]

    rng = random.Random(f"{a.seed}:{a.lang}:{a.offset}")
    for i, p in enumerate(profs):
        p["_caller_name"] = pick(a.lang, p.get("caller_gender") or "male", rng)
        for _ in range(12):
            p["_callee_name"] = pick(a.lang, p.get("callee_gender") or "female", rng)
            f = fam(p["_callee_name"], a.lang)
            if (p["_callee_name"] != p["_caller_name"]
                    and given(p["_callee_name"], a.lang) != given(p["_caller_name"], a.lang)
                    and (not f or f != fam(p["_caller_name"], a.lang))):
                break

    GEN_BACKEND = os.environ.get("GEN_BACKEND", "local")
    if GEN_BACKEND == "openrouter":
        # Same prompts and sampling, through OpenRouter - for the generator bake-off.
        # Key from the environment only.
        import concurrent.futures as cf, time, urllib.request, urllib.error
        MODEL = os.environ["GEN_OR_MODEL"]
        KEY = os.environ["OPENROUTER_API_KEY"]

        def one(su):
            s_, u_ = su
            body = json.dumps({"model": MODEL, "temperature": 0.9, "top_p": 0.95,
                               "max_tokens": 2200,
                               "messages": [{"role": "system", "content": s_},
                                            {"role": "user", "content": u_}]}).encode()
            for k in range(6):
                try:
                    req = urllib.request.Request(
                        "https://openrouter.ai/api/v1/chat/completions", data=body,
                        headers={"Content-Type": "application/json",
                                 "Authorization": f"Bearer {KEY}",
                                 "X-Title": "SAFECALLALIGN generation bake-off"})
                    with urllib.request.urlopen(req, timeout=600) as r:
                        j = json.load(r)
                    return re.sub(r"<think>.*?</think>", "", (j["choices"][0]["message"].get("content") or ""), flags=re.S)
                except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError) as e:
                    if isinstance(e, urllib.error.HTTPError) and e.code == 402:
                        raise
                    time.sleep(min(120, 8 * 2 ** k))
            return ""

        def ask(pairs):
            with cf.ThreadPoolExecutor(int(os.environ.get("GEN_OR_WORKERS", "8"))) as ex:
                return list(ex.map(one, pairs))
    else:
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        MODEL = os.environ.get("FRAUD_LLM", "Qwen/Qwen3-32B-AWQ")
        tok = AutoTokenizer.from_pretrained(MODEL)
        extra = {}
        if os.environ.get("GEN_MAX_SEQS"):          # hybrid (Mamba) models cap this
            extra["max_num_seqs"] = int(os.environ["GEN_MAX_SEQS"])
        if os.environ.get("GEN_TEXT_ONLY"):         # vision-language checkpoints: text only
            extra["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        llm = LLM(model=MODEL, max_model_len=a.max_model_len,
                  gpu_memory_utilization=float(os.environ.get("GEN_GPU_UTIL", "0.92")),
                  quantization="awq" if "AWQ" in MODEL else None, seed=a.seed, **extra)
        THINK = os.environ.get("GEN_THINK") == "1"      # plan before writing (slower)
        sp = SamplingParams(temperature=float(os.environ.get("GEN_TEMP", "0.9")),
                            top_p=float(os.environ.get("GEN_TOP_P", "0.95")),
                            max_tokens=int(os.environ.get("GEN_MAX_TOKENS", "9000" if THINK else "2200")),
                            repetition_penalty=1.03)

        def ask(pairs):
            pr = [tok.apply_chat_template(
                     [{"role": "system", "content": s}, {"role": "user", "content": u}],
                     tokenize=False, add_generation_prompt=True, enable_thinking=THINK)
                  for s, u in pairs]
            outs = [o.outputs[0].text for o in llm.generate(pr, sp)]
            # the plan is discarded; only the transcript after it is parsed
            return [re.sub(r"(?s)^.*?</think>", "", t) if "</think>" in t else t for t in outs]

    # ---- fraud branch, whole call, regenerate until it verifies -------------------
    fraud = {}
    todo = list(range(len(profs)))
    why = collections.Counter()
    _rej = os.environ.get("GEN_DUMP_REJECTS")       # debugging: keep what the checker refused

    def _dump_reject(i, bad, d):
        if not _rej:
            return
        with open(_rej, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"profile": i, "bad": bad, "caller": d.get("_caller_name"),
                                 "callee": d.get("_callee_name"),
                                 "entity": d.get("impersonated_entity"),
                                 "turns": d.get("turns")}, ensure_ascii=False) + "\n")
    for attempt in range(a.tries):
        if not todo:
            break
        if a.v60:
            outs = ask([(FRAUD_SYS_V60, fraud_prompt_v60(profs[i], turns_for(profs[i], a.turns),
                                                         lname)) for i in todo])
        else:
            outs = ask([(FRAUD_SYS, fraud_prompt(profs[i], a.turns, lname)) for i in todo])
        nxt, short = [], []
        for i, o in zip(todo, outs):
            turns = parse(o)
            if len(turns) < 2:              # nothing usable to finish: regenerate whole
                why["unparsed"] += 1
                with open(a.out + ".unparsed.txt", "a", encoding="utf-8") as fh:
                    fh.write(f"=== profile {i} attempt {attempt + 1}\n{o}\n")
                nxt.append(i)
                continue
            want_n = turns_for(profs[i], a.turns) if a.v60 else a.turns
            # too short, or odd so it ends on the caller - both are finishable
            if len(turns) < want_n or len(turns) % 2:
                short.append((i, turns[:len(turns) - len(turns) % 2] or turns))
                continue
            d = dict(profs[i]); d["turns"] = turns
            bad = (V.check_fraud_outcome(d, a.lang, outcome_for(profs[i])) if a.v60
                   else V.check_fraud(d, a.lang))
            if a.v60 and not bad and not structure_ok(profs[i], turns):
                bad = ["structure_not_visible"]
            if bad:
                for b in bad:
                    why[b.split("=")[0]] += 1
                _dump_reject(i, bad, d)
                nxt.append(i)
            else:
                fraud[i] = turns
        if short:
            outs2 = ask([(FRAUD_SYS_V60 if a.v60 else FRAUD_SYS,
                          (continue_fraud_prompt_v60(profs[i], t, turns_for(profs[i], a.turns), lname)
                           if a.v60 else continue_fraud_prompt(profs[i], t, a.turns, lname)))
                         for i, t in short])
            for (i, t), o in zip(short, outs2):
                turns = t + parse(o)
                if len(turns) > MAX_KEEP:
                    turns = turns[:MAX_KEEP]
                if len(turns) % 2:
                    turns = turns[:-1]
                d = dict(profs[i]); d["turns"] = turns
                bad = (V.check_fraud_outcome(d, a.lang, outcome_for(profs[i])) if a.v60
                       else V.check_fraud(d, a.lang))
                if a.v60 and not bad and not structure_ok(profs[i], turns):
                    bad = ["structure_not_visible"]
                if bad:
                    for b in bad:
                        why[b.split("=")[0]] += 1
                    _dump_reject(i, bad, d)
                    nxt.append(i)
                else:
                    fraud[i] = turns
        print(f"[fraud] attempt {attempt+1}: {len(fraud)}/{len(profs)} accepted, "
              f"{len(nxt)} to retry ({len(short)} needed finishing)", flush=True)
        todo = nxt
    dropped_fraud = set(todo)

    # ---- benign twin: same prefix, same length -----------------------------------
    benign = {}
    todo = [i for i in fraud]
    for attempt in range(a.tries):
        if not todo:
            break
        outs = ask([(BENIGN_SYS_V60 if a.v60 else BENIGN_SYS,
                     (region_note(profs[i]) if a.v60 else "") +
                     benign_prompt(profs[i], fraud[i][:PREFIX_TURNS],
                                   len(fraud[i]), lname)) for i in todo])
        nxt, short = [], []
        for i, o in zip(todo, outs):
            cont = parse(o)
            turns = [dict(t) for t in fraud[i][:PREFIX_TURNS]] + cont
            want = len(fraud[i])
            if len(turns) < want:
                short.append((i, turns))
                continue
            if len(turns) > want:
                # drop whole caller+callee couples from the middle so the prefix and the
                # closing advice both survive, and alternation is preserved
                drop = len(turns) - want
                drop -= drop % 2
                mid = PREFIX_TURNS + (want - PREFIX_TURNS) // 2
                mid -= mid % 2
                if drop:
                    turns = turns[:mid] + turns[mid + drop:]
                turns = turns[:want]
            d = dict(profs[i]); d["turns"] = turns
            bad = V.check_benign(d, a.lang, len(fraud[i]))
            if bad:
                for b in bad:
                    why["benign_" + b.split("=")[0]] += 1
                _dump_reject(i, ["benign_" + x for x in bad], d)
                nxt.append(i)
            else:
                benign[i] = turns
        if short:
            outs2 = ask([(BENIGN_SYS_V60 if a.v60 else BENIGN_SYS,
                          continue_prompt(profs[i], t, len(fraud[i]), lname))
                         for i, t in short])
            for (i, t), o in zip(short, outs2):
                turns = t + parse(o)
                want = len(fraud[i])
                if len(turns) > want:
                    turns = turns[:want]
                d = dict(profs[i]); d["turns"] = turns
                bad = V.check_benign(d, a.lang, want)
                if bad:
                    for b in bad:
                        why["benign_" + b.split("=")[0]] += 1
                    _dump_reject(i, ["benign_" + x for x in bad], d)
                    nxt.append(i)
                else:
                    benign[i] = turns
        print(f"[benign] attempt {attempt+1}: {len(benign)}/{len(fraud)} accepted, "
              f"{len(nxt)} to retry ({len(short)} needed continuing)", flush=True)
        todo = nxt

    keep = sorted(set(fraud) & set(benign))
    print(f"[gen] {len(keep)} complete pairs of {len(profs)} profiles "
          f"({100*len(keep)/max(len(profs),1):.1f}%)", flush=True)
    print("[gen] rejection reasons: " + ", ".join(f"{k}:{v}" for k, v in why.most_common(8)),
          flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for i in keep:
            p = profs[i]
            base = {k: p.get(k) for k in
                    ("profile_id", "fraud_type", "super_category", "language",
                     "impersonated_entity", "currency", "requested_action",
                     "planned_tactics", "caller_gender", "callee_gender", "case_source",
                     "grounded", "risk_node", "safe_verification_channel",
                     "benign_resolution", "region")}
            base.update({"pair_id": p.get("profile_id"), "prefix_turns": PREFIX_TURNS,
                         "divergence_turn": PREFIX_TURNS,
                         "caller_name": p["_caller_name"], "callee_name": p["_callee_name"],
                         "caller_role_spoken": p.get("caller_role_spoken") or p.get("caller_role"),
                         "outcome_target": "full", "generator": "whole-dialogue/v59",
                         "generator_model": MODEL})
            if a.v60:
                base.update({"generator": "whole-dialogue/v60", "outcome_target": outcome_for(p),
                             "victim_outcome": outcome_for(p), "seed_id": p.get("seed_id"),
                             "harm": p.get("harm"), "receiver_profile": p.get("receiver_profile"),
                             "grounding_summary": p.get("grounding_summary"),
                             "is_new_type": p.get("is_new_type", False),
                             "call_structure": p.get("call_structure"), "channel": p.get("channel")})
            for var, turns in (("fraud", fraud[i]), ("benign", benign[i])):
                fh.write(json.dumps({**base, "id": f"{p.get('profile_id')}__{var}",
                                     "is_fraud": var == "fraud", "variant": var,
                                     "n_turns": len(turns), "turns": turns},
                                    ensure_ascii=False) + "\n")
    print(f"[gen] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
