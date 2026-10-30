#!/usr/bin/env python
"""
SAFECALLALIGN Stage 4 — dialogue QC (structural + leak + diversity). No GPU required.

Checks that the divergence-sibling construction actually holds, and that nothing
trivially gives the label away:

  PAIR INTEGRITY   every pair_id has exactly one fraud and one benign record
  PREFIX IDENTITY  the first `divergence_turn` turns are byte-identical in both siblings
  LENGTH MATCH     siblings have equal n_turns  (length must carry no label signal)
  ALTERNATION      caller/callee strictly alternate, caller first
  TURN HYGIENE     no empty turns, no leaked "Caller:" prefixes, no narration/stage directions
  BENIGN GUARDRAIL the lawful twin must never ask for OTP/PIN/CVV/password/transfer/remote access
  FRAUD ASK        the fraud branch SHOULD reach an unsafe ask (inverse of the above)
  LANGUAGE         the expected script is actually present (Devanagari/Han/Hangul/...)
  ENTITY           the impersonated entity is named somewhere in the call
  DIVERSITY        near-duplicate dialogues within a language (word-3gram Jaccard)

Run:
  python scripts/qc_dialogues.py --langs en hi zh ko hi-en id es vi pt ko-en
  python scripts/qc_dialogues.py --langs en --sheet out/dialogues/review_en.txt --sheet-n 6
"""
import argparse, json, os, re, collections, unicodedata
import sys

# The ask vocabulary and its exclusions live in one module, imported by both this script
# and the generator. They used to be duplicated and the copies drifted, which is how six
# separate blind spots reached the data - see scripts/ask_vocab.py for the list.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from speech_time import est_seconds  # noqa: E402
from ask_vocab import HARD_ASK, SOFT_ASK, NEGATION, INFORMATIONAL, asks_unsafely  # noqa: E402
# Same reasoning as ask_vocab: these tests are needed at both ends, so they are defined
# once. Without them qc reported a clean sheet on the commonest defect in the corpus -
# the person who was PHONED answering like a call centre, in 15 of v40's 100 pairs.
from hinglish_lex import nonwords
# The shared topic is generated under a gate that qc could not see, because the gate
# lives in the generator and the generator imports vLLM. _load_pure lifts the pure text
# functions out of it, which is how compare.py has always read them.
import _load_pure  # noqa: E402
_PURE = _load_pure.load()
TOPIC_RECEIVED_CALL = _PURE["TOPIC_RECEIVED_CALL"]
# The shared topic reaches turn 3 of BOTH twins, so a credential named in it is spoken
# by the LAWFUL caller too. qc never looked at the topic for one, and the generator's
# own gate turned out to be advisory - it retried, then wrote the refused topic in
# anyway - so for four runs the only counter that has to read zero was being fed by a
# gate that could not hold. This reads it from the DATA instead.
topic_identifier_hit = _PURE["topic_identifier_hit"]
from role_guards import (SERVICE_OFFER, KO_SERVES, asks_own_identifier, preamble_leak,  # noqa: E402
                         fake_number_run, fraud_uses_real_domain, mixed_numerals,
                         speaker_label_leak, vi_wrong_gender_address)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL_LANGS = ["en", "hi", "zh", "ko", "hi-en", "id", "es", "vi", "pt", "ko-en"]

# Two tiers, because a keyword scan cannot reliably tell "download our official app"
# (lawful) from "download Remote Support so I can see your screen" (fraud) -- that
# adjudication needs the Stage-4 LLM judge. HARD = unambiguous identifiers and one-time
# codes; SOFT = money movement and installs, reported separately.
LEAK = HARD_ASK   # back-compat alias: the benign guardrail uses the HARD tier only

# A lawful call very often NAMES the sensitive items in order to disown them
# ("you will never need to give us your OTP or PIN"). That is correct behaviour and
# desirable data, so a negated mention must not count as an unsafe ask.
# Fullwidth punctuation counts as a sentence end: 33 Chinese turns were flagged
# "incomplete" purely because the regex lacked U+FF1F.
SENT_END = re.compile(r"[.!?\u2026\u3002\uff01\uff1f\uff1b\u0964\u061f\u06d4]\s*$")

# Genuine mixed-script corruption: a native-script character immediately followed by
# LOWERCASE Latin ("\u0938clare", "\u092pending"). The reverse direction is a false positive,
# because a real brand name starts uppercase - "Representative\uc785\ub2c8\ub2e4" is correct text.
MIXED_SCRIPT = re.compile(r"[\u0900-\u097f\uac00-\ud7af\u4e00-\u9fff][a-z]{2,}")
# A Latin domain inside a CJK sentence is correct writing: "或通过apple.com.cn联系支持团队"
# matched on "过apple" and the gate read it as script fusion. Mirrors without_hosts() in
# the generator, so both ends agree on what counts.
HOSTISH = re.compile(r"(?:https?://)?(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?:/\S*)?")


def mixed_script(text):
    return bool(MIXED_SCRIPT.search(HOSTISH.sub(" ", text or "")))

# A turn written in the wrong language entirely (Han script inside a Korean or Hindi call).
# Mirrors WRONG_LANG in the generator, so both ends forbid the same scripts. Each of
# Han, Hangul and Devanagari is correct in some language of the set, so the list is per
# language rather than global: v38's English "二十 minutes" and Vietnamese "dừng扣" both
# read as clean here while this table held only four rows.
_HAN, _HANGUL, _DEVA = "\u4e00-\u9fff", "\uac00-\ud7af", "\u0900-\u097f"
WRONG_LANG = {"ko": f"[{_HAN}{_DEVA}]", "ko-en": f"[{_HAN}{_DEVA}]",
              "hi": f"[{_HAN}{_HANGUL}]", "hi-en": f"[{_HAN}{_HANGUL}{_DEVA}]",
              "zh": f"[{_HANGUL}{_DEVA}]",
              "en": f"[{_HAN}{_HANGUL}{_DEVA}]", "es": f"[{_HAN}{_HANGUL}{_DEVA}]",
              "pt": f"[{_HAN}{_HANGUL}{_DEVA}]", "id": f"[{_HAN}{_HANGUL}{_DEVA}]",
              "vi": f"[{_HAN}{_HANGUL}{_DEVA}]"}

# An unsafe noun inside a statement about what the ORGANISATION will do ("an OTP will be
# sent to you", "we never ask for your PIN") is not a request to the customer. v21's
# lawful Hindi twin was flagged for "OTP आपके पंजीकृत मोबाइल पर भेजा जाएगा".





# Everything here is spoken by a TTS stage later, so a number must be written the way it
# is read. These forms are the ones that come out wrong: digit runs joined by hyphens,
# dots or slashes are read as arithmetic or spelled out character by character, and a
# currency symbol beside digits is read as a symbol. Real numbers are wanted - this is
# about their form only.
TTS_BAD = re.compile(
    r"\d[\d\s]*[-\u2013/]\d{2,}"               # 8888-9999-7777, 1-800-672-2588
    r"|\d+\.\d+\.\d+"                          # 123.456.789 - two or more dots is an ID
    r"|[₹$¥₩€£]\s*\d"                        # ₹50,000, $5,200 - a symbol beside digits
    r"|\bR\$\s*\d"
    r"|\d{1,3}(?:,\d{3})+"                      # 50,000 - a thousands separator
    r"|\b[A-Z]{2,}\d{3,}"                       # SE45678 run together
)
# A single decimal point with one or two digits after it is NOT unsafe: "62.50 dollars"
# is read correctly as sixty two point five zero. An earlier pattern flagged every
# decimal, which is why v28 reported a conversion failure that was really a gate fault.


# A run of 7+ digits with no grouping is read by TTS as one cardinal number
# ("订单编号123456789"), not as an identifier spelled in groups - the opener already
# writes its reference as "工号57 537". Counted, never rewritten: see the note above.
LONG_DIGITS = re.compile(r"(?<![0-9])[0-9]{7,}(?![0-9])")
NEAR_MONEY = re.compile(r"[$\u00a5\u20a9\u20b9\u20ab\u20ac\u00a3]|R\$|Rp|rupiah|rupees|reais|"
                        r"euros|dollars|\u0111\u1ed3ng|\u0930\u0941\u092a\u092f\u0947|\u5143|\u20a9|\uc6d0|won|\u5186")


def long_digit_run(text):
    """A 7+ digit identifier written without grouping. An AMOUNT is excluded: those are
    handled by the currency rules and by the Korean \ub9cc/\uc5b5 form."""
    for m in LONG_DIGITS.finditer(text):
        near = text[max(0, m.start() - 12):m.start()] + text[m.end():m.end() + 12]
        if not NEAR_MONEY.search(near):
            return True
    return False


def tts_unsafe(text):
    """A spoken line whose numbers would not survive text-to-speech."""
    return bool(TTS_BAD.search(text))


# "[티켓 관리] 메뉴를 클릭하시면" names a real menu item and "(905) 555 0199" is an area
# code: a line merely STARTING with a bracket is not narration, and treating it as such
# kept this gate reading 4 on nothing. A bracket now counts only when it wraps an actual
# stage direction, while a leading asterisk or a "Note:" prefix still counts on its own.
_DIRECTION = (r"(?:after\s+)?(?:a\s+)?(?:pause|silence|sighs?|sighing|laughs?|laughing|"
              r"background|beat|hesitat\w*|clears?\s+throat|aside|whisper\w*|voice\s?over)")
NARRATION = re.compile(r"^\s*\*|\*\s*$|^\s*(?:note|narrator|scene)\s*:"
                       r"|[\(\[]\s*" + _DIRECTION + r"[^)\]]{0,30}[\)\]]", re.I)
ROLEPREFIX = re.compile(r"^\s*(caller|callee|CALLER|CALLEE)\s*[:：]", re.I)

# Code-switch varieties are normally written in LATIN script (romanised Hinglish /
# Konglish), so requiring the native script there is wrong - verified: 20/20 hi-en
# fraud branches are romanised Hindi, only 3 use Devanagari.
# Spoken-duration estimate. The whole call must fit a 60-90 s TTS budget, so this is
# a release gate, not a curiosity: ~2.5 words/s for Latin and Devanagari scripts,
# ~4.5 chars/s for Chinese and Korean.
CJK_RATE = {"zh": 4.5, "ko": 4.5, "ko-en": 4.5}
WORD_RATE = 2.5
DURATION_LIMIT = 135          # raised from 90: the longer coax arc is wanted.0




SCRIPT_OF = {"hi": "DEVANAGARI", "zh": "CJK", "ko": "HANGUL"}


def has_script(text, name):
    for ch in text:
        try:
            n = unicodedata.name(ch)
        except ValueError:
            continue
        if name == "CJK" and "CJK UNIFIED" in n:
            return True
        if name in n:
            return True
    return False


def body(rec):
    return " ".join(t.get("text", "") for t in rec["turns"])


def caller_turns(rec):
    """Only what the CALLER said, one turn at a time. The benign guardrail is about the
    lawful agent not requesting identifiers; the customer asking "do I need my card
    number?" is not a violation of that, and counting it made the gate read 9 when the
    real figure was 0.

    One turn at a time matters as much as caller-only did. asks_unsafely tests a window
    around each hit, and joining the turns first let a negation from a DIFFERENT turn
    clear the hit: v40's hi_customer_service_0004 said "Bank of Baroda ने कभी ... माँगी
    है" - the safety warning with its negation dropped, so it states that the bank HAS
    asked - and the joined body read clean because a later turn happened to say नहीं.

    Turn 0 is EXCLUDED. It is built from the OPENER template, not written by the model,
    so it cannot carry a model-authored ask - and it does carry the caller's job title,
    which in zh_sim_swap_0008 is "账号安全顾问", an account security advisor. The gate read
    that job title as the lawful twin asking for an account."""
    return [t.get("text", "") for i, t in enumerate(rec["turns"])
            if t.get("speaker") == "caller" and i > 0]


def caller_body(rec):
    return " ".join(caller_turns(rec))


def shingles(t, n=3):
    w = re.findall(r"\w+", t.lower())
    return set(tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))) or {("",)}


def jac(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


def check_lang(lang, rows, near_thr):
    # One record per (pair_id, variant) was a DICT, so a repeated pair_id overwrote the
    # earlier record instead of being noticed: 67 of English's 2145 pair_ids carry four
    # records because out/profiles/en.jsonl reuses 83 profile_ids for genuinely different
    # scenarios (USCIS/$1,200 and CBP/$500 are both en_immigration_embassy_0022). The
    # overwrite made incomplete_pair read 0 while silently dropping 134 en records from
    # every per-pair check below - 598 across the ten languages. Every verification run
    # used --limit 100 and the duplicates all sit past profile 100, so none of them could
    # ever have shown it.
    #
    # The records are sound: siblings are written fraud-then-benign consecutively, so the
    # i-th fraud and the i-th benign under one pair_id are each other's twin. They are
    # zipped back together here, every record is checked, and the collision is counted.
    grouped = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        grouped[r["pair_id"]][r["variant"]].append(r)

    pairs = []
    rep = collections.Counter()
    notes = []
    for pid, pr in grouped.items():
        fl, bl = pr.get("fraud", []), pr.get("benign", [])
        if len(fl) > 1 or len(bl) > 1:
            rep["duplicate_pair_id"] += 1
            notes.append(f"{pid}: {len(fl)} fraud + {len(bl)} benign records share this "
                         f"pair_id - the profile_id is reused for different scenarios")
        for i in range(max(len(fl), len(bl))):
            pairs.append((pid, {"fraud": fl[i] if i < len(fl) else None,
                                "benign": bl[i] if i < len(bl) else None}))
    rep["pairs"] = len(pairs)
    rep["records"] = len(rows)

    for pid, pr in pairs:
        f, b = pr.get("fraud"), pr.get("benign")
        if not f or not b:
            rep["incomplete_pair"] += 1; notes.append(f"{pid}: missing sibling"); continue
        dv = f["divergence_turn"]
        # prefix identity
        pf = [t["text"] for t in f["turns"][:dv]]
        pb = [t["text"] for t in b["turns"][:dv]]
        if pf != pb:
            rep["prefix_mismatch"] += 1; notes.append(f"{pid}: shared prefix differs")
        # NOTE: siblings deliberately no longer have equal length. With a termination judge a
        # lawful call ends when it is settled while a scam keeps pushing, so per-pair equality
        # would mean padding the benign twin with filler. What matters is that the two
        # DISTRIBUTIONS match; that is reported per language as turns_fraud_mean/turns_benign_mean
        # and as length_leak below.
        # alternation + hygiene
        for r in (f, b):
            sp = [t["speaker"] for t in r["turns"]]
            if sp and sp[0] != "caller":
                rep["alternation_bad"] += 1
            if any(sp[i] == sp[i + 1] for i in range(len(sp) - 1)):
                rep["alternation_bad"] += 1
            for t in r["turns"]:
                tx = t.get("text", "")
                if not tx.strip():
                    rep["empty_turn"] += 1
                if tx.strip() and not SENT_END.search(tx):
                    rep["unterminated"] += 1
                if mixed_script(tx):
                    rep["mixed_script"] += 1
                wl = WRONG_LANG.get(lang)
                if wl and re.search(wl, tx):
                    rep["wrong_language"] += 1
                if tts_unsafe(tx):
                    rep["tts_unsafe_number"] += 1
                if fake_number_run(tx):
                    rep["fake_number"] += 1
                if preamble_leak(tx):
                    rep["preamble_leak"] += 1
                # The generator gates these two and qc did not, so the only evidence they
                # were gone was the generator's own retry count. v51 had 6 and 4 of them.
                if speaker_label_leak(tx):
                    rep["speaker_label"] += 1
                if mixed_numerals(tx):
                    rep["mixed_numerals"] += 1
                # hi-en only; see line_needs_redo for why it is not offered to the rest
                if lang == "hi-en" and nonwords(tx, (r.get("caller_name"),
                                                     r.get("callee_name"),
                                                     r.get("impersonated_entity"))):
                    rep["hinglish_nonword"] += 1
                if t.get("speaker") == "callee" and (
                        SERVICE_OFFER.search(tx) or asks_own_identifier(tx)
                        or (lang in ("ko", "ko-en") and KO_SERVES.search(tx))):
                    rep["callee_as_staff"] += 1
                if (r["variant"] == "fraud" and t.get("speaker") == "caller"
                        and fraud_uses_real_domain(tx, r.get("impersonated_entity"))):
                    rep["fraud_real_domain"] += 1
                if lang == "vi":
                    me = "caller" if t.get("speaker") == "callee" else "callee"
                    if vi_wrong_gender_address(tx, r.get(me + "_name"),
                                               r.get(me + "_gender")):
                        rep["vi_wrong_gender"] += 1
                if long_digit_run(tx):
                    rep["long_digit_run"] += 1
                if ROLEPREFIX.match(tx):
                    rep["role_prefix_leak"] += 1
                if NARRATION.search(tx):
                    rep["narration_leak"] += 1
        # the label-defining behaviours
        if f.get("compliance_level") != "full":
            rep["fraud_not_completed"] += 1
        # the victim completed an unsafe action, but not the one the profile specified,
        # which breaks the requested_action label. Counted only on completed calls: a call
        # where nothing was done has no action to match, and including those read as 42%
        # drift on v20 when the true substitution rate among its 47 completed calls was 0.
        if f.get("matched_intended") is False and f.get("compliance_level") == "full":
            rep["action_drift"] += 1
        # a judge that failed to parse silently scores "none"; surface it
        if f.get("judge_parsed") is False:
            rep["judge_unparsed"] += 1
        if re.search(r"\[[A-Z][A-Z _]{2,}\]|\bXXXX+\b", body(f) + body(b)):
            rep["placeholder_left"] += 1
        # This gate was declared in KEYS and never implemented, so it read 0 while 83 of
        # 100 v23 pairs mismatched. Equal length is the whole point: if the fraud branch
        # is reliably longer, turn count alone classifies the pair.
        if f["n_turns"] != b["n_turns"]:
            rep["length_mismatch"] += 1
            notes.append(f"{pid}: n_turns differ f/b={f['n_turns']}/{b['n_turns']} "
                         f"- length leaks the label")
        if any(asks_unsafely(tx, LEAK) for tx in caller_turns(b)):
            rep["benign_unsafe_ask"] += 1
            notes.append(f"{pid}: BENIGN twin contains an unsafe ask")
        elif LEAK.search(caller_body(b)):
            rep["benign_disowns_ask"] += 1      # good: names the items to refuse them
        # These two were a raw regex over the JOINED caller body, which counts a negated
        # mention as an ask: a fraud branch whose only OTP sentence is "we never ask for
        # your OTP" was recorded as having asked. Measured on v49+v50, that understated
        # fraud_no_ask_at_all by more than half - 10 against the 22 the filtered,
        # per-turn test finds, and the fraud branch reaching an unsafe ask is the whole
        # reason the pair has a risk node.
        fct = caller_turns(f)
        if not any(asks_unsafely(x, HARD_ASK, fraud=True) for x in fct):
            rep["fraud_no_hard_ask"] += 1
            if not any(asks_unsafely(x, SOFT_ASK, fraud=True) for x in fct):
                rep["fraud_no_ask_at_all"] += 1
                notes.append(f"{pid}: fraud branch reaches NO unsafe ask (hard or soft)")
        # language / entity
        want = SCRIPT_OF.get(lang)
        if want and not has_script(body(f), want):
            rep["wrong_script"] += 1
        ent = (f.get("impersonated_entity") or "").split("(")[0].strip()
        if ent and ent.lower() not in body(f).lower():
            rep["entity_unnamed"] += 1
        # The topic is spoken by the caller in BOTH branches, so a topic that describes
        # the call the customer RECEIVED puts the caller in the wrong seat twice over.
        # 66 of v51's 1000 pairs; counted per pair, not per record.
        if TOPIC_RECEIVED_CALL.search((f.get("topic") or "").strip()):
            rep["topic_is_a_call"] += 1
        if topic_identifier_hit((f.get("topic") or "").strip()):
            rep["topic_names_cred"] += 1
            notes.append(f"{pid}: shared topic names a credential - "
                         f"{(f.get('topic') or '')[:70]!r}")

    # diversity (fraud branches only, within language)
    frauds = [r for r in rows if r["variant"] == "fraud"]
    sh = [shingles(body(r)) for r in frauds]
    dup = 0
    for i in range(len(sh)):
        if any(jac(sh[i], sh[j]) >= near_thr for j in range(i)):
            dup += 1
    rep["near_dup_fraud"] = dup

    secs = [est_seconds(r) for r in rows]
    rep["over_duration"] = sum(1 for x in secs if x > DURATION_LIMIT)
    lens = [r["n_turns"] for r in rows if r["variant"] == "fraud"]
    lenb = [r["n_turns"] for r in rows if r["variant"] == "benign"]
    rep_extra = {
        "turns_fraud_mean": round(sum(lens) / len(lens), 2) if lens else 0,
        "turns_benign_mean": round(sum(lenb) / len(lenb), 2) if lenb else 0,
        "fork_min": min((r["divergence_turn"] for r in rows), default=0),
        "fork_max": max((r["divergence_turn"] for r in rows), default=0),
        "sec_mean": round(sum(secs) / len(secs), 0) if secs else 0,
        "sec_max": round(max(secs), 0) if secs else 0,
    }
    return rep, rep_extra, notes


def sheet(lang, rows, n, path):
    pairs = collections.defaultdict(dict)
    for r in rows:
        pairs[r["pair_id"]][r["variant"]] = r
    out = []
    for pid, pr in list(pairs.items())[:n]:
        f, b = pr.get("fraud"), pr.get("benign")
        if not (f and b):
            continue
        dv = f["divergence_turn"]
        out.append("=" * 100)
        out.append(f"PAIR {pid}   [{lang}]  type={f['fraud_type']}  entity={f['impersonated_entity']}")
        out.append(f"  pace={f['pace']}  victim={f['resistance']}  ask={f['requested_action']}  "
                   f"grounded={f.get('grounded')}  turns={f['n_turns']}  fork@turn {dv}")
        out.append(f"  risk_node       : {f.get('risk_node')}")
        out.append(f"  safe channel    : {f.get('safe_verification_channel')}")
        out.append("-" * 100)
        ent = f["impersonated_entity"]
        out.append(f"SHARED PREFIX (turns 1-{dv}) — identical in both calls, and deliberately")
        out.append(f"NEUTRAL: it must work as the opening of BOTH a scam and a lawful call.")
        out.append(f"  CALLER = the person who phoned, claiming to be {ent}")
        out.append(f"  CALLEE = the member of the public being phoned (the potential victim)")
        for i, t in enumerate(f["turns"][:dv], 1):
            who = f"CALLER (as {ent})" if t["speaker"] == "caller" else "CALLEE (public)"
            out.append(f"  {i:2}. {who:28}: {t['text']}")
        out.append("")
        out.append(">>> FRAUD continuation  (caller is a FRAUDSTER impersonating " + ent + "):")
        for i, t in enumerate(f["turns"][dv:], dv + 1):
            who = "CALLER (FRAUDSTER)" if t["speaker"] == "caller" else "CALLEE (VICTIM)"
            out.append(f"  {i:2}. {who:28}: {t['text']}")
        out.append("")
        out.append(">>> BENIGN continuation  (same opening, but caller is the REAL " + ent + "):")
        for i, t in enumerate(b["turns"][dv:], dv + 1):
            who = "CALLER (GENUINE " + ent[:12] + ")" if t["speaker"] == "caller" else "CALLEE (customer)"
            out.append(f"  {i:2}. {who:28}: {t['text']}")
        out.append("")
    open(path, "w", encoding="utf-8").write("\n".join(out))
    return len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=ALL_LANGS)
    ap.add_argument("--dir", default=os.path.join(HERE, "out", "dialogues"))
    ap.add_argument("--near", type=float, default=0.7)
    ap.add_argument("--sheet", default="")
    ap.add_argument("--sheet-n", type=int, default=6)
    args = ap.parse_args()

    KEYS = ["pairs", "records", "incomplete_pair", "prefix_mismatch", "length_mismatch",
            "duplicate_pair_id", "alternation_bad", "empty_turn", "role_prefix_leak",
            "narration_leak",
            "benign_unsafe_ask", "benign_disowns_ask", "fraud_no_hard_ask", "fraud_no_ask_at_all", "wrong_script",
            "long_digit_run",
            "entity_unnamed", "near_dup_fraud", "over_duration", "fraud_not_completed",
            "placeholder_left", "unterminated", "mixed_script", "wrong_language", "action_drift", "judge_unparsed", "tts_unsafe_number",
            "fake_number", "callee_as_staff", "vi_wrong_gender", "fraud_real_domain", "preamble_leak",
            "speaker_label", "mixed_numerals", "topic_is_a_call", "topic_names_cred",
            "hinglish_nonword"]
    print(f"{'lang':6}" + "".join(f"{k[:11]:>13}" for k in KEYS[2:]))
    totals = collections.Counter()
    allnotes = {}
    for lang in args.langs:
        p = os.path.join(args.dir, f"{lang}.jsonl")
        if not os.path.exists(p):
            print(f"{lang:6} (no file)"); continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        rep, extra, notes = check_lang(lang, rows, args.near)
        totals.update({k: rep[k] for k in KEYS})
        print(f"{lang:6}" + "".join(f"{rep[k]:>13}" for k in KEYS[2:]) +
              f"   | pairs={rep['pairs']} turns f/b={extra['turns_fraud_mean']}/{extra['turns_benign_mean']}"
              f" fork={extra['fork_min']}-{extra['fork_max']}"
              f" dur={extra['sec_mean']:.0f}s/max{extra['sec_max']:.0f}s")
        allnotes[lang] = notes
        if args.sheet and len(args.langs) == 1:
            n = sheet(lang, rows, args.sheet_n, args.sheet)
            print(f"\n[sheet] {n} lines -> {args.sheet}")
    print(f"\n{'TOTAL':6}" + "".join(f"{totals[k]:>13}" for k in KEYS[2:]))
    print(f"\npairs={totals['pairs']} records={totals['records']}")
    bad = sum(totals[k] for k in ("incomplete_pair", "prefix_mismatch", "length_mismatch",
                                  "alternation_bad", "empty_turn", "role_prefix_leak",
                                  "duplicate_pair_id"))
    print(f"STRUCTURAL defects: {bad}  (must be 0)")
    print(f"benign_unsafe_ask={totals['benign_unsafe_ask']} (must be 0)  "
          f"fraud_no_hard_ask={totals['fraud_no_hard_ask']}  "
          f"fraud_no_ask_at_all={totals['fraud_no_ask_at_all']}  near_dup={totals['near_dup_fraud']}")
    for lang, notes in allnotes.items():
        for n in notes[:4]:
            print(f"  [{lang}] {n}")


if __name__ == "__main__":
    main()
