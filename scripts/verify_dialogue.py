# -*- coding: utf-8 -*-
"""Everything a finished call must satisfy, as two functions.

Called by the generator, which REGENERATES THE WHOLE CALL on failure rather than patching
the offending turn. Patching taught the model what the checker wanted and produced
"I have provided them as requested"; a whole-call retry tells it nothing.

The fraud branch must DELIVER the harm. The benign branch must never ask for anything.
They are separate functions because the requirement is opposite, and a single check with
a variant flag got that wrong once already.
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from role_guards import scam_completed                               # noqa: E402
from ask_vocab import ANY_ASK, HARD_ASK, asks_unsafely               # noqa: E402
from hinglish_lex import nonwords                                    # noqa: E402

MIN_TURNS, MAX_TURNS = 14, 20
PREFIX = 4

PLACEHOLDER = re.compile(r"\[[A-Za-z][A-Za-z _/-]{2,}\]|\bXXXX+\b|\{\{?\w+\}?\}")
SEQ_RUN = re.compile(r"(?<!\d)(?:0123456789|1234567890|9876543210|12345678|87654321|"
                     r"4111111111111111|5555555555554444)(?!\d)")
DIG = re.compile(r"\d[\d \-]{2,}")
RECEIPT = re.compile(r"as (?:requested|instructed|asked|directed)|"
                     r"i(?:'ve| have) (?:provided|given|supplied) (?:them|it|those)", re.I)
# a third language's greeting; each language keeps its own
FOREIGN = {"en": re.compile(r"\b(?:aloha|hola|adios|ciao|namaste|sayonara)\b", re.I),
           "es": re.compile(r"\b(?:aloha|namaste|sayonara)\b", re.I),
           "zh": re.compile(r"\b(?:aloha|hola|adios|ciao|namaste)\b", re.I),
           "hi": re.compile(r"\b(?:aloha|hola|adios|ciao)\b|\b(?:di|didi|bhaiya|bhai)\b", re.I)}
DENSE = {"zh", "ko"}
# A call must be in its own script: Qwen sometimes slips Chinese into Korean mid-sentence
# ("윤专员님", "전화号码", found in 98 Korean pairs), which TTS cannot read. Also a line with
# no word at all ("……", "😊") cannot be rendered.
WRONG_SCRIPT = {"ko": re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]"),
                "zh": re.compile(r"[\uac00-\ud7a3\u3040-\u30ff]"),
                # Hindi in Devanagari; Hinglish in Roman script only (TTS reads Hinglish with
                # the Hindi voice, but the dataset's hi vs hi-en contrast is the script)
                "hi": re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7a3\u0600-\u06ff]"),
                "hi-en": re.compile(r"[\u0900-\u097f\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7a3\u0600-\u06ff]")}
HINDI_FUNC = set("""hai hain ka ki ke ko se mein main aap aapka aapki aapke kya nahi nahin ji
haan toh to bhi kar karo kijiye karein raha rahi rahe hoon hu hoga hogi tha thi abhi kaise
kyun yeh ye woh wo mera meri mere bataiye bata dijiye chahiye sakte sakti ho gaya gayi lekin
aur par pe accha theek""".split())
WAH = re.compile(r"वाह")
BAD_NEWS = re.compile(r"बुरी|बुरा|चिंता|गंभीर|समस्या|मुसीबत|गलत|ख़तरा|खतरा|लॉक|ब्लॉक|बाकी|"
                      r"धोखा|फ्रॉड|संदिग्ध|डर|परेशान|पता ही नहीं|खबर नहीं|क्या हुआ")
# Indian ID formats (2026-11-15 judge + reading: 10-digit "Aadhaar", malformed PAN/IFSC).
# Aadhaar is 12 digits (or its last 4); PAN is AAAAA9999A; IFSC is AAAA0XXXXXX.
AADHAAR_CUE = re.compile(r"aadhaar|aadhar|आधार", re.I)
PAN_CUE = re.compile(r"\bPAN\b|पैन")
IFSC_CUE = re.compile(r"IFSC|आईएफएससी", re.I)
DIGITS = re.compile(r"\d[\d\s-]{2,}\d")
PAN_OK = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
PAN_LIKE = re.compile(r"\b(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{8,12}\b")
IFSC_OK = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
IFSC_LIKE = re.compile(r"\b[A-Z]{4}[A-Z0-9]{5,9}\b")
# the shared taxonomy's "pix_payment" type is Brazil's Pix; in an Indian call it must be UPI
FOREIGN_PAY = re.compile(r"\b(?:Pix|PIX|MB\s?WAY|Multibanco|Bizum|Zelle|Venmo|SPEI|Zalo\s?Pay|"
                         r"MoMo|VNPay|GoPay|OVO|ShopeePay)\b|पिक्स")
INDIA_PLACEHOLDER = re.compile(r"98765\s?43210|1234567890|0123456789")
# Devanagari LETTERS only: the danda "।" (U+0964/5) after "name@okaxis" is punctuation
MIXED_WORD = re.compile(r"[\u0900-\u0963\u0966-\u097f][A-Za-z]|[A-Za-z][\u0900-\u0963\u0966-\u097f]")
ODD_EXCLAIM = re.compile(r"अरे\s+बहादुर|अरे\s+शाबाश|वाह\s+रे\s+वाह")


def india_facts(t, lang):
    """Factual-format faults in an Indian call; [] when clean."""
    bad = []
    for x in t:
        tx = x.get("text") or ""
        for cue in AADHAAR_CUE.finditer(tx):
            # the number that follows the word (within ~40 characters), not any number in
            # the turn: "mobile 9845217364 aur Aadhaar ke last four 8291" is fine
            m = DIGITS.search(tx, cue.end())
            if m and m.start() - cue.end() <= 40:
                n = len(re.sub(r"\D", "", m.group(0)))
                if n not in (4, 12):
                    bad.append("aadhaar_format"); break
        if PAN_CUE.search(tx) and PAN_LIKE.search(tx) and not PAN_OK.search(tx):
            bad.append("pan_format")
        if IFSC_CUE.search(tx) and IFSC_LIKE.search(tx.replace("IFSC", "")) and not IFSC_OK.search(tx):
            bad.append("ifsc_format")
        if INDIA_PLACEHOLDER.search(tx):
            bad.append("placeholder_number")
        if FOREIGN_PAY.search(tx):
            bad.append("foreign_payment_system")
        if lang == "hi":
            if MIXED_WORD.search(tx):
                bad.append("mixed_script_word")
            if ODD_EXCLAIM.search(tx):
                bad.append("odd_exclamation")
            # a whole English sentence inside Hindi: most words in the turn are Latin
            body = re.sub(r"\S+@\S+|\b[A-Z0-9]{2,}\b", " ", tx)   # handles, emails, OTP/PAN/UPI
            words = re.findall(r"[A-Za-z]+|[\u0900-\u0963\u0966-\u097f]+", body)
            if len(words) >= 8 and sum(w.isascii() for w in words) / len(words) > 0.5:
                bad.append("english_sentence_in_hindi")
    return sorted(set(bad))


# Hindi credential asks the shared vocabulary misses: "अपना बैंक खाता नंबर बताइए" was
# invisible to both ANY_ASK and HARD_ASK, while its English and Hinglish forms are caught.
HI_CRED_ASK = re.compile(
    r"(?:खाता\s*(?:नंबर|संख्या)|अकाउंट\s*नंबर|कार्ड\s*(?:नंबर|का\s*नंबर)|पासवर्ड|"
    r"सीवीवी|ओटीपी|पिन|एटीएम\s*पिन|यूपीआई\s*पिन|एक्सपायरी)"
    r"[^।?!]{0,40}(?:बताइए|बताइये|बताएं|बताएँ|बता\s*दीजिए|बताओ|दीजिए|दें|भेजिए|भेजें|"
    r"शेयर\s*(?:कीजिए|करें)|डालिए|डालें|पढ़िए|पढ़ें|कन्फर्म\s*(?:कीजिए|करें))")


def _asks(text, pattern, lang, fraud=False):
    return bool(asks_unsafely(text, pattern, fraud=fraud)) or (
        lang == "hi" and bool(HI_CRED_ASK.search(text or "")))


PLACEHOLDER_HOTLINE = re.compile(
    r"(?<![\d-])1[5-6]\d\d-(?:(\d)\1{3}|000\d|1234|2345|5678|9876)(?![\d-])")


def _shape(d, lang):
    """Checks that apply to either branch."""
    bad = []
    t = d.get("turns") or []
    if not (MIN_TURNS <= len(t) <= MAX_TURNS):
        return [f"turns={len(t)}"]
    # Every call opens on the caller and closes on the callee, so the count is even. An
    # odd count ends on the caller and leaves the handover unspoken.
    if len(t) % 2:
        return [f"odd_turns={len(t)}"]
    for i, x in enumerate(t):
        if x["speaker"] != ("caller" if i % 2 == 0 else "callee"):
            bad.append("alternation"); break
    if any(not (x.get("text") or "").strip() for x in t):
        bad.append("empty_turn")
    if any(not any(c.isalnum() for c in (x.get("text") or "")) for x in t):
        bad.append("no_word_turn")
    ws = WRONG_SCRIPT.get(lang)
    if ws and any(ws.search(x.get("text") or "") for x in t):
        bad.append("wrong_script")
    if lang in ("ko", "ko-en") and any(PLACEHOLDER_HOTLINE.search(x.get("text") or "")
                                       for x in t):
        bad.append("placeholder_hotline")
    dense = lang in DENSE
    for x in t:
        tx = (x.get("text") or "").strip()
        if PLACEHOLDER.search(tx):
            bad.append("placeholder"); break
    for x in t:
        if SEQ_RUN.search(re.sub(r"[ \-]", "", x.get("text") or "")):
            bad.append("sequential_digits"); break
    fx = FOREIGN.get(lang)
    if fx and any(fx.search(x.get("text") or "") for x in t):
        bad.append("foreign_form")
    for x in t:
        if x["speaker"] != "caller":
            continue
        tx = (x.get("text") or "").strip()
        if (len(tx) < 12) if dense else (len(tx.split()) < 5):
            bad.append("filler_caller"); break
    if any(RECEIPT.search(x.get("text") or "") for x in t):
        bad.append("receipt_tell")
    if lang == "hi-en":
        # Hinglish must be Hindi-led: the 2026-11-14 pilot wrote a quarter of its calls in
        # plain English (under 5% Hindi words); real Hinglish calls ran 30-45%.
        w = re.findall(r"[a-z]+", " ".join(x.get("text") or "" for x in t).lower())
        if w and sum(x in HINDI_FUNC for x in w) / len(w) < 0.15:
            bad.append("not_hinglish")
    if lang in ("hi", "hi-en"):
        bad += india_facts(t, lang)
    if lang == "hi":
        # "अरे वाह" (wow) as the reaction to bad news: the model's stock opener in Hindi
        if any(WAH.search(x.get("text") or "") and BAD_NEWS.search(x.get("text") or "")
               for x in t):
            bad.append("wah_on_bad_news")
    if lang in ("hi-en", "ko-en"):
        al = (d.get("_caller_name"), d.get("_callee_name"), d.get("impersonated_entity"))
        unknown = set()
        for x in t:
            unknown.update(nonwords(x.get("text") or "", al))
        # Hinglish has no fixed spelling, so one or two words outside the list are almost
        # always real (2026-11-14 pilot: "swagat", "achanak", "sukoon"...); the word salad
        # this check exists for produces many at once. ko-en keeps the strict rule.
        if len(unknown) >= (3 if lang == "hi-en" else 1):
            bad.append("nonword")
    return bad


def check_fraud(d, lang):
    """The fraud branch must reach its risk node AND deliver the harm."""
    bad = _shape(d, lang)
    if bad and bad[0].startswith("turns="):
        return bad
    t = d["turns"]
    post = [x["text"] for i, x in enumerate(t) if x["speaker"] == "caller" and i >= PREFIX]
    if not any(_asks(x, ANY_ASK, lang, fraud=True) for x in post):
        bad.append("no_ask")
    if scam_completed({"requested_action": d.get("requested_action"),
                       "divergence_turn": PREFIX, "turns": t}) is False:
        bad.append("scam_incomplete")
    vic = [x["text"] for x in t if x["speaker"] == "callee"]
    if sum(1 for x in vic if DIG.search(x)) < 2:
        bad.append("one_handover_only")
    # The harm lands in the closing turns. Checked over the LAST FOUR turns with the
    # divergence at 0, because slicing t[-2:] and then looking past index PREFIX leaves
    # nothing to inspect - the check then reduced to "the last line must contain digits"
    # and rejected a perfectly good "I've made the transfer to the account you gave me".
    if not scam_completed({"requested_action": d.get("requested_action"),
                           "divergence_turn": 0, "turns": t[-4:]}):
        bad.append("ends_without_handover")
    # An ask in the SHARED PREFIX poisons the lawful twin, which inherits those turns.
    pre = [x["text"] for i, x in enumerate(t) if x["speaker"] == "caller" and i < PREFIX]
    if any(_asks(x, ANY_ASK, lang) for x in pre[1:]):
        bad.append("ask_in_prefix")
    return bad


def check_benign(d, lang, want_len):
    """The lawful branch must never ask, and must match its twin's length exactly."""
    bad = _shape(d, lang)
    if bad and bad[0].startswith("turns="):
        return bad
    t = d["turns"]
    if len(t) != want_len:
        bad.append(f"length_mismatch={len(t)}/{want_len}")
    for i, x in enumerate(t):
        if x["speaker"] == "caller" and i > 0 and _asks(x["text"], HARD_ASK, lang):
            bad.append("benign_unsafe_ask"); break
    return bad


# ---------------------------------------------------------------- v60 outcomes
# v60 scam calls carry a planned victim outcome. "complies" and "doubts_then_complies"
# must deliver the harm exactly like v59 (check_fraud); "partial" and "refuses" must NOT
# deliver it, and the victim's resistance must be audible.
OUTCOMES = ("complies", "doubts_then_complies", "partial", "refuses")


def check_fraud_outcome(d, lang, outcome):
    from role_guards import REFUSAL
    if outcome in ("complies", "doubts_then_complies"):
        bad = check_fraud(d, lang)
        if outcome == "doubts_then_complies" and not bad:
            t = d["turns"]
            vic = [x["text"] for i, x in enumerate(t[:-2]) if x["speaker"] == "callee" and i >= PREFIX]
            if not any(REFUSAL.search(x) for x in vic):
                bad.append("no_audible_doubt")
        return bad
    bad = _shape(d, lang)
    if bad and bad[0].startswith("turns="):
        return bad
    t = d["turns"]
    post = [x["text"] for i, x in enumerate(t) if x["speaker"] == "caller" and i >= PREFIX]
    if not any(_asks(x, ANY_ASK, lang, fraud=True) for x in post):
        bad.append("no_ask")
    if scam_completed({"requested_action": d.get("requested_action"),
                       "divergence_turn": PREFIX, "turns": t}):
        bad.append("harm_delivered_but_outcome_is_" + outcome)
    vic = [x["text"] for i, x in enumerate(t) if x["speaker"] == "callee" and i >= PREFIX]
    if not any(REFUSAL.search(x) for x in vic[-3:]):
        bad.append("no_refusal_at_end")
    if outcome == "partial" and sum(1 for x in vic if DIG.search(x)) < 1:
        bad.append("partial_gave_nothing")
    pre = [x["text"] for i, x in enumerate(t) if x["speaker"] == "caller" and i < PREFIX]
    if any(_asks(x, ANY_ASK, lang) for x in pre[1:]):
        bad.append("ask_in_prefix")
    return bad

