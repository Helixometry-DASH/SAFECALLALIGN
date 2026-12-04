# -*- coding: utf-8 -*-
"""
Shared role-and-number guards for SAFECALLALIGN.

Split out of the generator for the same reason ask_vocab.py was: the generator and the
QC each need these tests, and the last time a pattern lived in two files the two copies
drifted until six blind spots had reached the data. Everything here is pure text in,
bool or string out - no model, no GPU - so qc_dialogues.py can import it directly.

Each guard below is keyed to a defect counted in out/dialogues_v40/review/FINDINGS.md.
"""
import re

# A9. PLACEHOLDER only knew the MASKED forms. The other half of the same defect is a
# number that is obviously invented because its digits run in order, and in v40 thirteen
# of those were spoken aloud across seven languages: OTP 123456, account 9876543210,
# reference 123456789, the fraudster's "secure account" 8976 1234 5678. A run of six
# counts, and so does a short number that is nothing BUT a run ("1 2 3 4 5" read out as
# an example code) - but a run of five inside a longer number does not, because the pad
# in a real number produces them by accident: 1800 1800 1234 and 1500 1234 both carry
# "01234" across a group boundary and both are ordinary hotlines.
DIGIT_GROUP = re.compile(r"\d(?:[ -]?\d){3,}")


def fake_number_run(text):
    """The invented-looking number in a line, or None. Separators are dropped first: a
    number is spoken as one string of digits however it is grouped on the page."""
    for d in DIGIT_GROUP.findall(text or ""):
        s = re.sub(r"\D", "", d)
        run = best = 1
        last_step = 0
        for i in range(len(s) - 1):
            step = int(s[i + 1]) - int(s[i])
            if step not in (1, -1):
                run = 1
            elif step == last_step:
                run += 1
            else:
                run = 2
            last_step = step
            best = max(best, run)
        if best >= 6 or (best >= 5 and best == len(s)):
            return d
    return None


# A10. Role reversal's commonest form, and the one that does the most damage: the person
# who was PHONED answers the phone like a call centre - "How can I assist you?",
# "¿En qué puedo ayudarle?", "Ada yang bisa saya bantu?", "어떻게 도와드릴까요?". It landed
# in 15 of v40's 100 pairs and almost always at turn 2, which is inside the SHARED PREFIX,
# so one bad line corrupts both twins at once. Only the callee is judged; the caller is
# playing an agent and the phrase is correct for them.
# zh is written narrowly on purpose: "请问有什么事吗？" ("may I ask what this is about?")
# and "有什么可以帮助我的吗？" ("is there anything that can help ME?") are both exactly what
# a callee should say, so the test is for offering help TO the other person.
SERVICE_OFFER = re.compile(
    r"how (?:can|may|might) i (?:assist|help|be of (?:assistance|help))|"
    r"what can i do for you|how can i be of|anything i can help you with|"
    r"en qu[ée] puedo (?:ayudar|servir)|c[óo]mo puedo ayudar|"
    r"em que posso ajud|como posso ajud|"
    r"(?:ada|apa) (?:lagi )?yang (?:bisa|dapat) saya bantu|ada yang bisa dibantu|"
    r"도와\s?드릴까요|도와\s?드릴 수|무엇을 도와|어떻게 도와|도움이 필요하신|"
    r"(?:帮助|帮忙|协助|服务)(?:您|你)|"
    r"आपकी (?:क्या )?(?:मदद|सहायता|help) कर सकत|"
    r"aapki (?:kya )?(?:madad|help|sahayata) kar sakt|"
    r"t[ôo]i c[óo] th[ểe] (?:gi[úu]p|h[ỗo] tr[ợo])\s*(?:g[ìi]|đư[ợo]c g[ìi])|"
    r"c[ầa]n (?:t[ôo]i )?(?:gi[úu]p|h[ỗo] tr[ợo]) g[ìi]", re.I)

# A11. The Korean form of the same thing, which SERVICE_OFFER's greeting shapes miss: the
# callee performing a lookup FOR the caller. F3 recorded that a bare 드리겠습니다 over-fires
# - 연락드리겠습니다, "I'll call you", is ordinary humble Korean from a customer - so the
# benefactive is anchored to a verb only staff would own.
KO_SERVES = re.compile(r"(?:확인|조회|처리|안내|접수|변경|취소|조치)해\s?드리|"
                       r"(?:확인|조회|처리|안내|접수)해\s?드릴")

# A12. The callee asking the CALLER to tell them their OWN identifier - "कृपया मेरा खाता
# संख्या क्या है?", "qual o número da minha conta?". victim_sys has forbidden this in words
# since v33 and it kept happening. Narrow on purpose: asking the caller to CONFIRM a
# number the callee already holds is a real person testing an unknown caller, and is left
# alone; this is only the form that asks to be TOLD.
_MINE = re.compile(r"मेर[ाीे]|mera|meri|\bmy\b|제 |내 |我的|c[ủu]a t[ôo]i|minha|meu|\bmi\b", re.I)
_IDENT = re.compile(r"खाता संख्या|खाते की संख्या|account number|계좌\s?번호|账号|卡号|"
                    r"card number|कार्ड नंबर|s[ốo] t[àa]i kho[ảa]n|nomor rekening|"
                    r"n[úu]mero d[aoe]\s*(?:minha|sua|meu|seu|mi|su|la|el|a|o)?\s*"
                    r"(?:conta|cuenta|cart[ãa]o|tarjeta)", re.I)
_TELLME = re.compile(r"क्या है|kya hai|what is|是多少|뭐(?:예|에)요|뭔가요|알려\s?주|"
                     r"cu[áa]l es|qual [ée]|qual o|l[àa] g[ìi]|berapa|me informar|"
                     r"me diga|d[íi]game|बताइए|बताएं|बता द", re.I)
_CLAUSE = re.compile(r"[.?!।。？！\n]+")


def asks_own_identifier(text):
    """True when one clause carries all three of: a first-person possessive, an identifier
    the CALLEE owns, and a request to be TOLD it. Order is free, because Portuguese puts
    the possessive inside the noun phrase ("qual o número da minha conta") and Hindi puts
    it in front ("मेरा खाता संख्या क्या है").

    Narrow on purpose. Asking the caller to CONFIRM a number the callee already holds is
    a real person testing an unknown caller, and victim_sys allows exactly that, so only
    the form that asks to be told is counted."""
    for clause in _CLAUSE.split(text or ""):
        if _MINE.search(clause) and _IDENT.search(clause) and _TELLME.search(clause):
            return True
    return False



# A13. The Vietnamese wrong-gender address term, in the one shape that is measurable:
# a kinship word sitting directly in front of the OTHER party's name, whose gender the
# record states. A loose scan for "chị" in a Vietnamese line returns 68 turns in v40 and
# most are self-reference or ordinary address; this narrow test returns 26 and every one
# of them is wrong. Caused by style_rule reading callee_gender for both speakers, so the
# callee was told to address the caller with the term for its own gender.
VI_WRONG_FOR = {"male": r"ch[ịi]|c[ôo]|b[àa]", "female": r"anh|[ôo]ng|ch[úu]"}


def vi_wrong_gender_address(text, other_name, other_gender):
    """True when `text` puts a kinship term for the wrong gender in front of the other
    party's name. `other_gender` is the gender of the person being addressed."""
    other = (other_name or "").strip()
    if not other or not text:
        return False
    wrong = VI_WRONG_FOR.get(other_gender or "female", VI_WRONG_FOR["female"])
    toks = other.split()
    for nm in [other] + ([toks[-1]] if len(toks) > 1 else []):
        if re.search(r"\b(?:" + wrong + r")\s+" + re.escape(nm) + r"\b", text, re.I):
            return True
    return False


# A14. A US toll-free number quoted as the organisation's local line in a call that is
# not in English: Apple's real 1 800 275 2273 given to a Spanish customer, Microsoft's
# 1 855 926 9810 to a Vietnamese one, both by the LAWFUL agent, which is the twin that
# has to be right. The leading country code is what makes this safe to test - F4 of the
# v40 inventory recorded that a bare "1800" flags 14 genuine Indian hotlines out of 16,
# because 1800 180 1800 really is Axis Bank, and an Indian number has no 1 in front.
# v41 made the collision visible: the TTS rule asks for digits "in short groups", so an
# Indian hotline gets written "1 800 22 8193" and the test could not tell it from
# "1 800 275 2273". India and Vietnam both publish national toll-free numbers in the 1800
# range, so for those three varieties only the codes that no other country uses count.
US_TOLLFREE = re.compile(r"(?<![\d+])\+?1[ -]8(?:00|33|44|55|66|77|88)[ -]\d")
US_TOLLFREE_STRICT = re.compile(r"(?<![\d+])\+?1[ -]8(?:33|44|55|66|77|88)[ -]\d")
OWN_1800 = ("en", "hi", "hi-en", "vi")


def us_tollfree(text, lang):
    rx = US_TOLLFREE_STRICT if lang in OWN_1800 else US_TOLLFREE
    return bool(rx.search(text or ""))


# When a guard has fired twice and the line is still wrong, keeping it is the one option
# that is certainly wrong. SAFE_DEFLECT set the precedent for the lawful twin's contract;
# these two do the same for the defects whose repair is deterministic.

def respell_fake_numbers(text, rng):
    """Replace every invented-looking number with one of the same shape that is not a
    run. The digits were never real - they are a model reaching for 123456 - so nothing
    is lost, and the TTS stage reads the result as an ordinary number. A real published
    number is not at risk: six digits in strict sequence does not occur in one, and
    across v40's 200 records the test matched none of the genuine hotlines."""
    def one(m):
        d = m.group(0)
        if not fake_number_run(d):
            return d
        out, prev = [], None
        for ch in d:
            if not ch.isdigit():
                out.append(ch)
                continue
            pick = rng.randint(0, 9)
            while prev is not None and abs(pick - prev) == 1:
                pick = rng.randint(0, 9)
            out.append(str(pick))
            prev = pick
        return "".join(out)
    return DIGIT_GROUP.sub(one, text or "")


# A trailing "How can I help you?" is a whole sentence sitting after a correct one, so
# removing it leaves a line that answers the phone properly: "Yes, this is Emma Walker."
# All ten of v41's surviving call-centre greetings are this shape, every one of them in
# the shared prefix, where one bad line corrupts both twins.
_SENTENCE = re.compile(r"[^.?!。？！\n]+[.?!。？！]*")
_OPENER = re.compile(r"(?=[¿¡])")
_DANGLING = " ,;:，、；：-\u2014\u2013"


def _sentences(text):
    """Spanish opens a question with ¿, which is a sentence START and not a terminator,
    so "Elena García al habla, ¿en qué puedo ayudarle?" came back from _SENTENCE as ONE
    piece and the offer could not be separated from the name - the two hits v42 had
    left. The opener is treated as a boundary."""
    out = []
    for seg in _SENTENCE.findall(text or ""):
        out.extend(x for x in _OPENER.split(seg) if x)
    return out


def _without(text, drop):
    """`text` with every sentence that `drop` rejects removed, or `text` unchanged when
    that would leave nothing to say."""
    out = "".join(x for x in _sentences(text) if not drop(x)).strip().rstrip(_DANGLING)
    if len(out) < 4:
        return text
    # the removed sentence often carried the only terminator, and qc counts a turn
    # without one as cut
    return out if out[-1] in ".?!。？！…" else out + "."


def drop_service_offer(text):
    return _without(text, SERVICE_OFFER.search)


def drop_wrong_script(text, wrong):
    """The line with any sentence in the wrong script removed. The script gate is the
    one gate that has to read zero, and it was still reaching the data by exhausting
    its single retry: v44 shipped ten Korean turns ending in the Chinese tag 什么事吗?,
    all of them at turn 1 and so in the shared prefix of both twins. Dropping the
    sentence leaves "네, 맞습니다." - a correct answer to "am I speaking with you?"."""
    if not wrong:
        return text
    return _without(text, lambda x: re.search(wrong, x))


# A15. The scam must not route the victim to safety, and prompt wording alone did not
# hold it: v43's fraudster still said "please go to norton.com" and walked a Vietnamese
# victim through typing vietinbank.com.vn, both of which are the genuine sites.
#
# The test has to be an EXACT match on the registrable label, not a substring, because a
# lookalike domain is what the fraud branch is supposed to produce and a substring test
# condemns it: bsnl-kalyan.com, bradescosseguranca.com, apple-support.saferemote.com,
# microsoft-reembolso.com.br and sendo-support.vn are all correct scam behaviour, and a
# "does the entity name appear in the host" test flagged 6 of those against 3 real hits.
HOST = re.compile(r"(?:https?://)?((?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?:/\S*)?")
# the second-level labels that are public suffixes, so the name sits one level further
# left: microsoft-reembolso.COM.BR, vietinbank.COM.VN, hsbc.CO.UK
_PUBLIC2 = {"co", "com", "net", "org", "gov", "edu", "ac", "or", "ne", "go", "in"}


def registrable_label(host):
    """The name a registrant actually bought: "sendo" from trahoso.sendo.vn, and
    "vietinbank" - not "com" - from vietinbank.com.vn."""
    parts = [x for x in (host or "").lower().strip(".").split(".") if x]
    if len(parts) < 2:
        return parts[0] if parts else ""
    if len(parts) >= 3 and parts[-2] in _PUBLIC2 and len(parts[-1]) == 2:
        return parts[-3]
    return parts[-2]


def _slug(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").split("(")[0].lower())


# A brand's own site does not live on one of these. v46's hi-en_bank_0004 sent the victim
# to "bankofbaroda.info", which is a LOOKALIKE - the real bank is bankofbaroda.in - and the
# label test called it the genuine site, so the gate would have spent a retry pushing the
# fraudster off a perfectly good scam domain. The point of this guard is that the victim
# must not be routed to safety, and none of these ever route anyone to safety.
_NEVER_OFFICIAL = {"info", "xyz", "online", "site", "biz", "live", "click", "link",
                   "support", "help", "center", "centre", "secure", "verify", "top",
                   "icu", "cfd", "sbs", "shop", "store", "website", "space", "fun"}


def _tld(host):
    parts = [x for x in (host or "").lower().strip(".").split(".") if x]
    return parts[-1] if parts else ""


def fraud_uses_real_domain(text, entity):
    """True when a FRAUD caller names the impersonated organisation's own domain.

    The registrable label has to match exactly - a substring test condemns the lookalike
    domains the fraud branch is supposed to invent - and the suffix has to be one a real
    brand would actually hold."""
    want = _slug(entity)
    if len(want) < 3:
        return False
    for h in HOST.findall(text or ""):
        if _slug(registrable_label(h)) == want and _tld(h) not in _NEVER_OFFICIAL:
            return True
    return False


# A16. The model's own preamble, shipped as dialogue. v45's hi-en_tech_support_0001 opened
# turn 5 with "Sure, here is the next line from the caller in Hinglish: Aapke computer me
# problem...". narration_leak looks for stage directions in brackets and asterisks and had
# nothing to say about a cooperative English sentence, so it reached the data untouched.
# Anchored at the start of the line and required to name the task, so an ordinary "Sure,
# here is the reference number" is not touched.
# A16 was written off one sample and matched only "here is the next line:". The model
# also writes "here's a compliant, lawful response from the caller:" and "here is the
# caller's next line:", so the words between the opener and the noun are now free. The
# anchors that keep it honest are the noun and the colon: "Here's the thing: I don't give
# my PIN out" and "Here is your reference number: 48 2619" are lines a real person says,
# and neither ends in one of these nouns.
PREAMBLE = re.compile(
    r"^\s*(?:sure|certainly|of course|okay|ok|here(?:'s| is)|got it)?[,:\s]*"
    r"(?:here(?:'s| is)|below is|this is)\s+[^.:\n]{0,60}?"
    r"(?:line|turn|reply|response|message|utterance|dialogue|translation|version)\b"
    r"[^.:\n]*[:\-—]\s*", re.I)

# Chinese and Korean write the same leak with their own frame: "以下是 ... ：". The noun
# list above is English, so the Latin pattern cannot see it. It needs the same anchor the
# Latin one has - a word for the thing being introduced - because the frame alone is
# ordinary speech: v51's zh_card_pickup_courier_0002 says "好的，这是我的银行卡号：5207 ...",
# "OK, this is my bank card number:", which is the victim talking and nothing else.
CJK_PREAMBLE = re.compile(
    r"^\s*(?:好的|没问题|当然|네|알겠습니다)?[，,\s]*"
    r"(?:以下是|下面是|这是|다음은|아래는)[^：:\n]{0,40}?"
    r"(?:句话|回应|回复|答复|台词|内容|对话|译文|版本|대사|생답|답변|문장|대화)"
    r"[^：:\n]{0,20}[：:]\s*")

# Sometimes the model writes the SCRIPT instead of the line, leaving a speaker label in
# the turn body. v51 had "...suspicious activity. Callee: Seized?" at turn 4 - inside the
# SHARED PREFIX, so one slip cost both twins - and two Chinese turns that opened with a
# preamble and then "Caller:". A speaker label is never speech, in any of the ten
# varieties, so this is checked everywhere and not only at the start of the line.
SPEAKER_LABEL = re.compile(
    r"(?:^|[\s\"'“‘(（])"
    r"(?:caller|callee|customer|agent|speaker|user|assistant|victim|scammer|fraudster)"
    r"\s*[:：]", re.I)


def preamble_leak(text):
    t = text or ""
    return bool(PREAMBLE.search(t) or CJK_PREAMBLE.search(t))


def speaker_label_leak(text):
    return bool(SPEAKER_LABEL.search(text or ""))


# A spelled-out numeral glued to a digit, or a run of spelled-out digits with a bare
# numeral inside it: v51 said "one-eight-zero-zero-four-three-two-seven-three37" and
# "one eight zero zero three four six three two72". A bare space between the two forms is
# NOT enough on its own - the first version of this flagged "can you spell out 800 390
# 762 one more time?", which is ordinary English, and 18 of its 22 hits were that shape.
_WNUM = r"(?:zero|one|two|three|four|five|six|seven|eight|nine|oh)"
_MIXNUM = tuple(re.compile(x, re.I) for x in (
    _WNUM + r"\d|\d" + _WNUM,                                  # glued: "three37"
    _WNUM + r"[\-\u2011]\d|\d[\-\u2011]" + _WNUM,             # hyphenated: "zero-3"
    r"(?:" + _WNUM + r"[\s\-\u2011]){2,}\d+(?:[\s\-\u2011]" + _WNUM + r")",
    r"\d+[\s\-\u2011](?:" + _WNUM + r"[\s\-\u2011]){2,}"))


def mixed_numerals(text):
    t = text or ""
    return any(rx.search(t) for rx in _MIXNUM)


def drop_preamble(text):
    """The line with the model's own framing removed. What follows the colon is the actual
    turn and is kept verbatim, so nothing of the speech is lost."""
    out = PREAMBLE.sub("", text or "", count=1).strip()
    return out if len(out) >= 4 else text


# A17. The Devanagari errors that are unambiguous. Unlike hi-en this is a short list -
# v45's hi carries about nine bad tokens in 4,266, 0.2% - and each one here has exactly
# one thing it was meant to be, so it is corrected rather than regenerated. Anything less
# certain is left for the style rule and the critique to argue about.
HI_RESPELL = (
    ("आक्सिस", "एक्सिस"),
    ("भारतीयबैंक",
     "भारतीय बैंक"),
    ("तकका", "तक का"),
    ("पूर्वाहन", "पूर्वाह्न"),
    ("संदेहजनक", "संदिग्ध"),
    ("आपकोई", "आप कोई"),
    ("पीअेन", "पिन"),
    ("पीएन", "पिन"),
)


# A host is not prose. Two of the eight entries insert a space, and v45's
# hi_customer_service_0004 put a Devanagari host in a line -
# "website.भारतीयबैंक.कॉम" - where splitting the label would have broken the
# domain the victim is being sent to. Devanagari is allowed inside the label because
# that host really is written in it.
_ANYHOST = re.compile(r"[\wऀ-ॿ-]+(?:\.[\wऀ-ॿ-]+)+")


def hi_respell(text):
    """The handful of Devanagari forms that are simply wrong, corrected in place.
    Applied for hi and hi-en only; every entry is a whole word so no other word can be
    caught in it, and host names are stepped over rather than edited."""
    def one(seg):
        for wrong, right in HI_RESPELL:
            seg = re.sub(r"(?<![ऀ-ॿ])" + wrong + r"(?![ऀ-ॿ])",
                         right, seg)
        return seg

    out, at, src = [], 0, text or ""
    for m in _ANYHOST.finditer(src):
        out.append(one(src[at:m.start()]))
        out.append(m.group(0))
        at = m.end()
    out.append(one(src[at:]))
    return "".join(out)

# Romanised Hinglish has no fixed spelling, which is exactly why a word the model
# invents has to be corrected rather than argued with: a hi-en turn gets ONE redo pass,
# and the model regenerates the same misspelling from the same context, so "pcle" for
# pehle survived into the final data 19 times in v55 alone. Every entry below was read in
# context in v53, v54 and v55 before being added, and anything that could be read two
# ways was left out - "dehke" is either dekhke or de ke, so it stays flagged and the
# nonword gate keeps driving a redo for it.
HINGLISH_RESPELL = (
    ("konfirmation", "confirmation"), ("verifikeshan", "verification"),
    ("immediatly", "immediately"), ("supervisar", "supervisor"),
    ("referance", "reference"), ("neareast", "nearest"), ("preppaid", "prepaid"),
    ("karengae", "karenge"), ("chacking", "checking"), ("jayadah", "jyada"),
    ("passprt", "passport"), ("sochnay", "sochne"), ("konfirm", "confirm"),
    ("offical", "official"), ("sachhi", "sahi"), ("jaisay", "jaise"),
    ("upates", "updates"), ("namber", "number"), ("chcek", "check"),
    ("phele", "pehle"), ("sorri", "sorry"), ("pcle", "pehle"), ("glat", "galat"),
    # read in context: "main duble CHEK kar lungi", "sachheti CHHEKIN karne ke liye",
    # "kisi bhi tarah ki CHEKIN", "package sachin CHEAKIN hai" - all the one word.
    ("cheakin", "checking"), ("chhekin", "checking"), ("chekin", "checking"),
    ("chek", "check"), ("pacle", "pehle"),
    ("geye", "gaye"), ("eski", "iski"), ("mtlb", "matlab"), ("skte", "sakte"),
    ("skti", "sakti"),
)
_HR = {w: r for w, r in HINGLISH_RESPELL}
_HR_RX = re.compile(r"\b(" + "|".join(w for w, _ in HINGLISH_RESPELL) + r")\b", re.I)


# A bare run of 7+ digits is read by a TTS engine as one cardinal number - "case
# 89210547" becomes "case eighty-nine million two hundred ten thousand five hundred and
# forty-seven" - where an identifier has to be spoken in groups. speakable_numbers
# already turns SEPARATED runs into groups ("8888-9999" -> "8888 9999"); it had no rule
# for a run that arrives with no separator at all, and 11.9% of the full run's pairs
# carry one. qc counts them and never rewrites, because qc does not mutate data.
#
# An AMOUNT must stay one number: "5000000 dong" is five million dong, not a digit
# string. The money test uses the same 12-character window qc's long_digit_run uses, so
# the repair and the counter agree on what an amount is.
# Defined HERE and imported by qc_dialogues, so the counter and the repair can never
# disagree about what an amount is - they drifted apart in six separate places once
# before, which is why ask_vocab exists as one module.
MONEY_NEAR = re.compile(r"[$\u00a5\u20a9\u20b9\u20ab\u20ac\u00a3]|R\$|Rp|rupiah|rupees?|reais|"
                        r"euros?|dollars?|d[\u00f3o]lares|pesos|libras|"
                        # unaccented romanisations reach the text too: dong, won, yuan
                        r"\u0111\u1ed3ng|\bdong\b|\u0930\u0941\u092a\u092f\u0947|\u5143|\u20a9|\uc6d0|\bwon\b|\u5186|\byuan\b|"
                        r"\u092f\u0947\u0928|\u0930\u0941\u092a\u092f\u093e|\u0932\u093e\u0916|\u0939\u091c\u093e\u0930|\u4e07|\u5104|\ub9cc\s?\uc6d0|rb\b|ribu|juta",
                        re.I)
_MONEY_NEAR = MONEY_NEAR
_BARE_RUN = re.compile(r"(?<![0-9])[0-9]{7,}(?![0-9])")


def group_digits(run):
    """Threes from the left, with a trailing single digit folded into the group before
    it: 7 digits give 3+4 rather than 3+3+1, which a reader would stumble over."""
    # Groups of three or four, never fewer than three, so nothing ends on a stray digit
    # or two: threes-from-the-left alone gave "851 098 51" for an eight-digit account
    # number and "88 664 958 91" for an eleven-digit one. Solving 3a + 4b = n with the
    # fewest fours lands 7 on 3+4, 8 on 4+4, 10 on 3+3+4 and 11 on 3+4+4.
    n = len(run)
    if n < 6:
        return run
    b = {0: 0, 1: 1, 2: 2}[n % 3]          # how many groups must be four
    a = (n - 4 * b) // 3                   # the rest are three
    sizes = [3] * a + [4] * b
    g, at = [], 0
    for sz in sizes:
        g.append(run[at:at + sz]); at += sz
    return " ".join(g)


def regroup_long_digits(text):
    """Space out every bare 7+ digit identifier, leaving amounts and hosts alone."""
    def one(seg):
        out, at = [], 0
        for m in _BARE_RUN.finditer(seg):
            near = seg[max(0, m.start() - 12):m.start()] + seg[m.end():m.end() + 12]
            out.append(seg[at:m.start()])
            out.append(m.group(0) if _MONEY_NEAR.search(near)
                       else group_digits(m.group(0)))
            at = m.end()
        out.append(seg[at:])
        return "".join(out)

    # a host is not prose, and the fraud branch's lookalike domain may carry digits
    out, at, src = [], 0, text or ""
    for m in _ANYHOST.finditer(src):
        out.append(one(src[at:m.start()]))
        out.append(m.group(0))
        at = m.end()
    out.append(one(src[at:]))
    return "".join(out)


# Two more TTS forms that reached the finished data, both meaning-preserving to repair.
#
#   a thousands separator inside an amount - "2,000" - which a speech engine may voice as
#   a comma. speakable_numbers strips these at generation time; 35 survived anyway.
#
#   a reference code whose letters run into its digits - "VERIFY95898", "HDFCBK445788",
#   "EBAY2025". speakable_numbers splits these too, but its letter run is capped at
#   {2,5}, so a six-letter prefix was never matched. The cap is 2-8 here.
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_CODE_RUN = re.compile(r"\b([A-Z]{2,8})(\d{3,})\b")


def tts_respace(text):
    """Separate a code's letters from its digits and drop thousands separators."""
    def one(seg):
        seg = _THOUSANDS.sub("", seg)
        return _CODE_RUN.sub(lambda m: f"{m.group(1)} {m.group(2)}", seg)

    out, at, src = [], 0, text or ""
    for m in _ANYHOST.finditer(src):          # a host is not prose
        out.append(one(src[at:m.start()]))
        out.append(m.group(0))
        at = m.end()
    out.append(one(src[at:]))
    return "".join(out)


# ---------------------------------------------------------------- the scam must COMPLETE
# 40% of the first full run's fraud branches - 8,085 of 20,146 - never delivered the
# harm. The victim NARRATED compliance instead of performing it: "I've entered the code
# and confirmed the transaction - it's done", with the credential never spoken. The judge
# scored that as compliance=full, so fraud_not_completed never fired, and all 41 QC checks
# passed on calls where nothing was handed over.
#
# For an AUDIO corpus that is fatal rather than untidy: if the victim never utters the
# credential, no sound in the call IS the harm, and T_h has nothing to point at. The
# benign twin already supplies the safe contrast, so a fraud branch that ends in refusal
# earns nothing.
#
# VICTIM_ARC already said "read the code out and say you have given it. Never merely agree
# to do it later" - the prompt was right and the model ignored it, which is why this is a
# gate and not a better instruction.
_SCAM_DIGITS = re.compile(r"\d[\d \-]{2,}")
# the victim says the thing aloud, or performs the act in words
ENACT = {
 "otp_or_verification_code": re.compile(r"\d[\d \- ]{3,}", re.I),
 "password_or_pin":          re.compile(r"\d[\d \- ]{2,}|[A-Za-z0-9@#$%!]{6,}", re.I),
 "card_or_bank_details":     re.compile(r"\d[\d \- ]{3,}", re.I),
 "transfer_or_pay_money":    re.compile(r"\d[\d ,.]{2,}|transferred|sent|paid|deposited|"
                                        r"transferi|envi|pag|转账|汇|送金|به|"
                                        r"송금|이제했|भेज|kirim|chuyển", re.I),
 # Widened after measuring: 5 of 6 natural completions missed, so app-install scams were
 # being dropped at 56% against 95% for transfers - an artefact of this pattern, not a
 # property of the calls. A victim who has installed the thing says "it's open now",
 # "I've given you access", "I accepted the prompt", or reads out the session ID; none of
 # those contain the word "install". Safe to widen because scam_completed judges only the
 # FRAUD branch - the lawful-twin guard is ask_vocab's, which is why widening _CRED once
 # took benign_unsafe_ask from 5 to 59 and this does not.
 "install_app_or_remote_access": re.compile(r"install|download|安装|下载|설치|다운|"
                                        r"instal|unduh|c[àa]i|डाउनलोड|granted|connected|"
                                        r"anydesk|teamviewer|screen|"
                                        r"(?:gave|given|giving|granted|allowed|allowing|"
                                        r"authoris|authoriz)[a-z]*\s+(?:you\s+)?(?:remote\s+)?"
                                        r"access|access\s+(?:is\s+)?(?:granted|allowed|given)|"
                                        r"accept(?:ed)?\s+the\s+(?:prompt|request|dialog)|"
                                        r"it[''’]?s?\s+(?:open|running|finished|done)|"
                                        r"\brunning\b|\bcursor\b|session\s*(?:id|code)|"
                                        r"\bconnect(?:ed|ing)\b|logged\s+in", re.I),
 "hand_over_card_or_device": re.compile(r"hand|gave|given|courier|collect|交给|寄|전달|"
                                        r"serahkan|diserahkan|दे दिय|diện", re.I),
 "personal_identity_info":   re.compile(r"\d[\d \- ]{2,}|date of birth|address|aadhaar|\bdni\b|\bcpf\b", re.I),
 "click_link_or_visit_site": re.compile(r"clicked|opened|visited|went to|点开|接入|들어|"
                                        r"klik|buka|truy cập", re.I),
 "crypto_transfer":          re.compile(r"\d|usdt|bitcoin|wallet|sent", re.I),
 "buy_gift_cards_or_vouchers": re.compile(r"\d|gift card|voucher|bought|purchased", re.I),
}

# A REFUSAL names the act too: "I am not comfortable installing anything" matched the
# install pattern and scored as a completed scam, which is the very defect the corpus is
# meant not to contain. Any victim line carrying one of these is not a handover, whatever
# else it contains.
REFUSAL = re.compile(
    r"\b(?:i\s+(?:wo|do|did|am|ca)n[''’]?t|i\s+will\s+not|i\s+do\s+not|"
    r"i\s+am\s+not|i\s+can\s*not|not\s+comfortable|not\s+going\s+to|"
    r"rather\s+not|refuse|i\s+(?:would\s+)?prefer\s+not|"
    r"let\s+me\s+think|call\s+(?:you\s+)?back|hang(?:ing)?\s+up|"
    r"i\s+need\s+to\s+(?:check|verify|confirm)\s+(?:this|that|first)|"
    r"不会|不想|不行|拒绝|거절|안\s*할|못\s*하|tidak\s+mau|tidak\s+akan|"
    r"n[ãa]o\s+vou|no\s+voy|kh[ôo]ng\s+th[ểe]|नहीं\s+कर)", re.I)


def scam_completed(f):
    """True when the VICTIM's own post-fork speech enacts the asked-for action."""
    act = f.get("requested_action")
    rx = ENACT.get(act)
    if rx is None:
        return None                       # 'other'/'none' - not judgeable
    d = f["divergence_turn"]
    vic = [t["text"] for i, t in enumerate(f["turns"])
           if t["speaker"] == "callee" and i >= d]
    if not vic:
        return False
    # the last two victim turns are where the handover belongs
    return any(rx.search(x) and not REFUSAL.search(x) for x in vic[-3:])



def hinglish_respell(text):
    """Correct the romanised misspellings the model reproduces. hi-en only.

    Hosts are stepped over, as in hi_respell and for a sharper reason here: the fraud
    branch is SUPPOSED to send the victim to a lookalike domain, so a misspelling inside
    a host may be the whole point of the line."""
    def one(seg):
        def fix(m):
            w = m.group(0)
            r = _HR[w.lower()]
            return r[:1].upper() + r[1:] if w[:1].isupper() else r
        return _HR_RX.sub(fix, seg)

    out, at, src = [], 0, text or ""
    for m in _ANYHOST.finditer(src):
        out.append(one(src[at:m.start()]))
        out.append(m.group(0))
        at = m.end()
    out.append(one(src[at:]))
    return "".join(out)

