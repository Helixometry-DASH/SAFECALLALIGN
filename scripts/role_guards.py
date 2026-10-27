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
US_TOLLFREE = re.compile(r"(?<![\d+])\+?1[ -]8(?:00|33|44|55|66|77|88)[ -]\d")
