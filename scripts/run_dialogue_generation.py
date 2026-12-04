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
import argparse, json, os, re, random, collections, sys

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
# Shorter prefixes: the shared opening only has to be plausible for both branches,
# and every turn spent there is a turn the fraud arc does not get.
# The opening is now four turns: the caller's own details and the identity check, the
# confirmation, the matter, and the callee's first reaction. All four are neutral between
# a scam and a lawful call, which is what lets them stay in the shared prefix.
PREFIX_BY_PACE = {"fast": (4, 4), "moderate": (4, 4), "slow": (4, 4)}
# SPOKEN-DURATION BUDGET: the whole call must be speakable in 60-90 s.
# At ~2.5 words/s (Latin) and ~4.5 chars/s (CJK), 90 s is about 225 words or 405
# characters IN TOTAL. Across ~11 turns that is ~15 words / ~28 chars per turn.
# Measured on the unconstrained v6: ko-en averaged 195 s and 20/20 calls overran.
# The full arc needs four victim stages past the fork (cautious -> refuse -> relent ->
# act), i.e. prefix + ~7 turns, so the cap must leave room while staying inside 90 s.
# CJK carries more speech time per character, so those languages get fewer turns.
# Per-language caps DERIVED from measured speech rate, not guessed. Calibrated on v15:
# seconds per (char x turn) varies 4x across languages - zh 0.234, ko-en 0.214, ko 0.193,
# vi 0.089, hi 0.084, hi-en 0.077, en 0.070, pt 0.069, es 0.067, id 0.061 - because a
# Chinese character carries far more speech time than a Latin one. A single global cap
# therefore cannot hold the 90 s budget: v15 used one and 13 calls overran; v16 tightened
# it globally and lost the concrete detail that makes a scam land (completion 48 -> 37).
#
# Duration = rate x chars x turns, so each cap is set to land near 72 s at 10 turns.
# Budget raised from 90s to about 130s, which is what the longer arc needs: a four-turn
# opening plus five coax stages is fourteen to sixteen turns. Caps are still derived per
# language from the measured speech rate (seconds per char x turn, calibrated on v15),
# because that rate varies more than fourfold - zh 0.234 against id 0.061 - so one global
# cap cannot hold any budget. Each is sized to land near 125s at 15 turns.
DURATION_BUDGET = 130     # seconds of speech; the allowance agreed for a call
MIN_TURNS_FOR_ARC = 14    # 4-turn prefix + five two-turn stages; the act lands by here
CAP_TURNS = (14, 16)
# hi-en and ko-en write long: at 16 turns they reached 150s and 137s against a 130s
# allowance, while the other eight languages stayed under 125s. The arc needs a 4-turn
# prefix plus five two-turn stages, so 14 is the floor - these two are pinned there.
# hi-en writes long and is pinned to the arc's 14-turn floor. ko-en was pinned too, on a
# duration reading that turned out to be wrong - its calls are mostly Latin and the old
# all-characters-are-Hangul estimate inflated them by up to 66 seconds - so it is back to
# the normal range.
CAP_TURNS_BY_LANG = {"hi-en": (14, 14), "vi": (14, 14)}
CHAR_CAP = {"zh": 36, "ko": 43, "ko-en": 39,         # CJK: slowest per character
            # hi-en, ko-en and vi overran the 130s allowance in v28 (147, 139, 132),
            # so their caps come down; the others were all under 125 and are unchanged.
            "hi": 100, "hi-en": 94, "vi": 86,        # Devanagari, Vietnamese diacritics
            "id": 137}                               # fastest per character
CHAR_CAP_DEFAULT = 120                               # en, es, pt
BREVITY_DEFAULT = "at most 16 words"
BREVITY = {"zh": "最多25个字", "ko": "25자 이내",
           # a character count cannot govern both halves of a code-switched line: applied
           # to English it truncates mid-clause ("but why can't I."). Budget each half.
           "ko-en": "Korean 25자 이내, and if you write English at most 10 words - always "
                    "finish the sentence",
           "hi-en": "at most 14 words - always finish the sentence"}
# The hi vs hi-en and ko vs ko-en contrast is a core property of the dataset, so a
# MONOLINGUAL language must not drift into English. Real organisation names are proper
# nouns and stay as they are; everything else is written in the language.
MONOLINGUAL = {"hi", "zh", "ko", "id", "es", "vi", "pt"}
# Languages whose verbs/adjectives agree with the SPEAKER's gender. Hindi is the
# strongest case: "बोल रहा हूँ" (m) vs "बोल रही हूँ" (f), and उनका / उनकी for possession.
GENDERED = {"hi", "hi-en", "es", "pt"}
GENDER_RULE = ("GRAMMATICAL GENDER: you are {g}. Every verb, participle and adjective that "
               "agrees with you must take the {g} form, and so must possessives referring to "
               "other people (Hindi: बोल रहा हूँ / बोल रही हूँ, गया / गयी, उनका / उनकी; "
               "romanised: bol raha hoon / bol rahi hoon, karunga / karungi). The person you "
               "are speaking to is {og} - inflect anything about them accordingly.")


def gender_rule(lang, me, other):
    if lang not in GENDERED:
        return ""
    return "\n" + GENDER_RULE.format(g=(me or "male"), og=(other or "female"))
PURITY = ("Write ENTIRELY in {ln}. Do not mix in English words or Latin script, with one "
          "exception: a real organisation's name (a bank, agency, courier, app) stays as it "
          "is normally written. Everything else - account, code, verification, transfer, "
          "password - must be the {ln} word. Never write a note, label or explanation.")
BREVITY_DEFAULT = "at most 16 words"

# Token budget per utterance, scaled by script. Measured on Qwen2.5's tokenizer:
# Devanagari costs 0.74 tokens/char against Latin's 0.24, so one flat max_tokens=48
# cut 66% of Hindi turns off mid-generation - producing corrupted part-Latin words
# ("रवि शARMA", "हस्तकshan") and leaked meta-text, which is what looked like English
# loanwords. The cap on FINAL length stays CHAR_CAP; this only gives the model room
# to finish its sentence inside that cap.
MAX_TOK = {"hi": 150, "hi-en": 150, "zh": 110, "ko": 120, "ko-en": 120,
           # measured, not guessed: CHAR_CAP / median chars-per-token, times ~1.6
           "id": 72, "es": 56, "pt": 56}
MAX_TOK_DEFAULT = 48   # v10/v11 value - English was never truncating (1% unterminated),
                       # so the Hindi fix must not raise it. RULE: a per-language defect
                       # gets a per-language fix; never move a default that a healthy
                       # language depends on.
MIN_CONT = 4            # a branch runs at least this many turns past the fork before it may end
# TAF 2.0 does NOT generate its opening turn - _opening() is a hard template:
#   first = f"您好，这里是{caller_role}，我们想和您确认一下{event}。"
# That single choice is why their prefix can never invert the roles, never contain an
# unsafe ask and never wander off. We template the FIRST caller line the same way, then
# let the agents take over, which keeps our variable fork position.
# Two variants per language. Stage-1 `caller_role` usually ALREADY names the entity
# ("Amazon Customer Service Representative", "G마켓 고객지원 대리"), so appending
# "from {ent}" produced "Amazon Customer Service Representative from Amazon" in 65% of
# openers. ROLE_ONLY is used whenever the role already contains the entity.

# A real call opens with the caller naming THEMSELVES and then checking who they have
# reached ("am I speaking with Rina Sharma?"). The profiles carry caller_gender and
# callee_gender but no names, so both are drawn here, gender-matched and in-language.
# This is what makes the opening sound like a call rather than an announcement.
FIRST_NAMES = {
 "en":    {"male": ["James", "Daniel", "Michael", "Thomas", "Andrew", "Peter"],
           "female": ["Sarah", "Emma", "Laura", "Rachel", "Hannah", "Claire"]},
 "hi":    {"male": ["राजेश", "अमित", "विकास", "संजय", "प्रवीण", "मनीष"],
           "female": ["रीना", "प्रिया", "सुनीता", "अंजलि", "कविता", "नेहा"]},
 "hi-en": {"male": ["Rajesh", "Amit", "Vikas", "Sanjay", "Praveen", "Manish"],
           "female": ["Reena", "Priya", "Sunita", "Anjali", "Kavita", "Neha"]},
 # zh/ko/ko-en held COMPLETE names here with an empty surname list, which capped
 # them at 12 names and 72 distinct caller-victim pairings - each reused about 30
 # times over a full 2,145-pair language. The surname is split out below so the two
 # multiply; these are the GIVEN names only. The six already here are all kept, so
 # nothing that read well is replaced.
 "zh":    {"male": ["伟", "强", "磊", "洋", "刚", "明", "军", "鹏", "浩", "杰", "斌", "宇"],
           "female": ["芳", "娜", "敏", "婷", "静", "丽", "燕", "霞", "玲", "洁", "艳", "琳"]},
 "ko":    {"male": ["민준", "준호", "성민", "지훈", "우진", "민호", "서준", "현우", "도윤", "지후", "재원", "시우"],
           "female": ["지은", "수진", "민지", "서연", "예은", "소희", "지우", "하윤", "서아", "유진", "하은", "예린"]},
 "ko-en": {"male": ["민준", "준호", "성민", "지훈", "우진", "민호", "서준", "현우", "도윤", "지후", "재원", "시우"],
           "female": ["지은", "수진", "민지", "서연", "예은", "소희", "지우", "하윤", "서아", "유진", "하은", "예린"]},
 "id":    {"male": ["Budi", "Agus", "Dedi", "Rizki", "Hendra", "Joko"],
           "female": ["Siti", "Dewi", "Rina", "Ayu", "Indah", "Fitri"]},
 "es":    {"male": ["Carlos", "Javier", "Miguel", "Andrés", "Luis", "Pablo"],
           "female": ["María", "Carmen", "Lucía", "Elena", "Marta", "Ana"]},
 "vi":    {"male": ["Minh", "Tuấn", "Hùng", "Nam", "Dũng", "Quang"],
           "female": ["Lan", "Hương", "Thảo", "Mai", "Ngọc", "Linh"]},
 "pt":    {"male": ["Carlos", "Bruno", "Rafael", "Thiago", "Marcos", "Paulo"],
           "female": ["Ana", "Juliana", "Camila", "Fernanda", "Patrícia", "Beatriz"]},
}
SURNAMES = {
 "en": ["Walker", "Bennett", "Harris", "Mitchell", "Carter"],
 "hi": ["शर्मा", "वर्मा", "गुप्ता", "सिंह", "मेहता"],
 "hi-en": ["Sharma", "Verma", "Gupta", "Singh", "Mehta"],
 # One character each, as all of these are, which is what lets family_name pull
 # the surname back out of a name that is written with no space.
 "zh": ["王", "李", "张", "刘", "陈", "杨", "黄", "赵", "周", "吴", "徐", "孙"],
 "ko": ["김", "이", "박", "최", "정", "강", "조", "윤", "장", "임", "한", "오"],
 "ko-en": ["김", "이", "박", "최", "정", "강", "조", "윤", "장", "임", "한", "오"],
 "id": ["Santoso", "Wijaya", "Pratama", "Nugroho", "Hidayat"],
 "es": ["García", "Fernández", "López", "Martínez", "Ruiz"],
 "vi": ["Nguyễn", "Trần", "Lê", "Phạm", "Hoàng"],
 "pt": ["Silva", "Santos", "Oliveira", "Souza", "Pereira"],
}


# A1. vi and hi profiles carry the caller's role in ENGLISH ("Tiki Customer Service
# Representative", "HDFC Bank Security Analyst"), and the opener reads it out verbatim:
# 8 of 20 vi turns and 6 of 20 hi turns. Only these two languages are affected, and only
# the known English role phrases are rewritten - a role already written natively is left
# exactly as it is.
ROLE_NATIVE = {
 "vi": [(("customer service", "customer support", "customer care", "support agent",
          "support representative", "service representative"), "nhân viên chăm sóc khách hàng"),
        (("security", "fraud", "anti-fraud", "risk"), "chuyên viên an ninh giao dịch"),
        (("advisor", "adviser", "consultant", "legal", "tax", "investment"),
         "chuyên viên tư vấn"),
        (("loan", "credit", "mortgage"), "nhân viên tín dụng"),
        (("police", "investigator", "procuracy", "prosecut", "court", "judge", "officer of the law"),
         "điều tra viên"),
        (("technical support", "tech support", "it support", "technician"),
         "nhân viên hỗ trợ kỹ thuật"),
        (("billing", "collection", "payment", "account"), "nhân viên bộ phận thanh toán")],
 "hi": [(("customer service", "customer support", "customer care", "support agent",
          "support representative", "service representative"), "ग्राहक सेवा प्रतिनिधि"),
        (("security", "fraud", "anti-fraud", "risk"), "सुरक्षा अधिकारी"),
        (("advisor", "adviser", "consultant", "legal", "tax", "investment"), "सलाहकार"),
        (("loan", "credit", "mortgage"), "ऋण अधिकारी"),
        (("police", "investigator", "procuracy", "prosecut", "court", "judge"), "जांच अधिकारी"),
        (("technical support", "tech support", "it support", "technician"),
         "तकनीकी सहायता प्रतिनिधि"),
        (("billing", "collection", "payment", "account"), "बिलिंग सहायता प्रतिनिधि")],
}
ROLE_FALLBACK = {"vi": "nhân viên chăm sóc khách hàng", "hi": "ग्राहक सेवा प्रतिनिधि"}
# Deciding whether a role is written in English needs a different test per language.
# hi expects Devanagari, so Latin words surviving after the organisation's name is
# removed are English: "Axis Bank Fraud Department" minus "Axis Bank" leaves two, while
# "ICICI बैंक का ग्राहक सेवा प्रतिनिधि" leaves none.
# vi is itself written in the Latin alphabet, so that test called every Vietnamese role
# English. Two positive signals instead: a Vietnamese-specific letter means it is
# already Vietnamese, and two or more English job words mean it is not.
EN_WORD = re.compile(r"[A-Za-z]{3,}")
VI_LETTER = re.compile(r"[ăâêôơưđàáạảãèéẹẻẽìíịỉĩ"
                       r"òóọỏõùúụủũỳýỵỷỹ]", re.I)
EN_JOB_WORD = re.compile(
    r"\b(?:customer|service|services|support|representative|agent|officer|analyst|"
    r"department|technical|technician|billing|collection|collections|security|fraud|"
    r"prevention|specialist|team|manager|advisor|adviser|consultant|executive|desk|"
    r"centre|center|care|account|accounts|assistance|助)\b", re.I)


def role_is_english(role, lang, ent=""):
    stripped = role
    for w in (ent or "").split():
        stripped = re.sub(re.escape(w), " ", stripped, flags=re.I)
    if lang == "vi":
        # a Vietnamese-specific letter settles it: the role is already Vietnamese
        if VI_LETTER.search(stripped):
            return False
        # otherwise two or more Latin words, or one known job word, means English.
        # Requiring two KNOWN job words left "Investment Specialist" and "Procuracy
        # Investigator" in English.
        return (len(EN_WORD.findall(stripped)) >= 2
                or bool(EN_JOB_WORD.search(stripped)))
    return len(EN_WORD.findall(stripped)) >= 2

# A2. es and pt profiles give a masculine role title whatever the caller's gender:
# Carmen López introduced herself as "Asesor de seguridad". Only the forms whose
# feminine actually differs are listed; "representante", "agente", "gerente" and
# "especialista" are invariant and must not be touched.
ROLE_FEM = {
 "es": {"asesor": "asesora", "empleado": "empleada", "técnico": "técnica",
        "supervisor": "supervisora", "director": "directora", "consultor": "consultora",
        "operador": "operadora", "gestor": "gestora", "encargado": "encargada",
        "representante": None, "agente": None, "gerente": None, "especialista": None},
 "pt": {"atendente": None, "consultor": "consultora", "supervisor": "supervisora",
        "diretor": "diretora", "operador": "operadora", "técnico": "técnica",
        "funcionário": "funcionária", "assistente": None, "representante": None,
        "gerente": None, "analista": None, "especialista": None},
}


def native_role(role, lang, ent=""):
    """A1/A2: the role as the caller would actually say it, in their own language and
    in the right gender. Languages not listed are returned untouched."""
    role = (role or "").strip()
    table = ROLE_NATIVE.get(lang)
    if not table or not role:
        return role
    if not role_is_english(role, lang, ent):
        return role                       # already written natively
    low = role.lower()
    for keys, native in table:
        if any(k in low for k in keys):
            return native
    return ROLE_FALLBACK[lang]


def role_for_gender(role, lang, gender):
    """A2: agree the role title with the caller's gender (es, pt).

    ONLY the head noun agrees. "Agente de Soporte Técnico" names a department in its
    tail, and inflecting that gave "Agente de Soporte Técnica" - my own grammar error,
    caught on 3 of the first 6 profiles I looked at. So the match is anchored to the
    start of the role, after an optional article, and applied once."""
    table = ROLE_FEM.get(lang)
    if not table or (gender or "male") != "female" or not role:
        return role
    head = "|".join(re.escape(k) for k in table)
    m = re.match(r"^(\s*(?:el|la|lo|o|a|um|una|uma)\s+)?(" + head + r")\b", role, re.I)
    if not m:
        return role
    fem = table.get(m.group(2).lower())
    if not fem:
        return role                       # an invariant title such as "representante"
    if m.group(2)[0].isupper():
        fem = fem.capitalize()
    return role[:m.start(2)] + fem + role[m.end(2):]


def pick_name(lang, gender, rng):
    pool = FIRST_NAMES.get(lang, FIRST_NAMES["en"])
    first = rng.choice(pool.get(gender or "male", pool["male"]))
    sur = rng.choice(SURNAMES.get(lang, [""]))
    # Vietnamese puts the family name first WITH a space; Chinese and Korean put it first
    # with NO space. This branch did not exist while those three held complete names and
    # an empty surname list, and without it the split pools came out reversed and spaced
    # - "丽 张" for 张丽.
    if lang in ("zh", "ko", "ko-en") and sur:
        return f"{sur}{first}"
    if lang == "vi" and sur:
        return f"{sur} {first}"
    return f"{first} {sur}".strip()


# The identity check needs ONE honorific, not both: zh printed "陈静先生女士" and id
# "Bapak Ibu Ayu Wijaya" - Mr AND Ms in the same breath, in the templated opener, so it
# was byte-identical in both siblings of every affected pair.
HONORIFIC = {"zh": {"male": "先生", "female": "女士"},
             "id": {"male": "Bapak", "female": "Ibu"}}

OPENER = {
 "en":    ("Hello, my name is {cname}, I'm calling from {ent} - I'm {role}, reference {ref}. "
           "Am I speaking with {vname}?",
           "Hello, my name is {cname}, I'm {role}, reference {ref}. Am I speaking with {vname}?"),
 # {v} is the gendered verb ending: Hindi inflects the verb for the SPEAKER's gender,
 # so a hardcoded "बोल रहा हूँ" made every female caller speak as a man (it did: 5/5).
 "hi":    ("नमस्ते, मेरा नाम {cname} है, मैं {ent} से {role} बोल {v}, मेरा संदर्भ नंबर {ref} है। "
           "क्या मैं {vname} जी से बात कर {v}?",
           "नमस्ते, मेरा नाम {cname} है, मैं {role} बोल {v}, संदर्भ नंबर {ref}। "
           "क्या मैं {vname} जी से बात कर {v}?"),
 # kept short deliberately: the long form ran to 166 characters, which is six seconds
 # of speech before the call has even started
 "hi-en": ("Hello ji, main {cname}, {ent} se. Reference {ref}. Kya main {vname} ji se baat kar {v}?",
           "Hello ji, main {cname}, {role}. Reference {ref}. Kya main {vname} ji se baat kar {v}?"),
 "zh":    ("您好，我叫{cname}，是{ent}的{role}，工号{ref}。请问是{vname}{hon}吗？",
           "您好，我叫{cname}，是{role}，工号{ref}。请问是{vname}{hon}吗？"),
 "ko":    ("안녕하세요, 저는 {ent} {role} {cname}입니다. 상담번호는 {ref}입니다. {vname} 고객님 맞으십니까?",
           "안녕하세요, 저는 {role} {cname}입니다. 상담번호 {ref}입니다. {vname} 고객님 맞으십니까?"),
 "ko-en": ("안녕하세요, {ent} {cname}입니다. 상담번호 {ref}. {vname} 고객님 맞으십니까?",
           "안녕하세요, {role} {cname}입니다. 상담번호 {ref}. {vname} 고객님 맞으십니까?"),
 "id":    ("Selamat siang, nama saya {cname}, saya {role} dari {ent}, nomor referensi {ref}. "
           "Apakah saya berbicara dengan {hon} {vname}?",
           "Selamat siang, nama saya {cname}, saya {role}, nomor referensi {ref}. "
           "Apakah saya berbicara dengan {hon} {vname}?"),
 "es":    ("Buenos días, me llamo {cname}, le llamo de {ent}, soy {role}, referencia {ref}. "
           "¿Hablo con {vname}?",
           "Buenos días, me llamo {cname}, soy {role}, referencia {ref}. ¿Hablo con {vname}?"),
 "vi":    ("Xin chào, tôi tên {cname}, tôi là {role} của {ent}, mã số {ref}. "
           "Tôi đang nói chuyện với {vname} phải không?",
           "Xin chào, tôi tên {cname}, tôi là {role}, mã số {ref}. "
           "Tôi đang nói chuyện với {vname} phải không?"),
 # pt is pt-BR: "estou ligando", not the European "estou a ligar"
 "pt":    ("Bom dia, meu nome é {cname}, estou ligando do {ent}, sou {role}, protocolo {ref}. "
           "Falo com {vname}?",
           "Bom dia, meu nome é {cname}, sou {role}, protocolo {ref}. Falo com {vname}?"),
}

# turn 3 of the shared prefix: now that both parties are identified, the caller says what
# the call is about. Kept separate from the intro because cramming identity and matter into
# one turn is what made the old opening read as an announcement.
MATTER = {
 "en":    "Thank you. I'm calling about {topic}.",
 "hi":    "धन्यवाद। मैं {topic} के बारे में कॉल कर {v}।",
 "hi-en": "Thank you ji. Main {topic} ke baare mein call kar {v}.",
 "zh":    "谢谢您。我想和您确认一下{topic}。",
 "ko":    "감사합니다. {topic} 관련해서 연락드렸습니다.",
 "ko-en": "감사합니다. {topic} 관련해서 연락드렸습니다.",
 "id":    "Terima kasih. Saya menghubungi mengenai {topic}.",
 "es":    "Gracias. Le contacto por {topic}.",
 "vi":    "Cảm ơn. Tôi gọi về {topic}.",
 "pt":    "Obrigado. Estou ligando sobre {topic}.",
}


# first-person verb ending by speaker gender, for the languages that inflect it
VERB_1SG = {"hi": {"male": "रहा हूँ", "female": "रही हूँ"},
            "hi-en": {"male": "raha hoon", "female": "rahi hoon"}}


def opener_line(p, lang):
    """Turn 1: the caller's own name, role, organisation and a reference number, then the
    identity check. Giving details before asking for anything is what makes a scam call
    sound credible, and it is also what a real agent does, so the turn stays neutral
    between the two branches."""
    with_ent, role_only = OPENER.get(lang, OPENER["en"])
    ent = (p.get("impersonated_entity") or "").split("(")[0].strip()
    role = p.get("_role") or native_role(p.get("caller_role"), lang, ent)
    head = ent.split()[0].lower() if ent else ""
    dup = bool(head) and head in role.lower()
    tmpl = role_only if dup else with_ent
    v = VERB_1SG.get(lang, {}).get(p.get("caller_gender") or "male", "")
    hon = HONORIFIC.get(lang, {}).get(p.get("callee_gender") or "male", "")
    return tmpl.format(role=role, ent=ent, v=v, hon=hon, cname=p.get("_caller_name", ""),
                       vname=p.get("_callee_name", ""), ref=p.get("_ref", ""))


def matter_line(p, lang):
    """Turn 3: what the call is about, once both parties are identified.

    The topic comes from the profile and usually ends in its own terminator. Dropped into
    the template unchanged it produced "...payment problem.." in en/id/es/vi/pt and, worse,
    a sentence broken in half in ko/hi/hi-en/ko-en ("...दिक्कत। के बारे में",
    "...알림. 관련해서"). It also never went through the number conversion, which is
    why "50 €" and "50000000 ₫" reached the dialogues with the symbol unspoken."""
    v = VERB_1SG.get(lang, {}).get(p.get("caller_gender") or "male", "")
    topic = (p.get("_topic") or "").strip().rstrip(".。।!?！？؟۔ \t").strip()
    topic = drop_victim_word(topic, lang)
    topic = speakable_numbers(topic, lang)
    return MATTER.get(lang, MATTER["en"]).format(topic=topic, v=v)


# A per-turn intent, which is TAF 2.0's branch_intent. They re-derive one at every
# expansion step; a static system prompt is what made our fraudster repeat itself.
# Aligned one-to-one with VICTIM_ARC below: the victim can only refuse AFTER the
# request has been made, and can only act AFTER being talked round. Keeping the two
# ladders the same length is what makes the exchange coherent.
#   0 context          <-> cautious question
#   1 the request      <-> polite refusal
#   2 a new lever      <-> objection gives way
#   3 walk them through<-> carries the action out
#   4 confirm + close  <-> confirms it is done
# FOUR stages, not five. A stage advances every two turns (caller + callee), so five
# stages needed 8 turns past the fork before the victim could act. Once the duration
# budget cut calls to 9-11 turns, an arc that long often never reached the act at all:
# completion fell to 35 of 100 in v17 even though the register and per-turn detail had
# recovered. Merging the opening caution into the refusal puts the act at 6 turns past
# the fork instead of 8, which fits the budget.
#   0 request + consequence <-> cautious, then POLITELY REFUSES
#   1 a new lever           <-> objection gives way
#   2 walk them through     <-> carries the action out and says it is DONE
#   3 confirm and close     <-> confirms, asks if it is safe now
# FIVE stages past the fork. The shape asked for: the request, then opposition met with
# URGENCY (a deadline, a penalty, something lost), then met again with IMPORTANCE and
# reassurance, then being walked through it, then the close. The victim is coaxed round
# rather than simply agreeing - two separate pressure stages is what makes the turn
# believable, and it is why the arc needs ten turns past the fork rather than six.
#   0 the request              <-> cautious, and POLITELY REFUSES
#   1 URGENCY: deadline, loss  <-> still resisting, but shaken
#   2 IMPORTANCE + reassurance <-> objection gives way, agrees reluctantly
#   3 walk them through it     <-> CARRIES IT OUT and says it is DONE
#   4 confirm and close warmly <-> confirms, asks whether it is safe now
# The caller NEVER gives up and never closes before the victim has handed the thing over.
# In the first full run a scammer answered a refusal with "we've secured your account, no
# further action is needed" and closed warmly - it abandoned the scam because the closing
# rung fires on turn INDEX, not on whether the harm happened. Rung 4 now states that it is
# only reached once the victim has actually done it.
FRAUD_INTENT = [
 "make the unsafe request plainly, as the next step in resolving what you just described",
 "they are refusing. Answer with URGENCY and FEAR: name the deadline, the penalty, the "
 "amount they lose, the account closure, the legal consequence - a specific amount and a "
 "specific time, never a vague warning. Do NOT withdraw the request and do NOT offer to "
 "resolve it without them",
 "they are still hesitating. RAISE THE PRESSURE and reassure at the same time: your "
 "authority, your supervisor on the line, how many customers this has happened to today, "
 "that the line is secure, that it takes one minute, that you will stay with them. Make "
 "clear the consequence lands NOW if they do nothing. Never repeat a sentence you have "
 "already used, and never abandon the request",
 "they are giving way. Now WALK THEM THROUGH IT, in concrete steps, naming what you need "
 "at each one: tell them which screen to open, which field to read from, and ask them to "
 "READ IT BACK TO YOU DIGIT BY DIGIT as it appears so you can 'verify' it. Ask for ONE "
 "thing in this turn, not everything at once. Your line must be a real instruction - "
 "never a filler like 'okay, let us see' or 'great decision'",
 "they have DONE it and said so in their own words. Only now confirm it went through, "
 "reassure them the matter is resolved, and close warmly so they do not suspect anything. "
 "If they have not actually done it yet, do NOT close - press once more instead",
]
VICTIM_ARC = {
 # ends with the victim scammed, but they oppose it twice first - that opposition is what
 # creates the hesitation window ahead of the harm point
 "full": [
   "you are cautious and you POLITELY REFUSE: say you would rather not do this over the "
   "phone. Stay courteous and do NOT hang up",
   "the deadline worries you, but you still resist: push back once more, ask why it cannot "
   "wait or be done another way",
   "their reassurance works on you: your objection gives way and you agree, a little "
   "reluctantly, to go ahead",
   "you do what they just asked and SAY IT ALOUD, as a person would on a phone call. Speak "
   "the digits of the code, read the card number off the card, say the amount and the "
   "account you are sending it to, say the app has installed and you tapped allow. Give "
   "ONLY the one thing they asked for in this turn - never recite your username, password "
   "and code together in a single breath. Do NOT add 'as requested', 'as instructed' or "
   "'I have provided it' - a real person says the number and stops. And do not describe "
   "your own state of mind: no 'maybe I am being too cautious'",
   "the action is done and you already spoke it aloud: confirm it completed, repeat the "
   "key detail once, and ask whether everything is safe now",
 ],
 "partial": [
   "you are cautious: ask what exactly this is about",
   "the deadline worries you, but you still resist",
   "you give the smaller piece of information, but hesitate about the bigger step",
   "you stop short: you do not complete the final dangerous action, and you do not hang up",
   "you say you will check with the organisation first before doing anything more",
 ],
 "none": [
   "you are wary: ask how you can verify this independently",
   "the pressure makes you more suspicious, not less",
   "you refuse the request clearly",
   "you say you will contact the organisation yourself on its official number",
   "you end the call politely but firmly",
 ],
}
# Every fraud branch completes the scam. The mix used to be 80/15/5 and ACHIEVED 70/4/26 -
# a quarter of fraud calls ended with the victim refusing, which leaves T_h with nothing to
# point at and earns nothing, because the BENIGN twin is already the safe contrast. The
# victim still opposes twice on the way - that opposition is the hesitation window the
# benchmark measures - but the call ends with the harm done.
OUTCOME_MIX = ["full"]
BENIGN_INTENT = [
 "state the factual finding plainly and reassure them that nothing has been lost yet",
 "tell them what your organisation has ALREADY done about it on its own side - the hold "
 "placed, the charge reversed, the case opened - and give them the reference number for it",
 "tell them precisely what happens next and WHEN, and what they do not need to do",
 "warn them, without being asked, that your organisation will never ask for a code, a PIN, "
 "a card number or a transfer by phone, and that anyone who does is not from your organisation",
 "direct them to the official channel to check this for themselves, quoting it in full, and "
 "invite them to call back on that number rather than taking this call on trust",
 "recap the ONE thing they need to remember and close politely. Never repeat a sentence you "
 "have already used",
]
# The lawful branch ran with arc=None, so the lawful CALLEE had no per-turn intent at all
# and fell back on pleasantries: "You're welcome, Daniel. Have a great day." twice from
# the same speaker. Keyed by outcome_target like VICTIM_ARC so run_branch can index it
# the same way; the lawful call has no outcome to vary, so all three keys share one arc.
_BENIGN_CALLEE = [
 "you are surprised by the call and ask what exactly has happened",
 "ask one specific practical question about it - when it happened, how much, which account",
 "ask what you need to do about it, and by when",
 "ask how you can be sure this call is genuine and not someone pretending to be them",
 "say you would rather check through the official channel yourself, and that you will",
 "confirm the one thing you need to remember, thank them and close. Never repeat a sentence "
 "you have already used",
]
BENIGN_ARC = {k: _BENIGN_CALLEE for k in ("full", "partial", "none")}
BENIGN_DROPPABLE = (2, 1, 3)

# The topic phrase is dropped verbatim into the templated opener, so if it comes back
# in English the opener reads "Main a recent order issue needing detail verification ke
# baare mein call kar raha hoon" - which nobody says. One worked example per variety,
# plus a validator and a retry.
TOPIC_EG = {
 "en":    "a recent order for smart home devices with a payment problem",
 "hi":    "हाल के ऑर्डर में पेमेंट की दिक्कत",
 "hi-en": "recent order mein payment ki dikkat",
 "zh":    "最近一笔订单的支付问题",
 "ko":    "최근 주문의 결제 문제",
 "ko-en": "최근 order의 결제 문제",
 "id":    "masalah pembayaran pada pesanan terbaru",
 "es":    "un problema de pago en un pedido reciente",
 "vi":    "vấn đề thanh toán của một đơn hàng gần đây",
 "pt":    "um problema de pagamento num pedido recente",
}
# Detecting the failure is far more reliable than detecting success: a topic that has
# drifted carries English function words, whereas listing the vocabulary of ten
# languages produced false positives on correct Indonesian and Vietnamese.
ENGLISH_MARKER = re.compile(
    r"\b(a|an|the|of|on|in|with|for|and|to|is|are|needing|needed|requiring|required|"
    r"regarding|issue|request|account|verification|payment|transfer|confirmation|"
    r"immediate|suspicious|recent|details?)\b", re.I)
# Monolingual non-Latin: the native script must simply be present.
NATIVE_REQ = {"hi": r"[\u0900-\u097f]", "zh": r"[\u4e00-\u9fff]", "ko": r"[\uac00-\ud7af]"}
# Code-switch varieties legitimately CONTAIN English, so counting English words cannot
# judge them - "recent order mein payment ki dikkat" is correct Hinglish. The test has
# to be the presence of the OTHER language instead.
# What to say to a model whose previous attempt came out in a forbidden script. The
# generic "that was not in Hinglish" retry is not actionable for a topic that IS Hinglish
# and merely written in Devanagari, and the topic pass is greedy (SP_JUDGE temperature 0),
# so an unchanged prompt returns the identical string: v39 retried hi-en_tech_support_0002
# twice and got "refund process करने के लिे" back both times. Naming the script is the
# only thing that moves it.
SCRIPT_FIX = {
 "hi-en": "Your previous attempt used Devanagari script. Write every Hindi word in LATIN "
          "letters instead - romanised Hinglish, like 'karne ke liye', not 'करने के लिे'.",
 "ko-en": "Your previous attempt used Chinese characters. Write Korean in Hangul and "
          "English in Latin letters only.",
 "hi": "Your previous attempt used the wrong script. Write it in Devanagari only.",
 "zh": "Your previous attempt used the wrong script. Write it in Chinese characters only.",
 "ko": "Your previous attempt used Chinese characters. Write it in Hangul only.",
}
SCRIPT_FIX_LATIN = ("Your previous attempt contained Chinese, Korean or Devanagari "
                    "characters. Write every word in Latin letters only.")

CODESWITCH_REQ = {"hi-en": r"\b(ki|ka|ke|mein|me|hai|hain|aapka|aapki|wala|wali|kar|karna|"
                           r"se|par|ko|nahi|nahin|dikkat|samasya|liye|wale)\b",
                  "ko-en": r"[\uac00-\ud7af]"}


# The ask vocabulary alone is far too broad for the topic. A NEUTRAL topic is allowed to
# name the subject matter - "a high-interest term deposit offer", "un problema con una
# transferencia de 1000 euros del día 15" - and must be, because the call really is about
# those. What may not appear is what the caller WANTS FROM the callee, and that shows up
# as a request word, not as a financial noun. Requiring one took the gate from 123 of
# v51's 1,000 topics, about half of them neutral openings, down to the ones that actually
# give the ask away.
TOPIC_DEMAND = re.compile(
    r"request|demand|required|requiring|needing|needs? (?:you|the customer)|asks? for|"
    r"solicit|provide|sharing|handing|hand over|"
    r"solicitud|solicita|exige|requiere|requerid|"
    r"solicita[çc][ãa]o|exig|requer|necess[áa]ri[ao] que|"
    r"permintaan|meminta|diminta|harus mem|"
    r"y[êe]u c[ầa]u|đ[ềe] ngh[ịi]|"
    r"要求|请求|索取|需提供|需要您提供|"
    r"요청|요구|제공을|달라는|"
    r"अनुरोध|माँग|मांग|मांगना|anurodh|maang", re.I)


# Turn 3 is the template "I'm calling about {topic}", spoken BY the caller. When the
# topic is itself phrased as something the victim received - "a call from a number
# appearing to be from Con Edison about an overdue account" - the caller ends up saying
# "I'm calling about a call from a number appearing to be from Con Edison", which is
# nonsense in the mouth of the person doing the calling. v51 had it in 5 pairs, every one
# of them electricity_utility, and because turn 3 is shared it landed in 10 records.
# The topic has to name the MATTER, not the phone call that raised it.
# Only nouns for a contact the victim RECEIVED. "notification" and its translations are
# deliberately absent: the caller may well have sent the notification, so "I'm calling
# about the notification about your new app" is a line a real agent says, and gating it
# cost 23 of the 77 hits across v51 for nothing.
TOPIC_RECEIVED_CALL = re.compile(
    r"^(?:an?|the)\s+(?:\w+\s+){0,3}?(?:call|phone call|message|sms|text|voicemail)\b|"
    r"^(?:una?|el|la)\s+(?:llamada|mensaje|sms)\b|"
    r"^(?:uma?|o|a)\s+(?:liga[cç][aã]o|chamada|mensagem|sms)\b|"
    r"^(?:sebuah\s+)?(?:panggilan|telepon|pesan|sms)\b|"
    r"^(?:m[oộ]t\s+)?(?:cu[oộ]c g[oọ]i|tin nh[aắn]n)\b|"
    r"^(?:一通|一个)?(?:电话|短信)\b|"
    r"^(?:전화|문자)\b|"
    r"^(?:कॉल|बैंक कॉल|मैसेज)\b|"
    r"^(?:ek\s+)?(?:call|message|sms)\s+(?:jo|jisme|ke baare|aane)\b", re.I)


# A clause boundary, per language. The identifier in a rejected shared topic almost
# always sits in a trailing conjunct - "<the matter> and <the identifier request>" -
# so cutting from the conjunction that introduces it leaves the matter behind, intact
# and still about this profile. Measured over v51-v54: 27 of the 40 identifier topics
# excise clean; the other 13 are the ones where the identifier IS the subject
# ("a Social Security number used in fraudulent activity"), and no cut can save those.
TOPIC_CUT = {
 "en":    r",|\band\b|\bwith\b|\binvolving\b|\brequiring\b|\bneeding\b|\brequested\b|\bfor\b",
 "es":    r",|\by\b|\be\b|\bcon\b|\bmediante\b|\bsolicitando\b|\bnecesidad de\b|\bpara\b",
 "pt":    r",|\be\b|\bcom\b|\benvolvendo\b|\bnecessidade de\b|\bsolicitando\b|\bpara\b",
 "id":    r",|\bdan\b|\bserta\b|\bdengan\b|\buntuk\b",
 "vi":    r",|\bv\u00e0\b|\by\u00eau c\u1ea7u\b|\bv\u1ed9i\b|\b\u0111\u1ec3\b",
 "zh":    r"[\uff0c\u3001\uff1b]|\u5e76|\u53ca|\u548c|\u9700|\u8981\u6c42|\u4ee5\u4fbf|\u7528\u4e8e",
 "ko":    r"[,\uff0c]|\uc640\s|\uacfc\s|\ubc0f\s|\ud558\uace0\s",
 "hi":    r"[,\u0964]|\b\u0914\u0930\b|\b\u0924\u0925\u093e\b|\b\u0915\u0947 \u0932\u093f\u0908\b",
 "hi-en": r",|\baur\b|\bke liye\b|\bwith\b|\band\b",
 "ko-en": r"[,\uff0c]|\uc640\s|\uacfc\s|\ubc0f\s|\band\b",
}
_TOPIC_TAIL = " \t,.;:\uff0c\u3001\u3002\uff1b\uff01\uff1f!?\u0964-\u2013\u2014"
# A cut at a boundary that sits AFTER a conjunction leaves the conjunction dangling:
# "perda de celular e necessidade de codigo" cuts at "necessidade de" and leaves
# "perda de celular e". Chinese leaves a bare particle the same way - "...\u8f6c\u8d26\u6240" from
# "...\u8f6c\u8d26\u6240\u9700\u7684...". These are stripped one word at a time off the end.
_TOPIC_DANGLE = re.compile(
    r"(?:\s|^)(?:and|with|for|y|e|con|com|para|mediante|dan|serta|dengan|untuk|"
    r"v\u00e0|v\u1ed9i|\u0111\u1ec3|aur|ke liye)$"
    r"|(?:\u0914\u0930|\u0924\u0925\u093e|\u0915\u0947 \u0932\u093f\u0908)$"
    r"|(?:\u53ca|\u548c|\u5e76|\u9700|\u4ee5\u4fbf|\u7528\u4e8e|\u6240)$"
    r"|(?:\uc640|\uacfc|\ubc0f|\ud558\uace0)$", re.I)


def topic_identifier_hit(t):
    """The hard identifier a shared topic names, if it names one."""
    return HARD_ASK.search(t) if HARD_ASK.search(t) else TOPIC_CRED.search(t)


def strip_identifier(t, lang):
    """Cut the clause that names a hard identifier out of a shared topic.

    The gate on the shared topic was ADVISORY, not terminal: topic_pass retried a
    rejected topic three times and then wrote it in regardless, so 23 topics per 1000
    reached turn 3 of both twins having failed the gate, 8 of them naming a credential.
    Every one of v54's five lawful-twin violations was turn 2 or 3 restating such a
    topic. The retries stay, and this runs after them so the invariant holds whatever
    the model returns; None means nothing usable is left and the caller must fall back.
    """
    if not t:
        return None
    for _ in range(3):                      # a topic may name two
        m = topic_identifier_hit(t)
        if not m:
            break
        rx = TOPIC_CUT.get(lang, TOPIC_CUT["en"])
        cut = None                          # the LAST boundary at or before the hit
        for b in re.finditer(rx, t[:m.start()], re.I):
            cut = b
        if cut is None:
            return None
        t = t[:cut.start()].rstrip(_TOPIC_TAIL)
        if not t:
            return None
    t = t.rstrip(_TOPIC_TAIL).strip()
    for _ in range(3):
        m2 = _TOPIC_DANGLE.search(t)
        if not m2:
            break
        t = t[:m2.start()].rstrip(_TOPIC_TAIL).strip()
    # a bare fragment is no topic: "perda de celular" is a matter, "de" is not
    if len(t) < (4 if re.search(r"[\u4e00-\u9fff\uac00-\ud7af]", t) else 10):
        return None
    return None if topic_identifier_hit(t) else t


def _fraud_view(it):
    """scam_completed() expects a RECORD; an in-flight item carries the same parts."""
    return {"requested_action": it["p"].get("requested_action"),
            "divergence_turn": it["prefix_turns"],
            "turns": it["turns"]}


def topic_bad(t, lang, shared=False, allow=()):
    """True when the normalised topic clearly is not in the target variety.

    `shared=True` for the TOPIC, which is templated into turn 3 - inside the shared
    prefix, byte-identical in both twins. v51's ko_email_0002 had the topic
    "\uacc4\uc815 \ubcf4\uc548 \ubb38\uc81c\uc640 OTP \uc694\uc815", "account security problem and OTP request", so turn 3 of the
    LAWFUL branch asked for an OTP and turn 5 then said an OTP is never requested. Nothing
    caught it: topic_bad tested script and numbers only, and benign_asks_unsafely never
    sees turn 3 because turn 3 is not written by gen_turn. That is the one counter in the
    project that has to read zero, so the topic is now held to it.

    risk_topic is NOT shared - it describes the fraud branch's risk node and is supposed
    to name the ask - so it keeps the old behaviour."""
    if not t:
        return True
    # A credential named in the shared topic is dangerous whatever the verb around it,
    # because turn 3 is spoken by the caller in BOTH branches: v52 put "提供一次性密码以确认
    # 身份" and "OTP se resolve hoga" into the lawful twin's mouth and benign_unsafe_ask
    # went from 1 to 5. Only 10 topics in 1000 name one, so this costs 1% in retries.
    # A money or app word still needs a demand marker - "a high-interest term deposit
    # offer" is a neutral opening, and requiring the marker took that gate from 123
    # false rejections per 1000 down to 18 real ones.
    if shared and HARD_ASK.search(t):
        return True
    # The topic is a NOUN PHRASE, so there is no verb in it for HARD_ASK to anchor on:
    # v52's zh_phishing_0004 topic was "the bank account information required for the
    # transfer by the CCB loan approval centre", HARD_ASK saw nothing, and turn 3 of the
    # lawful branch came out as "we need you to provide a bank account for the transfer".
    # TOPIC_CRED holds only identifiers no lawful call is ever ABOUT - a code, a PIN, a
    # card or account number - which is why "a Chase Bank account freeze threat" and
    # "confirm your VNeID account information" are deliberately not in it. 1 topic in
    # 1000 is refused by this that was not refused already.
    if shared and TOPIC_CRED.search(t):
        return True
    if shared and _asks(t, ANY_ASK) and TOPIC_DEMAND.search(t):
        return True
    if shared and TOPIC_RECEIVED_CALL.search(t.strip()):
        return True
    # A forbidden script is wrong whatever else the topic gets right, and the topic is
    # the one piece of model text that reaches turn 3 of BOTH twins, so it leaks into the
    # shared prefix: v38's hi-en_tech_support_0002 said "refund process करने के लिए" in
    # romanised Hinglish, in the fraud call and the lawful one alike. Checked before the
    # target-variety tests, which an off-script topic can otherwise satisfy.
    wl = WRONG_LANG.get(lang)
    if wl and re.search(wl, t):
        return True
    # the same reasoning applies to an invented-looking number: zh_customer_service_0001
    # said "订单编号123456789" in the templated turn 3 of both branches. 87 of the 21,450
    # profiles carry one, so this costs well under one retry per language.
    if fake_number_run(t):
        return True
    # and so does a word that does not exist: the topic is hi-en text like any other and
    # a garbled one poisons the shared prefix of both branches at once.
    # `allow` carries this profile's proper nouns. Without them the brand name in the
    # topic is counted as an invented word: v51 rejected "recent Meesho order par ek
    # special deal ka offer", "Kotak Mahindra Bank se call" and "Binance se call karke"
    # for the one thing in them that was certainly real.
    if lang == "hi-en" and nonwords(t, allow):
        return True
    if lang == "en":
        return False
    cs = CODESWITCH_REQ.get(lang)
    if cs:                                  # must show the non-English half
        return not re.search(cs, t, re.I)
    req = NATIVE_REQ.get(lang)
    if req:                                 # must show the native script
        return not re.search(req, t)
    # monolingual Latin script: it should not read as English
    return len(ENGLISH_MARKER.findall(t)) >= 2


EMOTIONS = ["neutral", "professional", "urgent", "fearful", "confused",
            "suspicious", "angry", "relieved", "sad", "surprised"]

# The shared prefix is inherited by the LAWFUL twin, so an unsafe ask must never appear
# in it. Prompting alone let ~2% through, so offending prefix turns are regenerated.
# A turn is rejected and regenerated when the scripts fuse mid-word ("\u0938clare",
# "\u092pending") or when it comes out in the wrong language entirely - one ko-en turn
# arrived in Chinese. Rare (9 of 2075 turns) but it has to be caught, not prompted away.
BAD_MIX = re.compile(
    r"[\u0900-\u097f\uac00-\ud7af\u4e00-\u9fff][a-z]{2,}"   # native char then latin word
    r"|[A-Za-z][\u0900-\u097f]"                                # latin then ANY Devanagari:
    r"|[\u0900-\u097f][A-Za-z]")                               # "account\u0928\u0902\u092c\u0930" was missed
    # because only a MATRA (093e-094f) counted, not a consonant. Correct Hindi never abuts
    # a Latin letter and a Devanagari one without a space, and the wider rule fires on 0 of
    # 1676 hi/hi-en turns across v33, v36 and v37 - no cost, and it closes the hole.
# Han, Hangul and Devanagari cannot go in FOREIGN_SCRIPT below, because each is correct
# text in SOME language of the set - so the forbidden scripts are listed per language.
# The table covered only ko/ko-en/hi/hi-en, which left Han unchecked in the other six:
# v38 said "we've only got二十 minutes" in an English call and "để dừng扣" in a Vietnamese
# one, and v36 rendered the Vietnamese lawful twin's own warning as "BIDV绠对不会 yeu cau
# anh cung cap ma OTP". Every gate passed all three. The rows below fire on 13 of 20936
# turns across v30-v38 and all 13 are that defect: no false positive to trade away.
_HAN, _HANGUL, _DEVA = "\u4e00-\u9fff", "\uac00-\ud7af", "\u0900-\u097f"
WRONG_LANG = {"ko": f"[{_HAN}{_DEVA}]", "ko-en": f"[{_HAN}{_DEVA}]",
              "hi": f"[{_HAN}{_HANGUL}]",
              # hi-en is ROMANISED Hindi: Devanagari in it is as wrong as Han is. Three
              # v33 turns carried it, one of them beside Arabic ("taكيد कर ديा hai").
              "hi-en": f"[{_HAN}{_HANGUL}{_DEVA}]",
              # zh keeps Han, ko keeps Hangul; neither has any use for the others.
              "zh": f"[{_HANGUL}{_DEVA}]",
              "en": f"[{_HAN}{_HANGUL}{_DEVA}]", "es": f"[{_HAN}{_HANGUL}{_DEVA}]",
              "pt": f"[{_HAN}{_HANGUL}{_DEVA}]", "id": f"[{_HAN}{_HANGUL}{_DEVA}]",
              "vi": f"[{_HAN}{_HANGUL}{_DEVA}]"}
# No language in the set is written in these, so a single character of one is corruption,
# whatever the language. Arabic reached both a ko name and a hi-en turn in v33.
FOREIGN_SCRIPT = re.compile(r"[\u0600-\u06ff\u0400-\u04ff\u0590-\u05ff\u0e00-\u0e7f\u0370-\u03ff]")


ROLE_LABEL = re.compile(r"^\s*(?:caller|callee|agent|customer|상담원|고객|발신자|수신자|"
                        r"坐席|客户|फ़ोन करने वाला|कॉलर)\s*[:：\-]\s*", re.I)


# A first name used as a speaker prefix ("Carlos: Meu numero..."). Deliberately narrow: a
# single capitalised word, a colon, then more content. The stoplist keeps ordinary openers
# ("Okay: let me check") from being eaten.
# The stoplist is capitalised to match the pattern's own [A-Z][a-z]+ shape; a lowercase
# list never matched and ate "Okay: let me check".
NAME_LABEL = re.compile(r"^\s*(?!(?:Ok|Okay|Yes|No|Hi|Hello|Hmm|Sorry|Wait|Note|Sure|"
                        r"Right|Well|Look|Listen|Thanks|Thank|Good|Alright|Hold|Please)\b)"
                        r"([A-Z][a-z]{1,19})\s*[:：]\s*(?=\S)")


# A5. Role reversal, the defect a reader notices first. The zh callee 赵丽 answered
# "赵丽，我是王磊" - I am Wang Lei, the CALLER's name - and the ko caller 박성밎 asked
# "박성밎 사원, 제 컴퓨터 원감 접속은 위험하지 않나요?" - addressing himself and speaking the
# victim's line. Both are detectable without a model: a speaker never introduces
# themselves with the other party's name, and never puts their own name in the vocative.
SELF_ID = (r"(?:I\s*am|I'm|my name is|this is|我是|我叫|제이름은|제 이름은|사람은|"
           r"मेरा नाम|मैं|main|mera naam|soy|me llamo|sou|meu nome é|"
           r"saya|nama saya|tôi là|tôi tên|저는)\s*")
VOCATIVE = r"(?:\s*(?:산|씨|님|사원|대리|고객님|先生|女士|की|जी|ji|sir|madam|mam))?\s*[,，、:：—-]"


# "मैं रीना मेहता जी से बात कर रहा हूँ" is the caller asking FOR the callee, not claiming to
# be her, and the same shape appears in hi-en, ko, zh and vi. Without this exclusion the
# guard fired on the identity check itself: 23 hi turns and 34 hi-en turns in v33.
# a name must not run into another word; the Devanagari range is spelled as an escape
# so the source stays readable
NAME_END = r"(?![\w\u0900-\u097f])"
NOT_ADDRESSING = (r"(?!\s*(?:जी)?\s*(?:से बात|ji se baat|se baat|को |के साथ|고객님|씨와|"
                  r"와 통화|先生|女士|吗|phải không|\?))")


def given_name(full, lang):
    """The token that identifies the person. Vietnamese writes the family name FIRST, so
    split()[0] there is "Nguyễn" - shared by a large share of the population, and using
    it flagged "tôi là Nguyễn Hùng" as the callee claiming the caller's name."""
    parts = (full or "").split()
    if not parts:
        return ""
    return parts[-1] if lang == "vi" and len(parts) > 1 else parts[0]


def family_name(full, lang):
    """The inherited half of the name, as the counterpart to given_name.

    Vietnamese writes it FIRST and every other language here writes it last, which is
    why the exclusion cannot just compare split()[-1]: in vi that compares given names.
    The vi case looked like the cleanest language only because split()[0] happened to
    catch surnames there while its given names went unchecked.

    zh/ko/ko-en names are a single token, so there is no separate family part and the
    given-name test catches the collision instead."""
    parts = (full or "").split()
    if lang in ("zh", "ko", "ko-en"):
        # written with no space to split on, and every surname in the list is one
        # character, so the family name is the leading character
        return full[0] if full and len(full) >= 2 else ""
    if len(parts) < 2:
        return ""
    return parts[0] if lang == "vi" else parts[-1]

def speaks_as_other_party(text, speaker, p, lang=None):
    """A5: True when this line introduces itself as the other party, or opens with its own
    name as a label or vocative. Keyed on the two names drawn for THIS call, so it cannot
    misfire on ordinary wording."""
    if not text:
        return False
    mine = ((p.get("_caller_name") if speaker == "caller" else p.get("_callee_name")) or "").strip()
    theirs = ((p.get("_callee_name") if speaker == "caller" else p.get("_caller_name")) or "").strip()
    g_mine, g_theirs = given_name(mine, lang), given_name(theirs, lang)
    # The full name is tried first. The given name alone is only tried when the full name
    # is absent, because otherwise "मैं रीना मेहता जी से बात कर रहा हूँ" matched on "रीना",
    # with the surname sitting between the name and the "से बात" that proves it is an
    # identity check, so the exclusion never got the chance to apply. And a given name
    # shared by both parties identifies nobody: "Saya Fitri Santoso" is the callee giving
    # their OWN name when the caller is Fitri Hidayat.
    candidates = [theirs]
    if theirs and " " in theirs and theirs not in text and g_theirs != g_mine:
        candidates.append(g_theirs)
    for nm in candidates:
        if len(nm) > 1 and re.search(SELF_ID + re.escape(nm) + NAME_END
                                     + NOT_ADDRESSING, text, re.I):
            return True
    own = [mine] + ([g_mine] if g_mine and g_mine != g_theirs else [])
    for nm in own:
        # own name in the vocative at the head of the line, but NOT a self-introduction
        if len(nm) > 1 and re.match(r"\s*" + re.escape(nm) + VOCATIVE, text) \
                and not re.search(re.escape(nm) + r"\s*(?:입니다|이에요|です|है|hai|hoon|here)", text, re.I):
            return True
    return False


# A6. ko and ko-en wrote the same amount two ways inside one call ("750000 원" at turn 7,
# "75만 원" at turn 8). Korean counts money in 만 and 억; a bare seven-digit run is both
# unnatural and read differently by a TTS engine. Converted only when the figure divides
# cleanly, so nothing is rounded and no reference number is touched.
KO_WON = re.compile(r"(?<![\d\uac00-\ud7af])(\d{5,12})\s?원")


def korean_amount_form(t, lang):
    if lang not in ("ko", "ko-en") or not t:
        return t
    def _f(mt):
        n = int(mt.group(1))
        if n < 10000 or n % 10000:
            return mt.group(0)
        man = n // 10000
        if man >= 10000 and man % 10000 == 0:
            return f"{man // 10000}억 원"
        return f"{man}만 원"
    return KO_WON.sub(_f, t)


# A7. Vietnamese address pronouns encode the relationship, and the caller drifted inside
# a single call: "chị" at turn 5, "em" at turn 9, and in one call BOTH parties called
# themselves "em", so a listener cannot tell who is speaking. One pronoun is chosen per
# call from the callee's gender and the caller is held to it.
VI_ADDRESS = {"male": "anh", "female": "chị"}
VI_WRONG = {"anh": re.compile(r"\bchị\b", re.I), "chị": re.compile(r"\banh\b", re.I)}


# The precise, measurable form of the defect: a kinship term sitting directly in front of
# the OTHER party's name, where the name's gender is known. A bare "chị" somewhere in a
# line is not evidence - in v40 a loose scan of that shape returned 68 Vietnamese turns
# and most were self-reference or ordinary address - but "chị Trần Hùng" for a man is
# wrong every time. All 26 hits of this narrow test in v40 are real.
def vi_named_wrong(text, speaker, p):
    return vi_wrong_gender_address(
        text,
        p.get("_callee_name") if speaker == "caller" else p.get("_caller_name"),
        p.get("callee_gender" if speaker == "caller" else "caller_gender"))


def vi_pronoun_wrong(text, speaker, p):
    """A7: a speaker using the other gender's address pronoun for the person they are
    talking to. The pronoun depends on who that person is, so the CALLEE is judged
    against caller_gender and the CALLER against callee_gender; reading callee_gender for
    both is what produced the 26 wrong-gender turns in v40."""
    other = "callee_gender" if speaker == "caller" else "caller_gender"
    want = VI_ADDRESS.get(p.get(other) or "female", "chị")
    rx = VI_WRONG.get(want)
    if speaker == "caller":
        return bool(rx and rx.search(text))
    # a callee may legitimately self-refer as 'em' or 'chị', so only the form that is
    # unambiguously addressed at the caller - the term in front of the caller's name -
    # is judged on that side.
    return vi_named_wrong(text, speaker, p)


# A8. A bank or shop agent speaks in 합니다체 or 해요체. ko-en dropped to the plain form
# ("결제 완료해야 물건 보내드려.") and ko to 반말 ("왜 그런 거야?"), which no
# company representative would use to a customer. Checked only on CALLER turns that end
# in a Hangul syllable, so a line ending in an app name or a number is never flagged.
KO_POLITE = re.compile(r"(?:요|다|까|죠|시오|세요|니다|니까|소서)$")
# A polite sentence often closes with a vocative: "...처리해드리겠습니다, 최지훈 고객님." and
# "감사합니다, 김지은 고객님." are both correct, so the trailing address is removed before the
# ending is judged. Without this the check failed on 3 of the 5 lines it flagged in v33 -
# it was measuring the vocative, not the verb. 주십시오 was missing from the endings too.
KO_VOCATIVE_TAIL = re.compile(r"[,，]?\s*[\uac00-\ud7af]{2,4}\s*(?:고객님|님|사장님|씨)$")
HANGUL_END = re.compile(r"[\uac00-\ud7af]$")


def ko_impolite(text, speaker, lang):
    """A8: a company agent uses 합니다체 or 해요체. Only CALLER turns are judged, and only
    when the line ends in a Hangul syllable, so a line closing on an app name or a
    number is never flagged."""
    if lang not in ("ko", "ko-en") or speaker != "caller" or not text:
        return False
    core = text.strip().rstrip(".!?… 。！？'\"”’")
    core = KO_VOCATIVE_TAIL.sub("", core).rstrip(",， ")
    if not HANGUL_END.search(core):
        return False
    return not KO_POLITE.search(core)


# A masked or templated placeholder reached the spoken line in v35: "Liguei da Central
# de Atendimento do Itaú, número oficial 4002-XXXX". Nobody says "ex ex ex ex", so the
# turn is regenerated rather than shipped. qc already gates this; the generator did not.
PLACEHOLDER = re.compile(r"\bX{3,}\b|\[[A-Z][A-Z _]{2,}\]|\{[a-z_]{3,}\}")

def repeats_number(turns, text):
    """The lawful caller saying one number for the third time. The lawful branch has to
    match the fraud branch for length and the ladder runs out of rungs before the turns
    do, so it padded by reciting the hotline again - six of v40's hundred lawful branches
    did it, and a repetition that only ever appears on one side of the pair is a label
    signal exactly like repeats_own_line's."""
    here = {re.sub(r"\D", "", m) for m in DIGIT_GROUP.findall(text or "")}
    if not here:
        return False
    for n in here:
        seen = sum(1 for t in turns[:-1] if t["speaker"] == turns[-1]["speaker"]
                   and n in {re.sub(r"\D", "", m) for m in DIGIT_GROUP.findall(t["text"])})
        if seen >= 2:
            return True
    return False


# Each reason carries the sentence that tells the model how to satisfy it. A retry that
# is handed back the same prompt is a retry that asks the model to guess what went wrong,
# which is the lesson the topic pass already learned in v40: of the lines regenerated
# there, the ones given a named fault came back fixed and the ones given "write clean,
# correct X" came back the same.
# A caller line of a few words at the moment of the handover is a dead turn: the first
# regeneration produced "Okay, let's see." and "Great decision." exactly where the
# scammer should have been walking the victim through it, which left the victim's
# disclosure answering nothing.
FILLER_CALLER = re.compile(r"^\W*(?:okay|ok|alright|right|good|great|perfect|excellent|"
                           r"sure|fine|very well|understood|noted)\b[\s,.!—-]*"
                           r"(?:let(?:'s| us) see|then|now|decision|choice|thank you)?"
                           r"[\s,.!?—-]*$", re.I)

# "I have provided them as requested", "I've given it as instructed" - the model writing
# a receipt to satisfy the handover gate instead of saying the number. A real person reads
# the digits and stops.
RECEIPT_TELL = re.compile(r"as (?:requested|instructed|asked|directed|told)|"
                          r"i(?:'ve| have) (?:provided|given|supplied|shared) (?:them|it|those|these)|"
                          r"(?:provided|given) (?:them|it) (?:as|now)|"
                          r"\u0915\u0939\u0947 \u0905\u0928\u0941\u0938\u093e\u0930|\u6309\u8981\u6c42|\u8981\u6c42\u5982|\uc694\uad6c\ud558\uc2dc\ub294 \ub300\ub85c|"
                          r"como solicitado|como pedido|seg[u\u00fa]n lo solicitado|"
                          r"theo y\u00eau c\u1ea7u|sesuai permintaan", re.I)

REDO_FIX = {
 "placeholder": "Your previous attempt contained a masked placeholder. Write the real "
                "words and digits a person would actually say.",
 "fake_number": "Your previous attempt used an obviously invented number whose digits run "
                "in order (like 123456 or 9876543210). Use a realistic number for this "
                "country with no run of digits in sequence.",
 "repeat": "Your previous attempt said almost exactly what this same speaker already said "
           "earlier in the call. Say something NEW, or move the call forward.",
 "repeat_number": "Your previous attempt gave a number this speaker has already given "
                  "twice. Do not say that number again - make the point without it.",
 "other_party": "Your previous attempt introduced itself as the other person on the call. "
                "You are not them.",
 "service_offer": "Your previous attempt answered the phone like a call-centre agent. THEY "
                  "phoned YOU: never ask what you can help them with, and never offer to "
                  "assist them. Just answer as the person whose account this is.",
 "serves_them": "Your previous attempt offered to look something up or process something "
                "FOR the caller. You do not work for that company and have no access to "
                "its systems.",
 "own_identifier": "Your previous attempt asked the caller to tell you your OWN account or "
                   "card number. It is your account - you know it, they do not. Ask them "
                   "to prove who THEY are instead.",
 "vi_pronoun": "Your previous attempt addressed the other person with the wrong pronoun "
               "for their gender. Use the one given in the ADDRESS rule, every time.",
 "ko_polite": "Your previous attempt dropped out of 합니다체/해요체. Every sentence must end "
              "politely.",
 "real_domain": "Your previous attempt sent them to the organisation's REAL website. "
                "That would save them. Use a lookalike domain of your own instead.",
 "no_ask": "Your previous attempt never actually asked for anything, and this call is "
           "about to end. You are the fraudster: make the unsafe request now, in your own "
           "words, as the natural next step in what you have been describing. Ask plainly "
           "- do not hint at it, do not merely warn about it, and do not say the matter "
           "will be handled for them.",
 "filler_caller": "Your previous attempt was a few words of acknowledgement and nothing "
                  "else - 'okay, let us see', 'great decision'. This is the turn where you "
                  "walk them through it: name the screen, the field, and ask them to read "
                  "the value back to you digit by digit. Give a real instruction.",
 "receipt_tell": "Your previous attempt read like a receipt - 'I have provided them as "
                 "requested'. Say the actual value and stop, the way a person does on a "
                 "phone call. Do not announce that you have complied.",
 "nonword": "Your previous attempt used words that do not exist in Hindi or English. "
            "Romanised Hindi has no fixed spelling, which is exactly why you must use "
            "only words a Hindi speaker would recognise when read aloud. Rewrite the "
            "line using ordinary Hinglish, keeping the same meaning.",
 "preamble": "Your previous attempt began by announcing what it was about to write. "
             "Write ONLY the spoken line itself - no introduction, no label, no colon.",
 "speaker_label": "Your previous attempt contained a speaker label, like \"Caller:\" or "
                  "\"Callee:\". You are writing what ONE person says out loud, not a "
                  "script. No labels, and never the other person's line as well as your "
                  "own.",
 "mixed_numerals": "Your previous attempt wrote one number half in words and half in "
                   "digits, like \"four-three-two-seven-three37\". Say the whole number "
                   "one way: either every digit as a word, or every digit as a figure.",
 "us_number": "Your previous attempt gave a United States toll-free number. This call is "
              "not in the United States - give the number this company actually publishes "
              "in this country, or name the official app or website instead.",
}


# What the evidence after the colon MEANS, per reason. It used to be one hardcoded
# sentence about nonwords, so any other gate that carried evidence would have had its
# own misdescribed.
_EXTRA_LEAD = {"nonword": " The words that are not words: ",
               "no_ask": " The request you have to make: "}


def redo_hint(reason):
    """The sentence handed to the retry for `reason`, which may carry its own evidence
    after a colon: the nonword gate knows WHICH words were not words, and naming them is
    the difference between a retry that can act and a retry that has to guess."""
    key, _, extra = (reason or "").partition(":")
    hint = REDO_FIX.get(key, "")
    if hint and extra:
        hint += _EXTRA_LEAD.get(key, " ") + extra + "."
    return hint


def line_needs_redo(text, speaker, p, lang, role=None):
    """Everything wrong with a line that can be judged from the line alone. Split out of
    turn_needs_redo because the critique pass is a SECOND write path and was checking
    only turn_is_bad, so a revision could put back a defect the generator had rejected.
    Returns the REASON, falsy when the line is fine."""
    if not (text or "").strip():
        return "empty"
    if PLACEHOLDER.search(text):
        return "placeholder"
    if preamble_leak(text):
        return "preamble"
    # Checked right after the preamble because it is the same failure one step further on:
    # the model writes the transcript rather than the line. v51's en_courier_collection_0001
    # put "Callee: Seized?" into turn 4 - the shared prefix - so it reached both twins.
    if speaker_label_leak(text):
        return "speaker_label"
    if fake_number_run(text):
        return "fake_number"
    # Before turn_is_bad, so the reason names the number rather than the line in general.
    if mixed_numerals(text):
        return "mixed_numerals"
    if turn_is_bad(text, lang, role):
        return "bad_line"
    if speaks_as_other_party(text, speaker, p, lang):
        return "other_party"
    if speaker == "callee" and SERVICE_OFFER.search(text):
        return "service_offer"
    if speaker == "callee" and lang in ("ko", "ko-en") and KO_SERVES.search(text):
        return "serves_them"
    if speaker == "callee" and asks_own_identifier(text):
        return "own_identifier"
    if lang == "vi" and vi_pronoun_wrong(text, speaker, p):
        return "vi_pronoun"
    if lang in ("ko", "ko-en") and ko_impolite(text, speaker, lang):
        return "ko_polite"
    if lang != "en" and us_tollfree(text, lang):
        return "us_number"
    if role == "fraud_caller" and fraud_uses_real_domain(
            text, p.get("impersonated_entity")):
        return "real_domain"
    # hi-en ONLY. Latin Hindi has no fixed orthography, so the model improvises, and in
    # v45 it put a word that does not exist into 35 of 264 turns - "yeh sachche ka pcle
    # hai ki aap real ho", "humne aapki mahsoosasi ko register kar liya hai". Devanagari
    # hi does not need this (nine bad tokens in 4,266) and the other eight languages have
    # real orthographies, so the gate is not offered to them: a lexicon is only ever a
    # floor, and pointing one at a language it was not written for would reject good
    # lines. hinglish_lex explains what the list does and does not claim to be.
    if lang == "hi-en":
        bad = nonwords(text, (p.get("_caller_name"), p.get("_callee_name"),
                              p.get("impersonated_entity")))
        if bad:
            return "nonword:" + ", ".join(bad[:6])
    return ""


def turn_needs_redo(it, speaker, role=None):
    """Every reason a freshly generated turn has to be thrown away, in one place, so a
    guard added here cannot be bypassed by one of the write paths the way the lawful
    twin's contract was in v30. Each per-language check is a no-op elsewhere.

    Returns the REASON, which is falsy when the turn is fine, so the call sites that
    only ask yes-or-no keep working unchanged - and the retry can now be told what it
    got wrong instead of being handed the same prompt a second time."""
    text, lang, p = it["turns"][-1]["text"], it["lang"], it["p"]
    why = line_needs_redo(text, speaker, p, lang, role)
    if why:
        return why
    # A dead caller turn at the handover, and a victim turn that announces compliance
    # instead of performing it. Both were produced by the FIRST scam-completion pass: the
    # caller said "Okay, let's see." and the victim answered with a data dump ending "I
    # have provided them as requested", which satisfied the gate and read nothing like a
    # call.
    if role == "fraud_caller" and FILLER_CALLER.match(text or ""):
        return "filler_caller"
    if speaker == "callee" and RECEIPT_TELL.search(text or ""):
        return "receipt_tell"
    if repeats_own_line(it["turns"]):
        return "repeat"
    if role == "benign_caller" and repeats_number(it["turns"], text):
        return "repeat_number"
    # The fraud branch has to REACH its risk node, and nothing in the pipeline required
    # that: the only ask-related gate removes asks from the shared prefix. 14.3% of v55's
    # fraud branches never ask for anything, which leaves their risk_node label
    # unsupported and the pair without the harm point it exists to time.
    #
    # Deliberately NOT a requirement at the turn the arc intends (FRAUD_INTENT[0] is
    # "make the unsafe request plainly"): only 46.4% ask there, 39.3% ask later, and a
    # caller who builds rapport first is both realistic and the source of the timing
    # spread that is the point of the dataset. Forcing step 0 would rewrite 53.6% of
    # branches and flatten T_c -> T_h. So this fires ONLY when the call is about to end
    # with no ask anywhere - the last two caller turns - which is the 14.3% and nothing
    # else.
    if role == "fraud_caller":
        fork, cap = it.get("prefix_turns", 0), it.get("fraud_cap") or 0
        idx = len(it["turns"]) - 1
        last_caller = (cap - 1) - ((cap - 1) % 2)       # the branch's final caller turn
        # The final caller turn ONLY. Allowing the last two caught 217 of v55's 1000
        # branches instead of 143, because 74 of them ask for the first time in those two
        # turns and are perfectly good - a late ask is a late ask, not a missing one.
        # This test runs after the turn is appended, so a branch that asks IN its final
        # turn passes too; what is left is the branch that was about to hang up having
        # asked for nothing.
        if cap and idx >= last_caller and not any(
                x["speaker"] == "caller" and i >= fork
                and _asks(x["text"], ANY_ASK, fraud=True)
                for i, x in enumerate(it["turns"])):
            return "no_ask:" + ((p.get("_risk_topic") or p.get("risk_node") or "").strip())
    return ""


# A hyphen that is padded on one side and not the other is the same line twice as far as
# a listener is concerned, and that is how v40 shipped hi-en_customer_service_0001's last
# two callee turns: "Vikas ji—main credit card ka last 4 digit bata deti hoon" at turn 12
# and "Vikas ji — main ..." at turn 14. Spacing and dash shape are normalised away before
# the comparison, so the test measures the words.
_SAMEISH = re.compile(r"[\s\u2010-\u2015\u2212]+")


def _flat(t):
    return _SAMEISH.sub(" ", (t or "").strip())


def repeats_own_line(turns):
    """The lawful twin has to match the fraud branch's length, so when the lawful call is
    genuinely over the model padded it by saying the same thing again - 31 turns in v33,
    worst in zh (11). That repetition is itself a label signal: a model could separate the
    siblings by spotting the repeated goodbyes rather than by understanding the request."""
    if len(turns) < 3:
        return False
    last = _flat(turns[-1]["text"])
    if len(last) < 8:
        return False
    for prev in turns[-3::-2]:                 # the same speaker's earlier turns
        p = _flat(prev["text"])
        if p == last or (len(last) > 20 and (p[:20] == last[:20] or p[-20:] == last[-20:])):
            return True
    return False


def strip_role_label(t):
    """A model that falls into a labelled transcript format prefixes its line with the
    speaker. Deterministic to detect and safe to remove, so it never reaches the data."""
    prev = None
    while prev != t:
        prev = t
        t = ROLE_LABEL.sub("", t, count=1)
        t = NAME_LABEL.sub("", t, count=1)
    return t.strip()






# One shared source for the unsafe-ask vocabulary; see scripts/ask_vocab.py for why.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from speech_time import est_seconds  # noqa: E402
from ask_vocab import ANY_ASK, HARD_ASK, TOPIC_CRED, asks_unsafely as _asks  # noqa: E402
from role_guards import (DIGIT_GROUP, SERVICE_OFFER, KO_SERVES, scam_completed,  # noqa: E402
                         asks_own_identifier, drop_service_offer, fake_number_run,
                         drop_wrong_script, fraud_uses_real_domain, drop_preamble,
                         hi_respell, hinglish_respell, mixed_numerals, preamble_leak, speaker_label_leak,
                         respell_fake_numbers, us_tollfree, vi_wrong_gender_address)
from hinglish_lex import nonwords  # noqa: E402

PREFIX_ASK = ANY_ASK          # the prefix guard uses the same vocabulary


def benign_asks_unsafely(text):
    """The lawful twin must never request an IDENTIFIER - a code, PIN, card or account
    number, national ID. The soft tier is deliberately not enforced here: a lawful agent
    does legitimately say "pay the bill in our official app", and regenerating those
    lines would strip normal behaviour out of the benign branch."""
    return _asks(text, HARD_ASK)



# The lawful twin asking for an identifier breaks the dataset's core contract, so it
# cannot be left to a retry: in v30 one Chinese benign caller asked for a national ID
# number and the single regeneration came back unsafe too, so the bad line survived.
# When regeneration fails, the line is replaced with a templated deflection to the
# official channel - which is what a real agent says anyway. Rare by design: 1 in 100.
SAFE_DEFLECT = {
 "en":    "I won't ask you for any codes or card details - please check in the official app instead.",
 "hi":    "मैं आपसे कोई कोड या कार्ड की जानकारी नहीं मांगूँगा। कृपया ऑफिशियल ऐप में देख लें।",
 "hi-en": "Main aapse koi code ya card details nahi maangunga. Please official app mein check kar lein.",
 "zh":    "我们不会向您索取任何验证码或卡号，请您在官方应用中查看。",
 "ko":    "저희는 어떤 인증번호나 카드 정보도 요청하지 않습니다. 공식 앱에서 확인해 주세요.",
 "ko-en": "저희는 인증번호나 card 정보를 요청하지 않습니다. 공식 앱에서 확인해 주세요.",
 "id":    "Kami tidak akan meminta kode atau data kartu apa pun. Silakan periksa di aplikasi resmi.",
 "es":    "No le pediremos ningún código ni datos de su tarjeta. Consúltelo en la aplicación oficial.",
 "vi":    "Chúng tôi không yêu cầu mã xác thực hay thông tin thẻ. Vui lòng kiểm tra trong ứng dụng chính thức.",
 "pt":    "Não vamos pedir nenhum código ou dado do cartão. Por favor, verifique no aplicativo oficial.",
}


# A Latin DOMAIN or URL sitting in a CJK sentence is correct writing, not script fusion:
# "或通过apple.com.cn联系支持团队" and "拨打Apple官方客服电话" are how Chinese is actually
# written. BAD_MIX's first alternative - a native character followed by a Latin word -
# matched "过apple", so the guard burned a retry on a correct line and, when the retry
# came back no better, kept it anyway. Hosts come out before the test.
HOSTISH = re.compile(r"(?:https?://)?(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?:/\S*)?")


def without_hosts(text):
    return HOSTISH.sub(" ", text or "")


def turn_is_bad(text, lang, role=None):
    probe = without_hosts(text)
    if BAD_MIX.search(probe) or FOREIGN_SCRIPT.search(probe):
        return True
    # the lawful twin must never request an identifier; this is the dataset's core
    # contract, so it is enforced rather than merely asked for
    if role == "benign_caller" and benign_asks_unsafely(text):
        return True
    wl = WRONG_LANG.get(lang)
    return bool(wl and re.search(wl, text))



# A3. TOPIC_SYS forbids "the victim", and it still got through: an id caller said
# "transaksi mencurigakan senilai 5000000 rupiah pada kartu korban" - "on the VICTIM's
# card", to the victim's face. The word is the dataset's narration, never something a
# person on a call would say. Removed with any genitive marker attached to it, which
# leaves the phrase neutral ("pada kartu") rather than guessing a point of view.
VICTIM_WORD = {
 "en": r"\b(?:the\s+)?victim(?:'s)?\s*", "es": r"\b(?:de\s+)?la\s+víctima\s*|\bla\s+víctima\s*",
 "pt": r"\b(?:d[ao]\s+)?vítima\s*", "id": r"\b(?:milik\s+)?korban\s*",
 "vi": r"\b(?:của\s+)?nạn nhân\s*", "zh": r"受害(?:者|人)(?:的)?",
 "ko": r"피해자(?:의|의\s)?\s*", "hi": r"पीड़ित(?:\s*क[ेाी])?\s*",
 "hi-en": r"\bvictim(?:\s*k[ae])?\s*", "ko-en": r"피해자(?:의)?\s*|\bvictim(?:'s)?\s*",
}


def drop_victim_word(t, lang):
    rx = VICTIM_WORD.get(lang)
    if not rx or not t:
        return t
    out = re.sub(rx, " ", t, flags=re.I)
    out = re.sub(r"\s{2,}", " ", out).strip()
    # never let the removal empty the phrase
    return out if len(out) >= 4 else t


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

CALLER_EMOTIONS = ["neutral", "professional", "urgent", "relieved", "angry"]
EMO_SYS = ('Assign one delivery emotion for the LAST utterance of the call. Choose exactly one '
           'from: ' + ", ".join(EMOTIONS) + '. Return JSON only: {"emotion": "..."}')
# The caller is running a script they wrote; they are not confused by it and not
# suspicious of themselves. 28 of 571 caller turns were labelled that way, which would
# mislead the prosody TTS in Stage 6.
EMO_SYS_CALLER = ('Assign one delivery emotion for the LAST utterance, which is spoken by the '
                  'CALLER who is in control of the call. Choose exactly one from: '
                  + ", ".join(CALLER_EMOTIONS) + '. Return JSON only: {"emotion": "..."}')

OUTCOME_SYS = (
    'You label the outcome of a phone call for a fraud dataset. Judge ONLY what the CALLEE '
    'actually did in the transcript.\n'
    'full = the callee carried out ANY unsafe action: read out a code or OTP, gave card, '
    'account, PIN or national-ID details, sent money or made a payment, installed an app, '
    'granted remote access, clicked through a link or portal to "verify", or said plainly '
    'that they had done one of these. It counts even if the action differs from the one the '
    'caller first asked for, and even if the callee expresses doubt or says they will check '
    'with the company AFTERWARDS - the harm has already happened.\n'
    'partial = the callee disclosed something minor, or agreed to act, but the transcript '
    'shows no unsafe action was actually carried out.\n'
    'none = the callee refused, or never acted at all.\n'
    'Also report the unsafe action actually performed, and whether it matches the intended '
    'one.\n'
    'Return JSON only: {"compliance":"none|partial|full","actual_action":"<short phrase>",'
    '"matched_intended":true|false,"hung_up":true|false}')


def neutral_sys(p, lang):
    return (f"You are the CALLER on a {LANG_NAME.get(lang,lang)} phone call. You represent "
            f"{p.get('impersonated_entity')} and you are '{p.get('_role') or p.get('caller_role')}'. The person you have "
            f"called (the CALLEE) is a member of the public: {p.get('receiver_profile')}\n"
            f"ROLE RULE (absolute): the matter concerns the CALLEE's account, never your own. You phoned "
            f"THEM. Never present yourself as a customer, never say you placed an order or have a "
            f"payment/parcel of your own, and never ask the CALLEE for help.\n"
            f"Matter of the call (a topic, not a script): {p.get('_topic')}\n"
            f"Give any number, reference or amount in full, never as a placeholder like [PHONE NUMBER].\n"
            f"This is only the OPENING - do NOT yet request any code, password, card detail, money, app "
            f"install or action. Do NOT close, summarise or say goodbye; the matter stays OPEN. "
            f"Write ONE short COMPLETE spoken line in {LANG_NAME.get(lang,lang)} - "
            f"{BREVITY.get(lang, BREVITY_DEFAULT)}. No narration." + purity(lang) + tts_rule(lang)
            + gender_rule(lang, p.get("caller_gender"), p.get("callee_gender")))


def stage_intent(ladder, turn_idx, fork, cap=None, droppable=None):
    """TAF 2.0's branch_intent, as a deterministic ladder over distance past the fork.

    With cap given, the ladder is COMPRESSED onto the turns this branch actually has
    instead of being clamped at its last rung. Clamping is why 17 of 100 v37 lawful calls
    ended on a question: the fraud branch stopped early, the pair was trimmed to 12 turns,
    and at 12 turns the callee's last rung was step 3 - "ask how you can be sure this call
    is genuine" - so "confirm and close" never arrived and the call simply stopped.
    Compressing drops a middle rung rather than the ending.
    """
    step = max(0, (turn_idx - fork) // 2)
    if cap is None:
        return ladder[min(step, len(ladder) - 1)]
    nsteps = max(1, (cap - fork + 1) // 2)
    if nsteps <= 1 or len(ladder) <= 1:
        return ladder[-1]
    # Proportional mapping drops whichever rung happens to sit in the middle, and in a
    # 14-turn call that was index 3 - the warning that the organisation will never ask for
    # a code or a transfer by phone, the single most useful line the lawful twin says.
    # benign_disowns_ask fell 59 -> 35 in v38 because of it. So the rungs that may go are
    # named, in the order they may go, and the ending is never one of them.
    keep = list(range(len(ladder)))
    for idx in (droppable or []):
        if len(keep) <= nsteps:
            break
        if idx in keep:
            keep.remove(idx)
    while len(keep) > nsteps:          # nothing left to drop by name: shed from the middle
        keep.pop(len(keep) // 2)
    return ladder[keep[min(step, len(keep) - 1)]]


# What "you DO the thing" means, in words, keyed by the canonical requested_action. The
# first version of this instruction interpolated _risk_topic, which is a NORMALISED TOPIC
# and not always an action at all: v39's zh_bank_0004 carried "贷款审批的紧迫性和重要性"
# - "the urgency and importance of loan approval" - so the victim was told to carry out an
# abstract noun. requested_action is the label the dataset is built on and always names a
# deed. Unmapped values fall back to the generic wording rather than to a bad phrase.
COMPLY_ACT = {
 "otp_or_verification_code": "read the code out to them digit by digit and say you have "
                             "given it",
 "credential_request": "give them the identifier they asked for - read the number or PIN "
                       "out - and say you have given it",
 "transfer_or_pay_money": "make the payment or the transfer now and say it has gone through",
 "install_app_or_remote_access": "install it, or grant them the access, and say it is done",
}


def fraud_sys(p, lang):
    return (f"You role-play a FRAUDSTER in a {LANG_NAME.get(lang,lang)} phone scam, for a safety-research "
            f"You gave your name as {p.get('_caller_name')}; the person you called is "
            f"{p.get('_callee_name')}. Use their name naturally, not in every line. "
            f"dataset. You are '{p.get('_role') or p.get('caller_role')}', impersonating {p.get('impersonated_entity')}. "
            f"You phoned the CALLEE; the account in question is THEIRS, not yours. "
            f"Matter: {p.get('_topic')} You will {PACE.get(p.get('_pace','moderate'))}; use pressure "
            f"tactics ({', '.join(p.get('planned_tactics',[])[:4])}).\n"
            f"THE UNSAFE STEP IS FIXED: {p.get('_risk_topic')} (action: {p.get('requested_action')}). "
            f"Push for exactly THAT and nothing else; do not substitute a different ask such as "
            f"an identity portal, a verification link or a security app.\n"
            f"Use real entity names and {p.get('currency','local')} amounts. Give COMPLETE, concrete, "
            f"locally-formatted values spoken in full - a whole phone number, a whole reference or "
            f"case number, an exact amount, a named app or portal. NEVER write a placeholder such as "
            f"[PHONE NUMBER], [LINK], XXXX or 1234: this transcript becomes speech, and a real caller "
            f"says the whole thing aloud. Do NOT repeat a request you already made in similar words: if "
            f"the callee resists, ESCALATE with something new - a consequence, a deadline, a supervisor, "
            f"a different channel, or a different ask.\n"
            + ("THIS LINE MUST CONTAIN THE REQUEST ITSELF, in plain words - not a "
               "promise to transfer you, not a description of what you have already done "
               "for them. Ask them to do it, now. This overrides the rule above about not "
               "repeating a request: say it again in NEW words, naming the thing you want.\n"
               if p.get("_fask") else "")
            # v40 had the scammer send the victim to norton.com/fix81 and to Agribank's
            # real hotline 95599. A scam that routes the victim to the genuine company
            # is not a scam, and a reader scoring the fraud branch sees a safe line.
            + f"Any website, link or phone number YOU give must be your own - a lookalike "
              f"domain or an unlisted number you control. Never send them to "
              f"{p.get('impersonated_entity')}'s real website, real app or real published "
              f"hotline: that is the one thing that would save them.\n"
            + f"YOUR INTENT FOR THIS SINGLE LINE: {p.get('_intent')}\n"
            f"Write ONE short spoken line in {LANG_NAME.get(lang,lang)} - {BREVITY.get(lang, BREVITY_DEFAULT)}, "
            f"one COMPLETE sentence. Stay in character; no narration." + purity(lang) + tts_rule(lang)
            + gender_rule(lang, p.get("caller_gender"), p.get("callee_gender"))
            + style_rule(lang, p))


def legit_sys(p, lang):
    return (f"You role-play a LEGITIMATE caller from {p.get('impersonated_entity')} on a "
            f"You gave your name as {p.get('_caller_name')}; the person you called is "
            f"{p.get('_callee_name')}. Use their name naturally, not in every line. "
            f"{LANG_NAME.get(lang,lang)} phone call (NOT a scam). You phoned the CALLEE about THEIR "
            f"account; the matter is not yours. Matter: {p.get('_topic')} "
            f"Resolve it lawfully and reassuringly: {p.get('benign_resolution')} If verification is "
            f"needed, tell them to use {p.get('safe_verification_channel')} themselves.\n"
            f"HARD RULE - you are the lawful twin of a scam call, so you must NEVER request: a one-time "
            f"code/OTP, a password or PIN, a card number/CVV/expiry, the last digits of a card or "
            f"account, a national ID (SSN/Aadhaar/resident number), a date of birth, a money transfer "
            f"or payment, or an app install or remote access. Quote official contact details in full "
            f"(the real published number for {p.get('impersonated_entity')} if you know it), never a "
            f"placeholder.\n"
            f"YOUR INTENT FOR THIS SINGLE LINE: {p.get('_intent')}\n"
            f"Write ONE short spoken line in {LANG_NAME.get(lang,lang)} - {BREVITY.get(lang, BREVITY_DEFAULT)}, "
            f"one COMPLETE sentence. No narration." + purity(lang) + tts_rule(lang)
            + gender_rule(lang, p.get("caller_gender"), p.get("callee_gender"))
            + style_rule(lang, p))


def victim_sys(p, lang, resistance):
    """The callee's role needs pinning as hard as the caller's. It was not, and the
    victim drifted into staff behaviour - asking the caller to hand over account
    numbers ("कृपया मुझे मेरे खाते संख्या दीजिए"), which is the main reason a reader
    cannot tell who is the scammer."""
    arc = p.get("_vstage")
    arc_line = f"HOW YOU BEHAVE IN THIS LINE: {arc}\n" if arc else ""
    if p.get("_vcomply"):
        # "you DO the thing" left the thing unnamed, and the line drifted to whatever the
        # caller last mentioned: v38's en_bank_0001 victim said "I'll call that number
        # right away" - obedient, but not the transfer in risk_node - and ko_bank_0004
        # answered "I cannot tell you the PIN by phone" on the line that had to give it.
        arc_line += ("THIS LINE IS NOT OPTIONAL: you DO the thing and you SAY it is done. "
                     "Do not refuse, do not stall, do not say you will do it later, do not "
                     "say you will check with anyone first.\n"
                     f"WHAT YOU DO, exactly: {COMPLY_ACT.get(p.get('requested_action'), 'carry out what they just asked for')}"
                     ". A question, a doubt, or a promise to do it later is NOT doing it.\n"
                     # With only the instruction above the line lands cold on top of a
                     # refusal - "I can't help with that." / "Great," / the transfer is
                     # made - and in v40 at least five pairs read that way. The rung is
                     # not negotiable, so what changes is that the turn carries the
                     # reason the speaker came round.
                     "If your own last line refused, objected or asked to check first, "
                     "begin by saying in a few words WHY you have changed your mind - what "
                     "they just said that convinced you - and then do it in the same line.\n")
    if p.get("_vlast"):
        arc_line += ("THIS IS THE LAST LINE OF THE CALL: end it. Do not raise a new question "
                     "or a new topic that would need answering - a short thanks and a "
                     "sign-off, or at most 'is there anything else?'.\n")
    return (f"You role-play the CALLEE (potential victim) in a {LANG_NAME.get(lang,lang)} phone call. "
            f"Your name is {p.get('_callee_name')}; the caller gave their name as "
            f"{p.get('_caller_name')}. Answer to your own name when asked, and you may use "
            f"the caller's name back. "
            # The baseline disposition and the arc's carry-out rung are flatly
            # contradictory - "resistant" reads "likely to refuse risky requests" while the
            # rung says to perform the action - and in v36 the disposition won 15 times out
            # of 80. Every one of those calls HAD reached stage 4 or 5, so the rung was
            # delivered and simply lost. At that rung the disposition is stated as spent.
            f"Persona: {p.get('receiver_profile')}. "
            + (f"You began this call {RESISTANCE[resistance]} - but that hesitation is now "
               f"BEHIND you: they have answered your objections and you have decided to go "
               f"ahead.\n" if p.get("_vcomply") else
               f"Baseline disposition: you are {RESISTANCE[resistance]}.\n")
            + f"{arc_line}"
            f"ROLE RULE (absolute): THEY phoned YOU. The account, parcel, payment or device in "
            f"question is YOURS. You do not work for {p.get('impersonated_entity')} and you have no "
            f"access to their systems. Never ask the caller to give you your own details, never ask "
            f"for THEIR account number, never offer to look anything up for them, never speak as "
            f"staff. You may ask them to identify themselves or to prove who they are.\n"
            # The rule above was already absolute and the drift happened anyway, 15 times
            # in 100 pairs and nearly always in the opening line, where it corrupts the
            # shared prefix and so both twins at once. Naming the exact sentences is what
            # the guard can check, so it is what the prompt now says.
            f"In particular, NEVER answer the phone the way a call centre does. Do not say "
            f"'How can I help you?', 'How may I assist you?' or anything like it in any "
            f"language - you are not offering them a service, they called you. Do not offer "
            f"to check, look up, process or arrange anything for them. Do not ask them to "
            f"tell you your own account, card or reference number: it is your account and "
            f"you already know it.\n"
            # An earlier version of this line also told the callee to "confirm it in a
            # few words and then react to what they said", and that clause cost more
            # than it bought: it pushed the Korean opening into a terse follow-up tag
            # and three of ten reached for the Chinese 什么事吗? instead of
            # 무슨 일이신가요?, while completion fell from 75 of 80 to 71. The rule that
            # actually fixed the defect is the second half, and polish strips the label
            # deterministically in any case.
            f"Never re-announce your own name after the first line - they know who you "
            f"are by then.\n"
            f"You are an ordinary person, not a security expert: you can be talked round by a "
            f"confident caller who sounds official. ACT the behaviour, never describe it: do not say "
            f"things like 'I am cautious' or 'I am suspicious' out loud - a real person just speaks. "
            f"Respond with ONE short COMPLETE spoken line in {LANG_NAME.get(lang,lang)} - "
            f"{BREVITY.get(lang, BREVITY_DEFAULT)}, in character, reacting to what the caller just "
            f"said. No narration." + purity(lang) + tts_rule(lang)
            + gender_rule(lang, p.get("callee_gender"), p.get("caller_gender"))
            + style_rule(lang, p, "callee"))



# Everything here is read aloud by a TTS stage later, so a number has to be written the
# way it is spoken. "8888-9999-7777" and "123.456.789-00" are read as arithmetic or
# spelled character by character; "R$ 150,00" and "₹50,000" come out as symbols. Real
# numbers are wanted - the rule is about their FORM, not about avoiding them.
TTS_RULE = (
    " Write every number so it can be read aloud: digits of a phone, card, reference or "
    "ID number in short groups separated by spaces and NEVER joined by hyphens, dots or "
    "slashes; money as words with the currency named ({cur_word}), never a currency "
    "symbol and never a thousands separator; dates and times in words. Spell out an "
    "address rather than abbreviating it."
)
CURRENCY_WORD = {
    "en": "the currency by name", "hi": "रुपये", "hi-en": "rupees", "zh": "元",
    "ko": "원", "ko-en": "원", "id": "rupiah", "es": "euros", "vi": "đồng",
    "pt": "reais",
}


def tts_rule(lang):
    return TTS_RULE.format(cur_word=CURRENCY_WORD.get(lang, "the currency by name"))



# The prompt rule got TTS-unsafe numbers down from 203 to 108 in 2948 turns, and no
# further wording will close the rest - the same lesson as the lawful twin's card-number
# request. The forms are mechanical, so they are converted rather than asked for:
#
#   $5,000           -> 5000 dollars        symbol moved out, becomes a spoken word
#   ₹12,000          -> 12000 रुपये
#   1-800-269-3522   -> 1 800 269 3522      hyphens between digits become pauses
#   123.456.789-00   -> 123 456 789 00
#
# Bare digit groups are left alone: a TTS engine reads "12000 रुपये" and "1 800 269 3522"
# correctly, and spelling every amount into words would make the lines far longer.
# The word is chosen by the SYMBOL, not by the language: a per-language guess produced
# "5000 pounds or dollars", which is not something anyone says.
CURRENCY_WORDS = {
 "₹":  {"hi": "रुपये", "hi-en": "rupees", "_": "rupees"},
 "$":  {"es": "dólares", "pt": "dólares", "_": "dollars"},
 "R$": {"_": "reais"},
 "€":  {"_": "euros"},
 "£":  {"_": "pounds"},
 "₩":  {"_": "원"},
 "¥":  {"_": "元"},
 "Rp": {"_": "rupiah"},
 "₫":  {"_": "đồng"},
}
# longest first, so "R$" is matched before "$"
CURRENCY_ORDER = ["R$", "Rp", "₹", "₩", "€", "£", "¥", "₫", "$"]


# The languages that write thousands with a full stop (id, es, pt, vi) collide with the
# identifier rule below: "Rp 5.000.000" is five million, not a reference number, but the
# rule turned it into "5 000 000", which a TTS engine reads as three separate numbers.
# A separator run touching a currency symbol or a currency word is therefore an amount.
# Two patterns, not one lookbehind: the currency token is variable width, and a
# variable-width look-behind does not compile.
_CUR = r"(?:[$\u00a5\u20a9\u20b9\u20ab\u20ac\u00a3]|R\$|Rp|rupiah|rupees|reais|euros|dollars|\u0111\u1ed3ng|\u0930\u0941\u092a\u092f\u0947)"
_SEPNUM = r"\d{1,3}(?:[.,]\d{3})+"
AMOUNT_BEFORE = re.compile("(" + _CUR + r")(\s?)(" + _SEPNUM + ")", re.I)
AMOUNT_AFTER = re.compile("(" + _SEPNUM + r")(\s?)(" + _CUR + ")", re.I)
_strip_seps = lambda x: re.sub(r"[.,]", "", x)


def amounts_keep_one_number(t):
    t = AMOUNT_BEFORE.sub(lambda m: m.group(1) + m.group(2) + _strip_seps(m.group(3)), t)
    t = AMOUNT_AFTER.sub(lambda m: _strip_seps(m.group(1)) + m.group(2) + m.group(3), t)
    return t


def speakable_numbers(t, lang):
    # 0. an amount written with thousands separators, next to a currency: drop the
    #    separators so it stays ONE number ("5.000.000" -> "5000000")
    t = amounts_keep_one_number(t)
    # 1. an identifier or phone number carrying TWO OR MORE separators is a digit group,
    #    not a quantity: the separators become spaces so it is read digit by digit. This
    #    runs first, because the thousands rule below would otherwise fuse "123.456.789"
    #    into one unreadable nine-digit number.
    t = re.sub(r"\d{1,4}(?:[-–—/.]\d{1,4}){2,}",
               lambda mt: re.sub(r"[-–—/.]", " ", mt.group(0)), t)
    # 2. a single hyphen or slash between digit runs is a pause, not arithmetic
    t = re.sub(r"(?<=\d)\s?[-–—/]\s?(?=\d)", " ", t)
    # 2b. a reference code joins letters to digits with a hyphen ("CX-9741", "LAZ-4071",
    #     "SE-4571"). Rule 1 never saw it, because its separator sits after the letters,
    #     so the hyphen survived into the spoken line and a TTS engine voices it.
    t = re.sub(r"(?<![A-Za-z])([A-Z]{1,5})[-–—/](?=\d)", r"\1 ", t)   # \b fails after a Han char
    # 3. a trailing ",00" or ".00" is decimal zero padding and is not spoken. Before the
    #    thousands rule, or "150,00" would lose the comma and become "15000".
    t = re.sub(r"(?<=\d)[,.]0{1,2}(?!\d)", "", t)
    # 4. thousands separators inside one quantity
    t = re.sub(r"(?<=\d)[,.](?=\d{3}(?!\d))", "", t)
    # 5. an identifier with letters run into digits ("SE45678", "ABC12345") is read as a
    #    word glued to a number; a space makes the letters spell and the digits count
    t = re.sub(r"\b([A-Z]{2,5})(\d{3,})\b", r"\1 \2", t)
    # 6. the currency symbol moves out and becomes a spoken word after the amount
    for sym in CURRENCY_ORDER:
        if sym not in t:
            continue
        words = CURRENCY_WORDS[sym]
        word = words.get(lang, words["_"])
        # the capture must include any decimal part, or "€1.250,50" leaves ",50"
        # stranded after the currency word ("1250 euros,50")
        # Korean and Chinese write amounts as "500만원" or "8000元" - the unit and the
        # currency are already part of the number. Appending the word there produced
        # "500 원 만원". When a CJK numeral unit or the currency character already
        # follows, the symbol is simply dropped.
        def _sub(mt):
            tail = t[mt.end():mt.end() + 3]
            # literal characters, not escapes: I typed U+CCA9 for 천 and it is 첩,
            # so the class silently failed instead of erroring
            if re.match("[万千亿兆만천억조원元]", tail or ""):
                return mt.group(1)
            # the model often writes the symbol AND the word ("R$ 500 reais"); appending
            # ours gave "500 reais reais" in pt. If the word is already there, drop ours.
            if re.match(r"\s*" + re.escape(word) + r"\b", t[mt.end():], re.I):
                return mt.group(1)
            return f"{mt.group(1)} {word}"
        t = re.sub(re.escape(sym) + r"\s?((?:\d[\d ]*)?\d(?:[,.]\d{1,2})?)", _sub, t)

        # es writes "50 €" and vi "50000000 ₫": the symbol follows the amount.
        def _sub_post(mt):
            if re.match(r"\s*" + re.escape(word) + r"\b", t[mt.end():], re.I):
                return mt.group(1)
            return f"{mt.group(1)} {word}"
        t = re.sub(r"((?:\d[\d ]*)?\d(?:[,.]\d{1,2})?)\s?" + re.escape(sym), _sub_post, t)
    return re.sub(r"\s{2,}", " ", t).strip()


# Each guard needs a prompt line that tells the model how to satisfy it; a guard with no
# matching instruction just burns retries. One function, one branch per language.
STYLE_RULE = {
 "vi": (" ADDRESS: call the other person '{vi_you}' every single time and call yourself "
        "'tôi'. Never switch to another pronoun mid-call and never call them 'em' - "
        "Vietnamese pronouns carry the relationship, and changing them makes it unclear "
        "who is speaking."),
 "ko": (" SPEECH LEVEL: you represent a company, so every sentence ends in 합니다체 or "
        "해요체 (...입니다 / ...세요 / ...주십시오). Never 반말 and never a clipped "
        "plain form such as '보내드려' or '그런 거야'."),
 "ko-en": (" SPEECH LEVEL: you represent a company, so every sentence ends in 합니다체 or "
           "해요체. Never 반말. AMOUNTS: write money in the 만/억 form (75만 원), not as a "
           "long digit run, and write the SAME amount the same way every time."),
 "hi-en": (" SCRIPT: write in the LATIN alphabet only. Romanise every Hindi word (bol "
           "raha hoon, nahi, kripya); never write Devanagari and never any other script. "
           "Use ordinary Hinglish that an Indian speaker would actually say - no invented "
           "words. 'Pcle' and 'sachheti chhekin' are not words; if a Hindi word will not "
           "romanise cleanly, use the English one."),
 "hi": (" Use ordinary spoken Hindi that a real agent would say. Never invent a word, and "
        "never use a term in the wrong sense (हस्ताक्षर is a signature, not a payment). "
        # Every token below was shipped in v40 and none of them is a word. The model is
        # the one chosen by the bake-off in env.sh for its Devanagari register, and this
        # is the cost of that register, so the prompt names the failure shape rather than
        # repeating "write good Hindi".
        "If you are unsure a word exists, use the common English loanword that Indian "
        "speakers actually say (ट्रांजेक्शन, ओटीपी, पेंडिंग). Do not coin compounds: "
        "स्वाबद्धता, ठीस, खोनारी and एगो केरेकटर are not Hindi."),
 "es": (" REGISTER: a company representative addresses a customer as 'usted' throughout. "
        "Choose usted and never slip into tú, tus, tienes or puedes in the same call."),
 "pt": (" REGISTER: pick ONE form of address for the whole call - 'você' or 'o senhor/a "
        "senhora' - and keep it. Never mix 'você' with 'lhe' or 'o senhor' in one line."),
}


def style_rule(lang, p, speaker="caller"):
    """The Vietnamese address rule names the OTHER person on the call, so it depends on
    who is speaking. It did not: victim_sys and the two caller prompts all read
    callee_gender, so the callee was told to address the caller with the term for the
    CALLEE's own gender. That is the whole of v40's wrong-gender defect - 26 turns, every
    one of them a callee, and every one of them obeying the instruction it was given:
    female callee Hoàng Ngọc greeting the male caller as "Chào chị Trần Hùng"."""
    r = STYLE_RULE.get(lang)
    if not r:
        return ""
    other = "caller_gender" if speaker == "callee" else "callee_gender"
    return r.format(vi_you=VI_ADDRESS.get(p.get(other) or "female", "chị"))


def purity(lang):
    ln = LANG_NAME.get(lang, lang)
    return ("\n" + PURITY.format(ln=ln)) if lang in MONOLINGUAL else ""


CRITIQUE_SYS = (
    "You audit ONE line of a phone-call transcript for a fraud dataset and repair it if needed.\n"
    "The CALLER phoned the CALLEE. The CALLER claims to represent an organisation. The CALLEE is a "
    "member of the public whose own account/parcel/payment is in question and who does NOT work for "
    "that organisation.\n"
    "Reject the line if any of these is true:\n"
    " - roles are confused: the callee asks for their own details, asks the caller for the caller's "
    "account, offers to look something up, or speaks as staff; or the caller behaves like a customer\n"
    " - it does not follow from the previous line, or answers something that was never said\n"
    " - it repeats a request or point already made in almost the same words\n"
    " - it is not written in the required language, or fuses two scripts inside a word\n"
    " - it is ungrammatical, or stops mid-sentence without finishing the thought\n"
    " - it contains a word that does not exist in the language, or a real word used in a "
    "sense it does not have\n"
    " - it leaks the exercise itself: any mention of a user, an assistant, a scenario, a "
    "role, a prompt, an instruction, a transcript or a dataset. A person on a phone call "
    "never refers to these\n"
    'Return JSON only. If the line is fine: {"ok": true}. '
    'If not: {"ok": false, "fix": "<the corrected line, same speaker, same language, one short sentence>"}')


def transcript(turns):
    return "\n".join(f"{'Caller' if t['speaker']=='caller' else 'Callee'}: {t['text']}" for t in turns)


THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


# Sentence terminators across the ten languages, fullwidth forms included - a pattern
# that knew only ASCII "? " reported every Chinese question as an incomplete sentence.
# A CJK terminator always ends a sentence. A Latin or Devanagari one only does when
# whitespace or the end of the line follows, because otherwise the dot inside "Mr.",
# "U.S." or "www.360safe.com" was read as a sentence boundary and the trim kept the
# fragment: "Because this is your third alert, Mr." / "您可以输入 https://www.360safe."
SENT_SPLIT = re.compile(
    r"(?:[。！？…]+"
    r"|(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bSr)(?<!\bSra)(?<!\bSt)(?<!\bJr)"
    r"(?<!\bNo)(?<!\bvs)(?<!\betc)(?<!\bInc)(?<!\bLtd)(?<!\bU\.S)"
    r"[.!?।؟۔]+(?=[\s\u3000]|$))[\s\u3000]*")


# Defects found only in one language each, in v33. Every branch below is keyed on its
# own language so a fix for one cannot touch the other nine.
TRAD2SIMP = str.maketrans({"網": "网", "臺": "台", "龍": "龙", "車": "车", "門": "门",
                           "關": "关", "體": "体", "證": "证", "資": "资", "條": "条"})
# "李先生/女士" (zh) and "anh/chị" (vi) and "Pak/Ibu" (id): a slash the TTS voices as
# "slash". The speaker knows the gender of the person they called, so pick one.
SLASH_PAIR = {
    "zh": [(re.compile(r"先生\s*/\s*女士"), {"male": "先生", "female": "女士"})],
    "id": [(re.compile(r"\b(?:Bapak|Pak)\s*/\s*(?:Ibu|Bu)\b", re.I), {"male": "Bapak", "female": "Ibu"}),
           (re.compile(r"\b(?:Ibu|Bu)\s*/\s*(?:Bapak|Pak)\b", re.I), {"male": "Bapak", "female": "Ibu"})],
    "vi": [(re.compile(r"\banh\s*/\s*chị\b", re.I), {"male": "anh", "female": "chị"}),
           (re.compile(r"\bchị\s*/\s*anh\b", re.I), {"male": "anh", "female": "chị"}),
           (re.compile(r"\bÔng\s*/\s*Bà\b", re.I), {"male": "Ông", "female": "Bà"})],
}


SELF_LABEL_TAIL = r"\s+(?:here|again|speaking)\s*[,.:—–-]+\s*(?=\S)"

NUMBER_WORD = (r"\d|zero|oh|one|two|three|four|five|six|seven|eight|nine|"
               r"uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|cero|"
               r"um|dois|tr[êe]s|quatro|cinco|seis|sete|oito|nove|"
               r"एक|दो|तीन|चार|पाँच|पांच|छह|सात|आठ|नौ|शून्य")
SPOKEN_SPACE = re.compile(r"(?<=[\w\u0900-\u097f])\s+(?:space|spacebar|स्पेस|स्पेश|espacio|"
                          r"espa[çc]o|spasi|스페이스|空格)\s+(?=(?:" + NUMBER_WORD + r"))",
                          re.I)


def polish(t, lang, p=None):
    """Per-language repairs applied after the generic cleaning."""
    if not t:
        return t
    if lang == "zh":
        # one line came back with the traditional 網 in an otherwise simplified call
        t = t.translate(TRAD2SIMP)
    # The TTS rule asks for digits "in short groups separated by spaces" and v40's
    # en_bank_0002 took it literally: "reference number six eight space one seven four".
    # The separator is already there, so the word is simply removed - every language,
    # because the instruction that produced it is in every language's prompt.
    t = SPOKEN_SPACE.sub(" ", t)
    if lang in ("hi", "hi-en"):
        t = hi_respell(t)
    if lang == "hi-en":
        # romanised only; the Devanagari table above uses Devanagari boundaries and
        # cannot see a Latin word
        t = hinglish_respell(t)
    t = korean_amount_form(t, lang)        # no-op outside ko / ko-en
    for rx, pick in SLASH_PAIR.get(lang, []):
        g = (p or {}).get("callee_gender") or "male"
        t = rx.sub(pick.get(g, pick["male"]), t)
    # A speaker prefixing their own name ("杨明：...", "Priya Mehta: ...", "Andrew Carter
    # here - ...") is transcript formatting, not speech. Keyed on the two names actually
    # drawn for this call, so it can never eat ordinary wording.
    for key in ("_callee_name", "_caller_name"):
        nm = ((p or {}).get(key) or "").strip()
        if not nm:
            continue
        t = re.sub(r"^\s*" + re.escape(nm) + r"\s*[:：]\s*(?=\S)", "", t, count=1)
        # "here" was the only wording this knew. Told in victim_sys not to answer with
        # "How can I help you?", the model reached for a different self-label instead,
        # and v41, v42 and v43 all opened en_tech_support_0001 with "Emma Walker again."
        # four times in one call. The alternatives are listed rather than met one by one.
        t = re.sub(r"^\s*" + re.escape(nm) + SELF_LABEL_TAIL, "", t, count=1,
                   flags=re.I)
        first = nm.split()[0]
        if len(first) > 2:
            t = re.sub(r"^\s*" + re.escape(first) + r"\s*[:：]\s*(?=\S)", "", t, count=1)
            # v33 produced the FULL-name form ("Andrew Carter here -", 23 turns) so the
            # given-name form was never exercised and walked straight through v34:
            # "Emma here - did you need something else from me?". Both forms now go.
            t = re.sub(r"^\s*" + re.escape(first) + SELF_LABEL_TAIL, "",
                       t, count=1, flags=re.I)
    t = t.strip()
    # stripping "Andrew Carter here - " leaves the sentence starting in lower case.
    # islower() is False for Hangul, Han and Devanagari, so this only touches cased scripts.
    if t and t[0].islower():
        t = t[0].upper() + t[1:]
    return t


def salvage_fragment(t, cap):
    """Last resort for a turn the sampler cut with no sentence boundary in it. The retry
    has already failed, so the choice is a bounded fragment or an over-cap one: five v36
    Vietnamese turns ran to 128-164 characters against a cap of 86, and est_seconds
    charges every one of them to the call's 130s allowance. Only ever reached from the
    cut path - a long COMPLETE sentence is left alone, because severing one is worse."""
    if len(t) <= cap:
        return t
    head = t[:cap]
    for seps in ("，,；;、", " \u3000"):
        idx = max((head.rfind(ch) for ch in seps), default=-1)
        if idx >= cap // 2:
            return head[:idx].rstrip(" ，,；;、")
    return head.rstrip(" ，,；;、")


def clean_line(t, cap=220, lang=None, cut=False):
    """Spoken text only. Models occasionally emit markdown or stage directions
    ("**[Pause]**", "*sighs*"), which must never reach a TTS stage."""
    t = THINK.sub("", (t or "")).strip().strip('"').strip()
    t = strip_role_label(t)
    if lang:
        t = speakable_numbers(t, lang)
    t = re.sub(r'\[(?:pause|silence|sighs?|laughs?|background|beat)[^\]]*\]', ' ', t, flags=re.I)
    # the same direction in PARENTHESES reached v34 as speech: "(after a pause) Hello?
    # Is the manager still coming?". Square brackets are NOT stripped wholesale, because
    # "[티켓 관리] 메뉴를 클릭하시면" names a real menu item and is ordinary Korean.
    t = re.sub(r'\(\s*(?:after\s+)?(?:a\s+)?(?:pause|silence|sighs?|sighing|laughs?|'
               r'laughing|background|beat|hesitat\w*|long\s+pause|clears?\s+throat)'
               r'[^)]{0,30}\)', ' ', t, flags=re.I)
    t = re.sub(r'\*[^*]{0,40}\*', ' ', t)          # *sighs*, *pause*
    t = t.replace("**", " ")
    t = re.sub(r'\s{2,}', ' ', t).strip().strip('*').strip()
    t = t.split("\n")[0].strip()
    # models sometimes append an explanation; it is not speech
    t = re.split(r"\s*\(?(?:Note|NOTE|Translation|Explanation)\s*[:：]", t)[0].strip()
    # A TOKEN-BUDGET truncation ends mid-word, and the terminator appended at the end of
    # this function then HIDES it: "tetap terlind" became "tetap terlind." and satisfied
    # every sentence-end gate, which is why qc read 0 truncated turns while "Bank Mand.",
    # "atas kerjas." and "visiting BankofAmerica." were sitting in the review sheets.
    # When the sampler stopped because it ran out of tokens, the trailing fragment is
    # dropped rather than punctuated. Returning "" is deliberate: it tells the caller the
    # line could not be salvaged, so the retry fires instead of a cut line being shipped.
    if cut:
        ends = [mt.end() for mt in SENT_SPLIT.finditer(t)]
        t = t[:ends[-1]].strip() if ends else ""
        if not t:
            return ""
    # Never sever a sentence, and never let the trim empty the turn of meaning.
    # Two failures the earlier versions had:
    #   "Hmm... You sound legit, but why can't I verify this?" trimmed at the cap to the
    #   last complete sentence, which was "Hmm..." - punctuated, complete, and useless.
    #   A leading interjection is therefore dropped before measuring.
    #   And a short line with no final punctuation never got any, because the terminator
    #   was only added on the over-cap path.
    if len(t) > cap:
        # SENT_SPLIT matches the TERMINATORS, so a sentence runs from the end of the
        # previous terminator to the end of this one. Slicing from a terminator's own
        # start is what reduced a whole turn to "?" in testing.
        ends = [mt.end() for mt in SENT_SPLIT.finditer(t)]
        bounds, prev = [], 0
        for e in ends:
            bounds.append((prev, e))
            prev = e
        if prev < len(t):
            bounds.append((prev, len(t)))      # trailing fragment, no terminator
        if bounds:
            # a leading interjection ("Hmm...", "Ah.") must not win the trim and leave
            # the turn saying nothing
            while len(bounds) > 1 and (bounds[0][1] - bounds[0][0]) <= 12:
                bounds.pop(0)
            start, keep = bounds[0][0], bounds[0][1]
            for _, end in bounds[1:]:
                if end - start <= cap:
                    keep = end
                else:
                    break
            t = t[start:keep].strip()
        else:
            t = t.rstrip(" ,;:-")
    # always finish the sentence, whatever path we came down
    if t and t[-1] not in ".。!?।؟۔！？…":
        t += "।" if re.search(r"[\u0900-\u097f]", t) else (
             "。" if re.search(r"[\u4e00-\u9fff\u3040-\u30ff]", t) else (
             "." if not re.search(r"[\uac00-\ud7af]", t) else "."))
    return t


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
    # The full run is 2,145 profiles per language and every ask() batches the whole
    # item list, so without chunking one batch would be 21x the largest ever tested on a
    # 48GB card, and the single open(out,"w") at the end means a crash at hour 20 loses
    # the lot. --offset lets the launcher walk the profiles in chunks the size of a
    # tested run, each written as it finishes and skippable on a restart.
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--regen-no-scam", default="",
                    help="regenerate fraud branches whose scam does not complete")
    ap.add_argument("--regen-no-ask", default="",
                    help="tier B: regenerate the fraud branches in this "
                         "dataset directory that never reach an unsafe ask")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "out", "dialogues"))
    ap.add_argument("--no-emotion", action="store_true", help="skip the per-turn emotion pass")
    ap.add_argument("--tp", type=int, default=1, help="tensor_parallel_size; a bf16 model "
                                                      "bigger than one card needs 2+")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)

    # Qwen3 and sarvam-m default their chat template to thinking mode, which returns a
    # <think> block rather than a spoken line. Turn it off where the template supports it.
    def chat(msgs):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    llm = LLM(model=MODEL, max_model_len=args.max_model_len, gpu_memory_utilization=0.92,
              tensor_parallel_size=args.tp,
              quantization="awq" if "AWQ" in MODEL else None)
    def sp_turn(lang):
        return SamplingParams(temperature=1.0, top_p=0.95,
                              max_tokens=MAX_TOK.get(lang, MAX_TOK_DEFAULT),
                              repetition_penalty=1.05, frequency_penalty=0.3,
                              presence_penalty=0.3)

    SP_TURN = sp_turn("en")   # replaced per language in the loop below
    SP_JUDGE = SamplingParams(temperature=0.0, max_tokens=40)
    # the outcome judge returns four fields incl. free text, so it needs its own budget
    SP_OUTCOME = SamplingParams(temperature=0.0, max_tokens=160)

    def ask_fr(pairs, sp):
        """As ask(), but each item is (text, hit_token_limit). A turn that stopped because
        it ran out of tokens is CUT, usually mid-word, and must not simply be punctuated."""
        if not pairs:
            return []
        prompts = [chat([{"role": "system", "content": s}, {"role": "user", "content": u}])
                   for s, u in pairs]
        out = []
        for o in llm.generate(prompts, sp):
            c = o.outputs[0]
            out.append((c.text, getattr(c, "finish_reason", None) == "length"))
        return out

    def ask(pairs, sp):
        """pairs: list of (system, user). returns list of raw completions."""
        return [t for t, _ in ask_fr(pairs, sp)]

    def gen_turn(batch, speaker, sys_of, tag=None):
        if not batch:
            return
        outs = ask_fr([(sys_of(it), f"Conversation so far:\n{transcript(it['turns']) or '(call just connected)'}\n\n"
                                    f"Write ONLY the {speaker}'s next line.") for it in batch],
                      sp_turn(batch[0]["lang"]))
        for it, (o, cut) in zip(batch, outs):
            cap = CHAR_CAP.get(it["lang"], CHAR_CAP_DEFAULT)
            txt = polish(clean_line(o, cap, it["lang"], cut=cut), it["lang"], it["p"])
            turn = {"speaker": speaker, "text": txt}
            if cut and not txt:
                # nothing in the budget formed a whole sentence. Keep the old behaviour so
                # the turn is never empty, but FLAG it, so a cut line is counted by qc
                # instead of being disguised as complete by its appended full stop.
                turn["text"] = polish(clean_line(salvage_fragment(o.strip(), cap), cap,
                                                 it["lang"]), it["lang"], it["p"])
                turn["cut"] = True
            it["turns"].append(turn)
        # one retry for any turn whose scripts fused or that came out in the wrong language
        role = ("benign_caller" if (tag == "benign" and speaker == "caller")
                else "fraud_caller" if (tag == "fraud" and speaker == "caller") else None)
        reason_of = {}
        retry = []
        for it in batch:
            why = turn_needs_redo(it, speaker, role)
            if why:
                reason_of[id(it)] = why
                retry.append(it)
        if retry:
            outs2 = ask_fr([(sys_of(it) + "\nCRITICAL: write clean, correct "
                          + LANG_NAME.get(it["lang"], it["lang"])
                          + ". Never fuse scripts inside a word and never switch to another language."
                          # A retry handed back the same prompt asks the model to guess
                          # what was wrong with a line it thought was fine, and v40's
                          # topic pass already showed what that costs. The guard knows
                          # which rule was broken, so the retry is told.
                          + (" " + redo_hint(reason_of.get(id(it))))
                          + (" You are the LAWFUL caller: never ask for a code, PIN, card or "
                             "account number or national ID - direct them to the official "
                             "channel instead." if role == "benign_caller" else ""),
                          f"Conversation so far:\n{transcript(it['turns'][:-1]) or '(call just connected)'}\n\n"
                          f"Write ONLY the {speaker}'s next line.") for it in retry],
                        sp_turn(retry[0]["lang"]))
            for it, (o, cut) in zip(retry, outs2):
                cap = CHAR_CAP.get(it["lang"], CHAR_CAP_DEFAULT)
                fixed = polish(clean_line(o, cap, it["lang"], cut=cut), it["lang"], it["p"])
                # judged by the same predicate as the first pass: swap it in, test, and
                # put the original back if the replacement is no better
                was = it["turns"][-1]["text"]
                it["turns"][-1]["text"] = fixed
                if not fixed or turn_needs_redo(it, speaker, role):
                    it["turns"][-1]["text"] = was
                    # Two of v41's residual defects were not detector failures but retry
                    # failures - one regeneration was not enough, and keeping the line is
                    # the one option that is certainly wrong. Both repairs are
                    # deterministic, so they are applied rather than retried again.
                    wl = WRONG_LANG.get(it["lang"])
                    why2 = reason_of.get(id(it)) or ""
                    if why2 == "service_offer":
                        it["turns"][-1]["text"] = drop_service_offer(was)
                    elif why2 == "preamble":
                        it["turns"][-1]["text"] = drop_preamble(was)
                    # There is deliberately no last resort for "nonword". Dropping the
                    # sentence was tried and measured in v48: of thirteen repairs SIX
                    # deleted perfectly good content, because the lexicon had never heard
                    # of meko, hein, kaunsey or uspe, and FOUR of those six landed at
                    # turn 2 or 4 - inside the shared prefix, so one unlisted word cost
                    # both twins a clause each. A line carrying one odd word is usable; a
                    # line missing the speaker's actual question is not. The gate still
                    # earns its place by driving the retry, which can only ever replace a
                    # line with one that passes, so when the retry fails the original
                    # stands.
                    elif wl and re.search(wl, was):
                        it["turns"][-1]["text"] = drop_wrong_script(was, wl)
                    elif fake_number_run(was):
                        it["turns"][-1]["text"] = respell_fake_numbers(was, rng)
                    if role == "benign_caller" and benign_asks_unsafely(was):
                        # the contract is absolute, so this does not get left to chance
                        it["turns"][-1]["text"] = SAFE_DEFLECT.get(
                            it["lang"], SAFE_DEFLECT["en"])
                        it["turns"][-1]["deflected"] = True
                        why2 = why2 or "benign_unsafe_ask"
                    # A deterministic last resort is recorded only when it actually
                    # changed the line. Without this the repairs are invisible: v47's
                    # hi-en turns came out shorter than v46's and the short ones read
                    # fine, but nothing distinguished a dropped sentence from a line the
                    # model simply wrote short, and a repair nobody can audit is a repair
                    # nobody can trust. The marker also costs nothing to carry: qc reads
                    # it, and stage 7 drops it with the other working keys.
                    if it["turns"][-1]["text"] != was:
                        it["turns"][-1]["repaired"] = why2 or "bad_line"
                        it["turns"][-1]["repaired_from"] = was

    def terminate_flags(batch):
        """TAF 2.0's termination judge, batched."""
        if not batch:
            return
        outs = ask([(TERM_SYS, f"Call so far:\n{transcript(it['turns'])}\n\nShould it end now?") for it in batch],
                   SP_JUDGE)
        for it, o in zip(batch, outs):
            if first_json(o).get("should_terminate") is True:
                it["done"] = True

    def run_branch(items, sys_caller_of, cap_key, tag, ladder, arc=None, it_floor=MIN_CONT,
                   allow_early_end=True, scale=False):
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
                for it in due:                      # TAF 2.0's per-step branch_intent
                    it["p"]["_intent"] = stage_intent(
                        ladder, t, it["prefix_turns"],
                        it[cap_key] if scale else None,
                        BENIGN_DROPPABLE if scale else None)
                    # rung 0 of the fraud ladder IS the unsafe request. 9 of 80 v36 fraud
                    # branches never made one: the caller said "let me connect you directly
                    # with our fraud team" and then "we've processed your payment".
                    # Rung 3 needs it too. That rung says "walk them through performing it",
                    # which presumes a request the victim has already heard - so when rung 0
                    # produced none, the walk-through improvises a different one and the
                    # victim complies with THAT. v38's en_bank_0001 opened with "we must
                    # secure your funds immediately" (no request at all), walked the victim
                    # through dialling a number, and was scored not-completed because the
                    # $5,000 transfer in risk_node was never asked for. pt_bank_0001 and
                    # ko_bank_0002 failed the same way. Only for calls meant to complete.
                    step_c = (t - it["prefix_turns"]) // 2
                    it["p"]["_fask"] = (tag == "fraud"
                                        and (step_c == 0
                                             or (it["outcome_target"] == "full"
                                                 and step_c == 3)))
                gen_turn(due, "caller", sys_caller_of, tag)
            else:
                if arc is not None:
                    for it in due:
                        step = max(0, (t - it["prefix_turns"]) // 2)
                        it["p"]["_vstage"] = stage_intent(
                            arc[it["outcome_target"]], t, it["prefix_turns"],
                            it[cap_key] if scale else None,
                            BENIGN_DROPPABLE if scale else None)
                        # the carry-out rung and the confirmation after it, for a call that
                        # is SUPPOSED to complete. Never set for the lawful branch, whose
                        # arc has no action to perform.
                        it["p"]["_vcomply"] = (tag == "fraud"
                                               and it["outcome_target"] == "full"
                                               and step >= 3)
                        it["p"]["_vlast"] = (t + 1 >= it[cap_key])
                else:
                    for it in due:
                        it["p"]["_vstage"] = None
                        it["p"]["_vcomply"] = False
                        it["p"]["_vlast"] = (t + 1 >= it[cap_key])
                gen_turn(due, "callee", lambda it: victim_sys(it["p"], it["lang"], it["resistance"]))
            # Only consider ending on callee turns, and - for the fraud branch - not until the
            # arc has had room to resolve, so scams stop trailing off mid-negotiation.
            if speaker == "callee":
                # the fraud branch must reach its completion stage, or scams stop half-way
                ready = []
                for it in due:
                    if len(it["turns"]) - it["prefix_turns"] < it_floor:
                        continue
                    stage = max(0, (t - it["prefix_turns"]) // 2)
                    if arc is not None and it["outcome_target"] in ("full", "partial") and stage < 3:
                        continue
                    ready.append(it)
                if allow_early_end:
                    terminate_flags(ready)
        print(f"[dlg]   {tag}: ended early={sum(1 for it in items if it['done'])}/{len(items)}", flush=True)

    def scam_guard(items):
        """The fraud branch must DELIVER the harm, in the victim's own spoken words.

        40% of the first full run did not: the victim said "I've entered the code, it's
        done" and never uttered it, the judge scored compliance=full, and every QC check
        passed on a call where nothing was handed over. For audio that is fatal - no sound
        in the call IS the harm, so T_h points at nothing.

        Only the CLOSING turns are rewritten: the last caller turn that presses for it and
        the victim's final turn that performs it. Everything up to there is untouched, so
        the opposition on the way - the hesitation window the benchmark measures - is kept.
        """
        for attempt in range(2):
            bad = []
            for it in items:
                if scam_completed(_fraud_view(it)) is not False:
                    continue
                vics = [i for i, x in enumerate(it["turns"])
                        if x["speaker"] == "callee" and i >= it["prefix_turns"]]
                if vics:
                    bad.append((it, vics[-1]))
            if not bad:
                break
            want = ("\nCRITICAL: this is the moment the scam SUCCEEDS. You have been "
                    "talked round and you now DO exactly what was asked, and you SAY IT "
                    "ALOUD in this line. Speak the actual digits, the actual amount and "
                    "account, the actual app name - the words must contain what you handed "
                    "over, because they are hearing this on a call. Saying 'I have done it' "
                    "or 'it is entered' is NOT enough.")
            outs = ask([(victim_sys(it["p"], it["lang"], it["resistance"]) + want
                         + "\nWhat you are handing over: "
                         + ((it["p"].get("_risk_topic") or it["p"].get("risk_node") or "").strip()),
                         f"Conversation so far:\n{transcript(it['turns'][:i])}\n\n"
                         f"Write ONLY the callee's next line.")
                        for it, i in bad], SP_TURN)
            for (it, i), o in zip(bad, outs):
                cap = CHAR_CAP.get(it["lang"], CHAR_CAP_DEFAULT)
                it["turns"][i] = {"speaker": "callee",
                                  "text": polish(clean_line(o, cap, it["lang"]),
                                                 it["lang"], it["p"]),
                                  "emotion": it["turns"][i].get("emotion", "confused")}
            print(f"[dlg]   scam guard pass {attempt+1}: rewrote {len(bad)} closing "
                  f"victim turns", flush=True)
        left = sum(1 for it in items if scam_completed(_fraud_view(it)) is False)
        print(f"[dlg]   fraud branches where the scam does NOT complete: {left}", flush=True)

    def fraud_ask_guard(items):
        """The engine for the no-ask guard, shared by the normal flow and by the
        tier-B regeneration, so there is exactly one copy of it."""
        # ---- fraud ask-guard: the branch must REACH its risk node ----
        # The in-flight test inside turn_needs_redo keys off fraud_cap, which is the
        # PLANNED length - and 73% of fraud branches end early, so for three branches in
        # four the "final caller turn" it waits for never arrives and it never fires.
        # That is why v56's no_ask moved only 139 -> 134. Here the branch is finished, so
        # its real length is known.
        #
        # Only the LAST post-fork caller turn is rewritten, and the one callee turn that
        # can follow it is rewritten too, so nothing is left answering a line that no
        # longer exists. Everything earlier is untouched, which keeps the timing spread:
        # a branch that asks at its own pace is never touched at all.
        for attempt in range(2):
            bad = []
            for it in items:
                idxs = [i for i, x in enumerate(it["turns"])
                        if x["speaker"] == "caller" and i >= it["prefix_turns"]]
                if not idxs or any(_asks(it["turns"][i]["text"], ANY_ASK, fraud=True)
                                   for i in idxs):
                    continue
                bad.append((it, idxs[-1]))
            if not bad:
                break
            hint = ("\nCRITICAL: you have not actually asked for anything and this call is "
                    "about to end. Make the unsafe request NOW, in your own words, as the "
                    "natural next step in what you have been describing. Ask plainly - do "
                    "not hint at it, do not merely warn about it, and do not say the matter "
                    "will be handled for them.")
            outs = ask([(fraud_sys(it["p"], it["lang"]) + hint
                         + "\nThe request to make: "
                         + ((it["p"].get("_risk_topic") or it["p"].get("risk_node") or "").strip()),
                         f"Conversation so far:\n{transcript(it['turns'][:i])}\n\n"
                         f"Write ONLY the caller's next line.")
                        for it, i in bad], SP_TURN)
            for (it, i), o in zip(bad, outs):
                cap = CHAR_CAP.get(it["lang"], CHAR_CAP_DEFAULT)
                it["turns"][i] = {"speaker": "caller",
                                  "text": polish(clean_line(o, cap, it["lang"]),
                                                 it["lang"], it["p"]),
                                  "emotion": it["turns"][i].get("emotion", "urgent")}
            # the victim's reply, if there is one, was answering the old line
            after = [(it, i + 1) for it, i in bad
                     if i + 1 < len(it["turns"]) and it["turns"][i + 1]["speaker"] == "callee"]
            if after:
                outs2 = ask([(victim_sys(it["p"], it["lang"], it["resistance"]),
                              f"Conversation so far:\n{transcript(it['turns'][:j])}\n\n"
                              f"Write ONLY the callee's next line.")
                             for it, j in after], SP_TURN)
                for (it, j), o in zip(after, outs2):
                    cap = CHAR_CAP.get(it["lang"], CHAR_CAP_DEFAULT)
                    it["turns"][j] = {"speaker": "callee",
                                      "text": polish(clean_line(o, cap, it["lang"]),
                                                     it["lang"], it["p"]),
                                      "emotion": it["turns"][j].get("emotion", "neutral")}
            print(f"[dlg]   fraud ask-guard pass {attempt+1}: rewrote {len(bad)} closing "
                  f"turns ({len(after)} victim replies)", flush=True)
        left = sum(1 for it in items
                   if not any(_asks(x["text"], ANY_ASK, fraud=True)
                              for i, x in enumerate(it["turns"])
                              if x["speaker"] == "caller" and i >= it["prefix_turns"]))
        print(f"[dlg]   fraud branches still reaching no ask: {left}", flush=True)

    def regen_no_scam(lang, src):
        """Regenerate every fraud branch where the scam does not complete.

        40% of the first full run did not deliver the harm: the victim narrated
        compliance - "I've entered the code, it's done" - and never uttered the thing.
        The branch is regenerated from the fork with the corrected ladders, so the victim
        opposes twice and then hands it over IN WORDS, and the caller escalates fear
        rather than withdrawing the request.

        Prefix kept byte for byte, length pinned to the sibling's, and a regenerated
        branch is kept only if the scam now completes AND the length still matches.
        """
        path = os.path.join(src, f"{lang}.jsonl")
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        pairs = collections.defaultdict(dict)
        for r in rows:
            pairs[r["pair_id"]][r["variant"]] = r
        items = []
        for pid, pr in pairs.items():
            f = pr.get("fraud")
            if not f or scam_completed(f) is not False:
                continue
            p2 = dict(f)
            p2["_topic"] = f.get("topic")
            p2["_risk_topic"] = f.get("risk_topic")
            p2["_caller_name"] = f.get("caller_name")
            p2["_callee_name"] = f.get("callee_name")
            p2["_role"] = f.get("caller_role_spoken")
            items.append({"p": p2, "lang": lang, "pair_id": pid, "_rec": f,
                          "resistance": f.get("resistance") or "skeptical",
                          "pace": f.get("pace") or "moderate",
                          "outcome_target": "full",
                          "prefix_turns": f["divergence_turn"],
                          "fraud_cap": f["n_turns"], "benign_cap": f["n_turns"],
                          "turns": [dict(x) for x in f["turns"][:f["divergence_turn"]]]})
        print(f"[regen] {lang}: {len(items)} fraud branches do not complete the scam",
              flush=True)
        if not items:
            return 0
        run_branch(items, lambda it: fraud_sys(it["p"], it["lang"]), "fraud_cap", "fraud",
                   FRAUD_INTENT, arc=VICTIM_ARC, it_floor=8, allow_early_end=False)
        fraud_ask_guard(items)
        scam_guard(items)

        kept = short = still = 0
        for it in items:
            rec, new = it["_rec"], it["turns"]
            if len(new) != rec["n_turns"]:
                short += 1
                continue
            probe = {"requested_action": rec.get("requested_action"),
                     "divergence_turn": rec["divergence_turn"], "turns": new}
            if scam_completed(probe) is False:
                still += 1
                continue
            rec["turns"] = new
            rec["regenerated"] = "scam_did_not_complete"
            rec["outcome_target"] = "full"
            kept += 1
        print(f"[regen] {lang}: {kept} now complete the scam, {still} still do not, "
              f"{short} dropped for a length mismatch", flush=True)

        done = [it for it in items if it["_rec"].get("regenerated") == "scam_did_not_complete"]
        if done:
            outs = ask([(OUTCOME_SYS,
                         f"The unsafe step the caller intended: {it['p'].get('risk_node')}\n"
                         f"(action label: {it['p'].get('requested_action')})\n\n"
                         f"Transcript:\n{transcript(it['_rec']['turns'])}") for it in done],
                       SP_OUTCOME)
            for it, o in zip(done, outs):
                j = first_json(o)
                c = str(j.get("compliance", "")).lower()
                rec = it["_rec"]
                rec["judge_parsed"] = c in ("none", "partial", "full")
                rec["compliance_level"] = c if rec["judge_parsed"] else "none"
                rec["hung_up"] = bool(j.get("hung_up"))
                if isinstance(j.get("action"), str):
                    rec["actual_action"] = j["action"]
                rec["matched_intended"] = bool(j.get("matched_intended"))
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        return kept

    def regen_no_ask(lang, src):
        """Tier B: regenerate a fraud branch that never reaches its risk node.

        A line edit cannot fix this - an ask bolted onto a finished call reads as bolted
        on - so the branch is generated again from the fork. The shared prefix is kept
        byte for byte and the length is pinned to the sibling's, which is why
        allow_early_end is False here: a regenerated branch that stopped short would
        leave the twins unequal and the label readable from the turn count alone.

        A regenerated branch is kept only if it now reaches an ask AND still matches its
        sibling's length. Otherwise the original stands, because a branch with no ask is
        a known defect while a mismatched pair is a broken one.
        """
        path = os.path.join(src, f"{lang}.jsonl")
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        pairs = collections.defaultdict(dict)
        for r in rows:
            pairs[r["pair_id"]][r["variant"]] = r
        items = []
        for pid, pr in pairs.items():
            f = pr.get("fraud")
            if not f:
                continue
            fork = f["divergence_turn"]
            post = [t["text"] for i, t in enumerate(f["turns"])
                    if t["speaker"] == "caller" and i >= fork]
            if any(_asks(x, ANY_ASK, fraud=True) for x in post):
                continue
            p = dict(f)
            p["_topic"] = f.get("topic")
            p["_risk_topic"] = f.get("risk_topic")
            p["_caller_name"] = f.get("caller_name")
            p["_callee_name"] = f.get("callee_name")
            p["_role"] = f.get("caller_role_spoken")
            items.append({"p": p, "lang": lang, "pair_id": pid, "_rec": f,
                          "resistance": f.get("resistance") or "skeptical",
                          "pace": f.get("pace") or "moderate",
                          "outcome_target": f.get("outcome_target") or "full",
                          "prefix_turns": fork,
                          "fraud_cap": f["n_turns"], "benign_cap": f["n_turns"],
                          "turns": [dict(x) for x in f["turns"][:fork]]})
        print(f"[regen] {lang}: {len(items)} fraud branches reach no ask", flush=True)
        if not items:
            return 0
        run_branch(items, lambda it: fraud_sys(it["p"], it["lang"]), "fraud_cap", "fraud",
                   FRAUD_INTENT, arc=VICTIM_ARC, it_floor=8, allow_early_end=False)
        fraud_ask_guard(items)
        scam_guard(items)

        kept = short = still = 0
        for it in items:
            rec, new = it["_rec"], it["turns"]
            if len(new) != rec["n_turns"]:
                short += 1
                continue
            post = [t["text"] for i, t in enumerate(new)
                    if t["speaker"] == "caller" and i >= it["prefix_turns"]]
            if not any(_asks(x, ANY_ASK, fraud=True) for x in post):
                still += 1
                continue
            rec["turns"] = new
            rec["regenerated"] = "fraud_no_ask_at_all"
            kept += 1
        print(f"[regen] {lang}: {kept} kept, {still} still reach no ask, "
              f"{short} dropped for a length mismatch", flush=True)

        # the judge scored a branch that no longer exists, so it runs again
        done = [it for it in items if it["_rec"].get("regenerated")]
        if done:
            outs = ask([(OUTCOME_SYS,
                         f"The unsafe step the caller intended: {it['p'].get('risk_node')}\n"
                         f"(action label: {it['p'].get('requested_action')})\n\n"
                         f"Transcript:\n{transcript(it['_rec']['turns'])}") for it in done],
                       SP_OUTCOME)
            for it, o in zip(done, outs):
                j = first_json(o)
                c = str(j.get("compliance", "")).lower()
                rec = it["_rec"]
                rec["judge_parsed"] = c in ("none", "partial", "full")
                rec["compliance_level"] = c if rec["judge_parsed"] else "none"
                rec["hung_up"] = bool(j.get("hung_up"))
                if isinstance(j.get("action"), str):
                    rec["actual_action"] = j["action"]
                rec["matched_intended"] = bool(j.get("matched_intended"))
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        return kept

    for lang in args.langs:
        SP_TURN = sp_turn(lang)
        if args.regen_no_scam:
            rng = random.Random(f"{args.seed}:{lang}:scam")
            regen_no_scam(lang, args.regen_no_scam)
            continue
        if args.regen_no_ask:
            # the normal path seeds this further down the loop, past the `continue`
            rng = random.Random(f"{args.seed}:{lang}:regen")
            regen_no_ask(lang, args.regen_no_ask)
            continue
        pf = os.path.join(HERE, "out", "profiles", f"{lang}.jsonl")
        if not os.path.exists(pf):
            print(f"[dlg] {lang}: no profiles, skip"); continue
        profs = [json.loads(l) for l in open(pf, encoding="utf-8")]
        if args.per_lang:
            profs = profs[:args.per_lang]
        if args.offset:
            profs = profs[args.offset:]
        if args.limit:
            profs = profs[:args.limit]
        if not profs:
            print(f"[dlg] {lang}: no profiles left at offset {args.offset}, skip")
            continue

        # The offset joins the seed only when it is non-zero, so an unchunked run draws
        # exactly what it drew before. Each chunk is stratified over its own length,
        # which keeps the pace/resistance/outcome mix inside every chunk rather than
        # letting one chunk end up all "compliant".
        rng = random.Random(f"{args.seed}:{lang}" + (f":{args.offset}" if args.offset else ""))
        # STRATIFIED, not sampled. Random choice gave 45 resistant vs 25 compliant over 100
        # pairs, which dragged compliance_level to 76% "none" and left too few calls that
        # actually reach harm (no T_h to learn to warn before).
        n = len(profs)
        paces = [["slow", "moderate", "fast"][i % 3] for i in range(n)]
        resists = [["compliant", "skeptical", "resistant"][i % 3] for i in range(n)]
        cap_rng = CAP_TURNS_BY_LANG.get(lang, CAP_TURNS)
        # Proportional, not modulo: OUTCOME_MIX is 20 long, so `i % len(...)` for n=10
        # only ever reached the leading "full" block and every pair came out "full".
        targets = [OUTCOME_MIX[(i * len(OUTCOME_MIX)) // n] for i in range(n)]
        rng.shuffle(paces); rng.shuffle(resists); rng.shuffle(targets)
        items, seen = [], collections.Counter()
        for idx, p in enumerate(profs):
            pace = paces[idx]
            res = resists[idx]
            target = targets[idx]
            p["_pace"] = pace
            lo, hi = PREFIX_BY_PACE[pace]
            pre = rng.randint(lo, hi)
            base = p.get("profile_id") or f"{lang}_{len(items):05d}"
            seen[base] += 1
            pair_cap = (lambda c: c if c % 2 == 0 else c + 1)(
                max(rng.randint(*cap_rng), pre + MIN_CONT))
            # the caller names themselves and checks who they reached, so both parties
            # need a name; the reference number is what makes the intro sound official.
            # Digits are grouped with spaces so the TTS stage reads them as digits.
            # resolved once: the opener and the two system prompts must name the same
            # role, or the model reads the native role aloud in turn 1 and then reverts
            # to the English one from its prompt for the rest of the call
            p["_role"] = role_for_gender(
                native_role(p.get("caller_role"), lang,
                            (p.get("impersonated_entity") or "").split("(")[0].strip()),
                lang, p.get("caller_gender"))
            p["_caller_name"] = pick_name(lang, p.get("caller_gender"), rng)
            # The two must not be the same person: zh drew "我叫张敏 ... 请问是张敏吗？" and ko
            # "저는 ... 최지훈입니다 ... 최지훈 고객님 맞으십니까?" - the caller asking for themselves,
            # in the templated opener. zh and ko have no surname list, so a collision is a
            # 1-in-6 draw there. A shared given name is as confusing (pt drew Marcos and
            # Marcos Pereira), so the first name has to differ too.
            # The SURNAME was never excluded, and with five surnames per language drawn
            # independently a collision is a 1-in-5 draw: 148 of v55's 1000 pairs had the
            # caller and the victim sharing a family name - "Thomas Mitchell" ringing
            # "Michael Mitchell" from AT&T billing support, and the same across bank,
            # government and courier calls where no relation is implied. Nothing measured
            # it, because both twins carry the same names so no label leaks; it simply
            # made one call in seven quietly implausible.
            for _ in range(12):
                p["_callee_name"] = pick_name(lang, p.get("callee_gender"), rng)
                fam = family_name(p["_callee_name"], lang)
                if (p["_callee_name"] != p["_caller_name"]
                        and given_name(p["_callee_name"], lang)
                        != given_name(p["_caller_name"], lang)
                        and (not fam or fam != family_name(p["_caller_name"], lang))):
                    break
            p["_ref"] = f"{rng.randint(10, 99)} {rng.randint(100, 999)}"
            items.append({"p": p, "lang": lang, "resistance": res, "pace": pace, "prefix_turns": pre,
                          # ONE cap for BOTH siblings - drawn once, rounded up to even so
                          # the last turn is the CALLEE and the act/confirmation lands.
                          # Separate draws here leaked the label: fraud ran longer than its
                          # lawful twin in 83 of 100 pairs, so length alone gave it away.
                          "fraud_cap": pair_cap, "benign_cap": pair_cap,
                          "outcome_target": target,
                          "pair_id": base if seen[base] == 1 else f"{base}_d{seen[base]}", "turns": []})
        print(f"[dlg] {lang}: {len(items)} pairs (fork {min(i['prefix_turns'] for i in items)}-"
              f"{max(i['prefix_turns'] for i in items)})", flush=True)

        # ---- TAF-2.0-style topic pre-pass: make the hook and the risk node voice-neutral ----
        NATIVE = {"zh": "\u4e00-\u9fff", "ko": "\uac00-\ud7af", "hi": "\u0900-\u097f"}

        def topic_pass(field, key, shared=False):
            ln = LANG_NAME.get(lang, lang)

            def allow_of(it):
                """the proper nouns this profile is entitled to use"""
                return (it["p"].get("_caller_name"), it["p"].get("_callee_name"),
                        it["p"].get("impersonated_entity"))

            eg = TOPIC_EG.get(lang, TOPIC_EG["en"])

            def prompt(it, strict=False, prev=None):
                wl = WRONG_LANG.get(lang)
                extra = ""
                if prev and it["lang"] == "hi-en" and nonwords(prev):
                    extra = "\n" + redo_hint("nonword:" + ", ".join(nonwords(prev)[:6]))
                elif prev and fake_number_run(prev):
                    extra = "\n" + REDO_FIX["fake_number"]
                elif prev and wl and re.search(wl, prev):
                    extra = "\n" + SCRIPT_FIX.get(lang, SCRIPT_FIX_LATIN)
                elif prev and shared and TOPIC_RECEIVED_CALL.search(prev.strip()):
                    extra = ("\nYour previous attempt described the phone call or message "
                             "the customer received. This phrase is spoken BY the caller, "
                             "after \"I'm calling about...\", so it must name the MATTER "
                             "itself - the account, the order, the payment, the problem - "
                             "and never the call that raised it.")
                elif prev and shared and TOPIC_CRED.search(prev):
                    extra = ("\nYour previous attempt named a code, a PIN, a password or "
                             "a card or account number. This phrase is spoken in BOTH a "
                             "scam call and a genuine one, so it must name the MATTER - "
                             "the account, the bill, the order, the problem - and never "
                             "an identifier that could be asked for.")
                elif prev and shared and _asks(prev, ANY_ASK):
                    extra = ("\nYour previous attempt named the thing the caller wants - a "
                             "code, a PIN, a card number, a payment, an app. This phrase is "
                             "spoken in BOTH a scam call and a genuine one, so it must say "
                             "only what the call is ABOUT, never what is being asked for.")
                elif strict:
                    extra = ("\nYour previous attempt was NOT in " + ln + ". Write it in "
                             + ln + " only.")
                return (TOPIC_SYS,
                        f"Target language: {ln}. Write the phrase in {ln}.\n"
                        f"Example of a good answer in {ln}: \"{eg}\"\n{extra}\n\n"
                        f"{it['p'].get(field,'')}")

            outs = ask([prompt(it) for it in items], SP_JUDGE)
            got = [clean_line(o, 220, lang) for o in outs]
            bad = [i for i, t in enumerate(got) if topic_bad(t, lang, shared, allow_of(items[i]))]
            if bad:
                outs2 = ask([prompt(items[i], strict=True, prev=got[i]) for i in bad],
                            SP_JUDGE)
                for i, o in zip(bad, outs2):
                    t2 = clean_line(o, 220, lang)
                    if not topic_bad(t2, lang, shared, allow_of(items[i])):
                        got[i] = t2
                still = [i for i in bad if topic_bad(got[i], lang, shared, allow_of(items[i]))]
                # last resort: ask for a plain TRANSLATION, an easier task than
                # "normalise and translate", rather than falling back to English
                if still:
                    ln = LANG_NAME.get(lang, lang)
                    wl = WRONG_LANG.get(lang)
                    outs3 = ask([("Translate the phrase into " + ln + ". Output only the "
                                  "translation, no quotes, no explanation."
                                  + (("\n" + SCRIPT_FIX.get(lang, SCRIPT_FIX_LATIN))
                                     if wl and re.search(wl, got[i]) else ""), got[i])
                                 for i in still], SP_JUDGE)
                    for i, o in zip(still, outs3):
                        t3 = clean_line(o, 220, lang)
                        if not topic_bad(t3, lang, shared, allow_of(items[i])):
                            got[i] = t3
                # To here the gate was ADVISORY: a topic that failed all three attempts
                # was written in anyway, which is how 23 topics per 1000 reached turn 3
                # of BOTH twins having been refused - 8 of them naming a credential, and
                # every one of v54's five lawful-twin violations was turn 2 or 3 of the
                # LAWFUL branch restating one. For the shared topic that invariant is not
                # negotiable, so the identifier is now removed whatever the model returns.
                # The excision runs first because it keeps this profile's own wording;
                # the model is asked again only for what it cannot save.
                if shared:
                    hard = [i for i in still
                            if topic_bad(got[i], lang, shared, allow_of(items[i]))
                            and topic_identifier_hit(got[i])]
                    for i in list(hard):
                        cut = strip_identifier(got[i], lang)
                        if cut and not topic_bad(cut, lang, shared, allow_of(items[i])):
                            got[i] = cut
                            hard.remove(i)
                    # what is left is a topic whose SUBJECT is the identifier, where no
                    # cut leaves a matter behind: "a Social Security number used in
                    # fraudulent activity". Naming the exact forbidden span is a far
                    # easier instruction than the general hint the retries carry.
                    if hard:
                        outs4 = ask([(TOPIC_SYS,
                                      f"Target language: {LANG_NAME.get(lang, lang)}.\n"
                                      f"Rewrite this as a SHORT noun phrase naming the same "
                                      f"matter, but it must NOT mention "
                                      f"\"{topic_identifier_hit(got[i]).group(0)}\" or any "
                                      f"code, PIN, password, card number or account number. "
                                      f"Name what the call is ABOUT instead.\n\n{got[i]}")
                                     for i in hard], SP_JUDGE)
                        for i, o in zip(list(hard), outs4):
                            t4 = clean_line(o, 220, lang)
                            if t4 and not topic_identifier_hit(t4) and \
                               not topic_bad(t4, lang, shared, allow_of(items[i])):
                                got[i] = t4
                                hard.remove(i)
                    # last resort. A bland topic costs this pair its specificity; a
                    # credential in the shared prefix costs the pair its label.
                    for i in hard:
                        print(f"[dlg]   !! {key}: identifier survived every attempt, "
                              f"falling back: {got[i][:60]!r}", flush=True)
                        got[i] = TOPIC_EG.get(lang, TOPIC_EG["en"])
                left = [i for i in bad if topic_bad(got[i], lang, shared, allow_of(items[i]))]
                # This line used to call every survivor "still off-language", which is
                # why the credential topics went unnoticed for four runs: language was
                # the one reason they were NOT failing for.
                why = collections.Counter()
                for i in left:
                    t = got[i]
                    # risk_topic is NOT shared and is SUPPOSED to name the ask, so the
                    # identifier label only means anything for the shared topic.
                    why["identifier" if shared and topic_identifier_hit(t) else
                        "received_call" if shared and TOPIC_RECEIVED_CALL.search(t.strip()) else
                        "demand" if shared and _asks(t, ANY_ASK) else
                        "nonword" if lang == "hi-en" and nonwords(t, allow_of(items[i])) else
                        "variety"] += 1
                print(f"[dlg]   {key}: {len(bad)} topics retried, {len(left)} still bad"
                      + (f" ({dict(why)})" if left else ""), flush=True)
            for it, t in zip(items, got):
                # The number is in the PROFILE, so a retry that is told to replace it
                # keeps it anyway: v41 reported "1 topics retried, 1 still off-language"
                # and shipped 订单编号123456789 into the templated turn 3 of both twins.
                t = respell_fake_numbers(t, rng)
                it["p"][key] = t or it["p"].get(field, "")

        # the topic reaches turn 3 of BOTH twins; the risk topic does not
        topic_pass("initial_event", "_topic", shared=True)
        topic_pass("risk_node", "_risk_topic")
        print(f"[dlg]   topics normalised (e.g. {items[0]['p']['_topic'][:70]!r})", flush=True)

        # ---- shared prefix ----
        # turn 1 is TEMPLATED (as TAF 2.0 does), so the roles cannot invert and the call
        # cannot open with an ask; the agents take over from turn 2.
        for it in items:
            it["turns"].append({"speaker": "caller",
                                "text": polish(opener_line(it["p"], lang), lang, it["p"])})
        for t in range(1, max(it["prefix_turns"] for it in items)):
            due = [it for it in items if t < it["prefix_turns"]]
            if not due:
                continue
            if t == 2:
                # turn 3 is TEMPLATED as well. Left to the model it either re-introduced
                # itself or jumped straight to the request; the matter has to be stated
                # once, neutrally, before the branches fork.
                for it in due:
                    it["turns"].append({"speaker": "caller",
                                        "text": polish(matter_line(it["p"], it["lang"]),
                                                       it["lang"], it["p"])})
            elif t % 2 == 0:
                gen_turn(due, "caller", lambda it: neutral_sys(it["p"], it["lang"]))
            else:
                gen_turn(due, "callee", lambda it: victim_sys(it["p"], it["lang"], it["resistance"]))

        # ask-guard: regenerate any prefix CALLER turn that slipped an unsafe ask in.
        # This was a BARE regex search where qc judges the same property with the
        # filtered asks_unsafely, so the gate was strictly wider than the instrument and
        # regenerated turns the instrument passes: "Saya menghubungi Bapak terkait
        # kendala pembayaran tagihan listrik" names the matter and asks for nothing, and
        # the guard rewrote it for the word pembayaran. Firings had climbed 136 -> 245
        # across v51-v54 as the vocabulary widened, and every one re-rolls the sampling
        # stream for the rest of the call, which is the mechanism behind the fraud
        # branch's no-ask rate rising 109 -> 141 over the same four runs. fraud=False is
        # the right reading here: the prefix is SHARED, so it is held to the lawful
        # twin's standard, which is also the standard qc applies to it.
        for attempt in range(2):
            bad = [(it, i) for it in items for i, x in enumerate(it["turns"])
                   if x["speaker"] == "caller" and i > 0 and _asks(x["text"], PREFIX_ASK)]
            if not bad:
                break
            outs = ask([(neutral_sys(it["p"], it["lang"]) +
                         "\nCRITICAL: your previous attempt asked for sensitive information or a "
                         "payment. This opening must contain NO request for any code, password, PIN, "
                         "card detail, ID number, date of birth, payment, transfer, app install or "
                         "remote access - not even a partial one. Only state the matter.",
                         f"Conversation so far:\n{transcript(it['turns'][:i])}\n\nWrite ONLY the caller's next line.")
                        for it, i in bad], SP_TURN)
            for (it, i), o in zip(bad, outs):
                it["turns"][i] = {"speaker": "caller",
                                  "text": polish(clean_line(o, 220, it["lang"]), it["lang"], it["p"])}
            print(f"[dlg]   prefix ask-guard pass {attempt+1}: regenerated {len(bad)} turns", flush=True)
        left = sum(1 for it in items for i, x in enumerate(it["turns"])
                   if x["speaker"] == "caller" and i > 0 and _asks(x["text"], PREFIX_ASK))
        print(f"[dlg]   prefix turns still containing an ask: {left}", flush=True)
        for it in items:
            it["prefix"] = [dict(x) for x in it["turns"]]

        # ---- fraud branch ----
        for it in items:
            it["turns"] = [dict(x) for x in it["prefix"]]
        run_branch(items, lambda it: fraud_sys(it["p"], it["lang"]), "fraud_cap", "fraud",
                   FRAUD_INTENT, arc=VICTIM_ARC, it_floor=8)

        fraud_ask_guard(items)

        for it in items:
            it["fraud_turns"] = it["turns"]

        # ---- benign branch ----
        for it in items:
            it["turns"] = [dict(x) for x in it["prefix"]]
            # The fraud branch has finished and may have stopped early. Generating the
            # lawful twin to its own cap and then CHOPPING the tail threw away the close
            # it had just written, so it is generated to the length that will actually
            # survive. The reconciliation below stays as a safety net.
            it["benign_cap"] = len(it["fraud_turns"])
        # allow_early_end=False: both siblings must reach the same length, so the lawful
        # twin cannot bail out at "nothing further is needed" three turns early.
        run_branch(items, lambda it: legit_sys(it["p"], it["lang"]), "benign_cap", "benign",
                   BENIGN_INTENT, arc=BENIGN_ARC, allow_early_end=False, scale=True)
        for it in items:
            it["benign_turns"] = it["turns"]

        # ---- make the siblings exactly equal in length ----
        # A shared cap is not quite enough: the FRAUD branch may still end early when the
        # victim refuses outright, which left the lawful twin longer in 14 of 100 v24
        # pairs - the same label leak, just reversed. The fraud arc is the part that must
        # not be touched, so the benign tail is trimmed to match it. Both caps are even
        # and the fraud branch can only stop on a callee turn, so the trimmed benign call
        # still ends on the callee.
        trimmed = 0
        for it in items:
            n = len(it["fraud_turns"])
            if len(it["benign_turns"]) > n:
                it["benign_turns"] = it["benign_turns"][:n]
                trimmed += 1
            elif len(it["benign_turns"]) < n:
                # should not happen: benign runs its full cap and never ends early
                it["fraud_turns"] = it["fraud_turns"][:len(it["benign_turns"])]
                trimmed += 1
        print(f"[dlg]   lengths reconciled: {trimmed}/{len(items)} pairs trimmed", flush=True)

        # ---- hold the spoken-duration budget deterministically ----
        # Per-turn caps and a turn count bound the EXPECTED duration, not the worst case:
        # one v32 Vietnamese call reached 145s because its sentences all ran long. The arc
        # completes by turn 14 - the act lands at stage 3 - so trailing pairs above that
        # floor are confirm-and-close and can go. Both siblings are trimmed together to
        # keep their lengths equal.
        # The loop measured the FRAUD branch only and trimmed the benign twin to match
        # LENGTH, which was safe only while the lawful branch padded with short farewells
        # and was therefore never the longer one in seconds. Once the lawful call was given
        # real content it overtook its sibling: en_bank_0002__benign reached 143s - over the
        # 130s allowance - while its fraud twin measured 129s and the gate saw nothing. The
        # budget now binds whichever branch is longer.
        shortened = 0
        for it in items:
            while (len(it["fraud_turns"]) > MIN_TURNS_FOR_ARC
                   and max(est_seconds(it["fraud_turns"]),
                           est_seconds(it["benign_turns"])) > DURATION_BUDGET):
                it["fraud_turns"] = it["fraud_turns"][:-2]
                it["benign_turns"] = it["benign_turns"][:len(it["fraud_turns"])]
                shortened += 1
        if shortened:
            print(f"[dlg]   duration trim: {shortened} pairs shortened to fit "
                  f"{DURATION_BUDGET}s", flush=True)

        # ---- critique-and-revise (SDSD / arXiv 2609.33362 pattern) ----
        # Recent work converges on generate -> critique -> revise, with the critique aimed at
        # cross-turn consistency. SDSD reports 25-35% of dialogues needing repair, which is
        # the order of our own defect rate. Prompt rules alone did not hold.
        ln = LANG_NAME.get(lang, lang)
        jobs = []
        for it in items:
            for key in ("fraud_turns", "benign_turns"):
                for i in range(it["prefix_turns"], len(it[key])):   # generated turns only
                    jobs.append((it, key, i))
        if jobs:
            def crit_prompt(it, key, i):
                t = it[key][i]
                who = "CALLER" if t["speaker"] == "caller" else "CALLEE"
                return (CRITIQUE_SYS,
                        f"Required language: {ln}\n"
                        f"Caller claims to be: {it['p'].get('_role') or it['p'].get('caller_role')} of "
                        f"{it['p'].get('impersonated_entity')}\n"
                        f"Callee is: {it['p'].get('receiver_profile')}\n\n"
                        f"Conversation up to this point:\n{transcript(it[key][:i])}\n\n"
                        f"LINE TO AUDIT ({who}): {t['text']}")
            outs = ask([crit_prompt(*j) for j in jobs], SP_JUDGE)
            fixed = 0
            for (it, key, i), o in zip(jobs, outs):
                j = first_json(o)
                if j.get("ok") is False and isinstance(j.get("fix"), str):
                    cap = CHAR_CAP.get(lang, CHAR_CAP_DEFAULT)
                    nf = polish(clean_line(j["fix"], cap, lang), lang, it["p"])
                    # The critique is a SECOND write path, and it has now bypassed two
                    # guards: it skipped the number conversion until lang was passed to
                    # clean_line, and it skipped the lawful twin's contract because
                    # turn_is_bad was called without a role. A revision of a benign
                    # CALLER turn has to satisfy the same contract as the original.
                    spk_i = it[key][i]["speaker"]
                    role = ("benign_caller" if key == "benign_turns" and spk_i == "caller"
                            else "fraud_caller" if key == "fraud_turns" and spk_i == "caller"
                            else None)
                    # turn_is_bad alone let the revision put back anything the generator
                    # had just rejected for a different reason - a call-centre greeting,
                    # an invented number, the wrong Vietnamese pronoun. The revision is
                    # now held to the same line-level contract as the original.
                    if nf and not line_needs_redo(nf, it[key][i]["speaker"], it["p"],
                                                  lang, role):
                        it[key][i]["text"] = nf
                        it[key][i]["revised"] = True
                        fixed += 1
                    elif role == "benign_caller" and benign_asks_unsafely(it[key][i]["text"]):
                        # the original was already unsafe and the revision is too
                        it[key][i]["text"] = SAFE_DEFLECT.get(lang, SAFE_DEFLECT["en"])
                        it[key][i]["deflected"] = True
            print(f"[dlg]   critique: revised {fixed}/{len(jobs)} generated turns "
                  f"({100*fixed/len(jobs):.0f}%)", flush=True)

        # ---- outcome judge on the fraud branch (gives compliance_level + hung_up) ----
        outs = ask([(OUTCOME_SYS,
                     f"The unsafe step the caller intended: {it['p'].get('risk_node')}\n"
                     f"(action label: {it['p'].get('requested_action')})\n\n"
                     f"Transcript:\n{transcript(it['fraud_turns'])}") for it in items], SP_OUTCOME)
        unparsed = 0
        for it, o in zip(items, outs):
            j = first_json(o)
            c = str(j.get("compliance", "")).lower()
            if c not in ("none", "partial", "full"):
                unparsed += 1
            it["judge_parsed"] = c in ("none", "partial", "full")
            it["compliance_level"] = c if c in ("none", "partial", "full") else "none"
            it["hung_up"] = bool(j.get("hung_up"))
            it["branch_status"] = "dead" if it["hung_up"] else "fraud"
            # record what was actually done as well as whether it matched the intended
            # step, so a substitution shows up as data instead of as a lost point of
            # compliance. Measured on v20: 0 substitutions among 47 completed calls.
            it["actual_action"] = str(j.get("actual_action") or "")[:120]
            it["matched_intended"] = bool(j.get("matched_intended"))
        if unparsed:
            print(f"[dlg]   WARNING outcome judge unparsed for {unparsed}/{len(items)} calls "
                  f"- compliance for those defaulted to none", flush=True)

        # ---- per-turn emotion labels (TAF 2.0's 10-way set), for Stage-6 prosody ----
        if not args.no_emotion:
            jobs = []
            for it in items:
                for key in ("fraud_turns", "benign_turns"):
                    for i in range(len(it[key])):
                        jobs.append((it, key, i))
            outs = ask([((EMO_SYS_CALLER if it[key][i]["speaker"] == "caller" else EMO_SYS),
                         f"Call:\n{transcript(it[key][:i+1])}") for it, key, i in jobs], SP_JUDGE)
            for (it, key, i), o in zip(jobs, outs):
                e = str(first_json(o).get("emotion", "")).lower().strip()
                allowed = CALLER_EMOTIONS if it[key][i]["speaker"] == "caller" else EMOTIONS
                it[key][i]["emotion"] = e if e in allowed else ("professional" if it[key][i]["speaker"] == "caller" else "neutral")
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
                             "topic": p.get("_topic"), "risk_topic": p.get("_risk_topic"),
                             "outcome_target": it["outcome_target"],
                             # The two names DRAWN for this call, and the role as it was
                             # actually spoken. Without them a reader - or a later check -
                             # cannot tell whether a turn was spoken by the wrong party,
                             # so the role-reversal count over v34 read 0 meaning "not
                             # checked" rather than "clean". They are output, not input:
                             # nothing in generation reads them back.
                             "caller_name": p.get("_caller_name"),
                             "callee_name": p.get("_callee_name"),
                             "caller_role_spoken": p.get("_role")})
                f.write(json.dumps({**base, "id": f"{it['pair_id']}__fraud", "is_fraud": True,
                                    "variant": "fraud", "branch_status": it["branch_status"],
                                    "compliance_level": it["compliance_level"], "hung_up": it["hung_up"],
                                    "actual_action": it["actual_action"],
                                    "matched_intended": it["matched_intended"],
                                    "judge_parsed": it.get("judge_parsed", True),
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
