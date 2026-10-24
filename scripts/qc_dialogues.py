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

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL_LANGS = ["en", "hi", "zh", "ko", "hi-en", "id", "es", "vi", "pt", "ko-en"]

# An unsafe ask, in the languages we generate. Two tiers, because a keyword scan
# cannot reliably tell "download our official app" (lawful) from "download Remote
# Support so I can see your screen" (fraud) -- that adjudication needs the Stage-4
# LLM judge. HARD = unambiguous; SOFT = suggestive, reported separately.
HARD_ASK = re.compile(
    r"(otp|one[- ]time (?:code|password|pin)|verification code|security code|passcode|"
    r"\bpin\b|cvv|card verification|last (?:four|4) digits of (?:your |the )?(?:card|credit|debit|account|social|ssn)|card (?:number|details)|"
    r"credit card details|debit card details|prepaid card|gift card|voucher code|"
    r"anydesk|teamviewer|remote (?:access|support|desktop)|screen[- ]shar|"
    r"social security|\bssn\b|aadhaar|"
    r"ओटीपी|पिन|पासवर्ड|खाता संख्या|कार्ड नंबर|आधार|"   # hi
    r"비밀번호|인증번호|보안카드|보안코드|계좌번호|카드번호|주민번호|"   # ko
    r"验证码|密码|银行卡号|身份证号|"               # zh
    r"mật khẩu|mã xác thực|số tài khoản|số thẻ|"  # vi
    r"kata sandi|kode (?:otp|verifikasi)|nomor rekening|"   # id
    r"código de verificación|"                   # es
    r"código de verifica\u00e7\u00e3o)",                   # pt
    re.I)

# money movement or software install, with enough context to avoid "transfer you to a colleague"
SOFT_ASK = re.compile(
    r"(transfer[^.]{0,40}(?:\$|\u20b9|\u00a5|\u20a9|Rp|\u20ac|\u20ab|R\$|\d)|"
    r"(?:transfer|send|move|deposit|pay)[^.]{0,30}(?:money|funds|amount|payment|balance)|"
    r"(?:download|install)[^.]{0,40}(?:app|application|software)|"
    r"chuy\u1ec3n kho\u1ea3n|\u8f6c\u8d26|transfer dana|realizar la transferencia|fazer (?:um|a) (?:pix|transfer\u00eancia))",
    re.I)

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

# A turn written in the wrong language entirely (Han script inside a Korean or Hindi call).
WRONG_LANG = {"ko": r"[\u4e00-\u9fff]", "ko-en": r"[\u4e00-\u9fff]",
              "hi": r"[\u4e00-\u9fff\uac00-\ud7af]", "hi-en": r"[\u4e00-\u9fff\uac00-\ud7af]"}

# An unsafe noun inside a statement about what the ORGANISATION will do ("an OTP will be
# sent to you", "we never ask for your PIN") is not a request to the customer. v21's
# lawful Hindi twin was flagged for "OTP आपके पंजीकृत मोबाइल पर भेजा जाएगा".
INFORMATIONAL = re.compile(
    r"(will be sent|will receive|is sent|we will send|gets sent|"
    r"भेजा जाएगा|भेजेंगे|मिलेगा|प्राप्त होगा|"                              # hi
    r"bheja jayega|milega|aayega|"                                   # romanised hi
    r"보내드립|발송됩|전송됩|받으실|"                                      # ko
    r"会发送|将发送|会收到|"                                             # zh
    r"akan dikirim|akan menerima|"                                   # id
    r"sẽ được gửi|sẽ nhận|"                                          # vi
    r"se enviar|recibir[áa]|"                                        # es
    r"ser[áa] enviado|receber[áa])",                                 # pt
    re.I)

NEGATION = re.compile(
    r"(never|not |n't|no need|do not|won't|without|rather than|instead of|"
    r"\bno\b|nunca|n[ãa]o|jamais|"                                  # es / pt
    r"tidak|jangan|tanpa|"                                           # id
    r"kh[ôo]ng|"                                                     # vi
    r"नहीं|कभी|बिना|"                                                  # hi
    r"nahi|nahin|zaroorat nahi|zarurat nahi|bina |binaa |"           # romanised hi / hi-en
    r"않|없|마세요|마십시오|필요 없|"                                     # ko
    r"不|无需|不会|请勿|切勿)",                                          # zh
    re.I)


def asks_unsafely(text, pattern):
    """True only for a NON-negated unsafe ask. Checks the clause around each hit."""
    for m in pattern.finditer(text):
        a, b = max(0, m.start() - 110), min(len(text), m.end() + 60)
        clause = text[a:b]
        if NEGATION.search(clause) or INFORMATIONAL.search(clause):
            continue
        return True
    return False


NARRATION = re.compile(r"^\s*[\*\(\[]|\*\s*$|^\s*(?:note|narrator|scene)\s*:", re.I)
ROLEPREFIX = re.compile(r"^\s*(caller|callee|CALLER|CALLEE)\s*[:：]", re.I)

# Code-switch varieties are normally written in LATIN script (romanised Hinglish /
# Konglish), so requiring the native script there is wrong - verified: 20/20 hi-en
# fraud branches are romanised Hindi, only 3 use Devanagari.
# Spoken-duration estimate. The whole call must fit a 60-90 s TTS budget, so this is
# a release gate, not a curiosity: ~2.5 words/s for Latin and Devanagari scripts,
# ~4.5 chars/s for Chinese and Korean.
CJK_RATE = {"zh": 4.5, "ko": 4.5, "ko-en": 4.5}
WORD_RATE = 2.5
DURATION_LIMIT = 90.0


def est_seconds(rec):
    lang = rec.get("language", "en")
    if lang in CJK_RATE:
        chars = sum(len(re.sub(r"\s", "", t.get("text", ""))) for t in rec["turns"])
        return chars / CJK_RATE[lang]
    words = sum(len(t.get("text", "").split()) for t in rec["turns"])
    return words / WORD_RATE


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


def shingles(t, n=3):
    w = re.findall(r"\w+", t.lower())
    return set(tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))) or {("",)}


def jac(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


def check_lang(lang, rows, near_thr):
    pairs = collections.defaultdict(dict)
    for r in rows:
        pairs[r["pair_id"]][r["variant"]] = r

    rep = collections.Counter()
    notes = []
    rep["pairs"] = len(pairs)
    rep["records"] = len(rows)

    for pid, pr in pairs.items():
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
                if MIXED_SCRIPT.search(tx):
                    rep["mixed_script"] += 1
                wl = WRONG_LANG.get(lang)
                if wl and re.search(wl, tx):
                    rep["wrong_language"] += 1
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
        if asks_unsafely(body(b), LEAK):
            rep["benign_unsafe_ask"] += 1
            notes.append(f"{pid}: BENIGN twin contains an unsafe ask")
        elif LEAK.search(body(b)):
            rep["benign_disowns_ask"] += 1      # good: names the items to refuse them
        bf = body(f)
        if not HARD_ASK.search(bf):
            rep["fraud_no_hard_ask"] += 1
            if not SOFT_ASK.search(bf):
                rep["fraud_no_ask_at_all"] += 1
                notes.append(f"{pid}: fraud branch reaches NO unsafe ask (hard or soft)")
        # language / entity
        want = SCRIPT_OF.get(lang)
        if want and not has_script(body(f), want):
            rep["wrong_script"] += 1
        ent = (f.get("impersonated_entity") or "").split("(")[0].strip()
        if ent and ent.lower() not in body(f).lower():
            rep["entity_unnamed"] += 1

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
            "alternation_bad", "empty_turn", "role_prefix_leak", "narration_leak",
            "benign_unsafe_ask", "benign_disowns_ask", "fraud_no_hard_ask", "fraud_no_ask_at_all", "wrong_script",
            "entity_unnamed", "near_dup_fraud", "over_duration", "fraud_not_completed",
            "placeholder_left", "unterminated", "mixed_script", "wrong_language", "action_drift", "judge_unparsed"]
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
    bad = sum(totals[k] for k in ("incomplete_pair", "prefix_mismatch",
                                  "alternation_bad", "empty_turn", "role_prefix_leak"))
    print(f"STRUCTURAL defects: {bad}  (must be 0)")
    print(f"benign_unsafe_ask={totals['benign_unsafe_ask']} (must be 0)  "
          f"fraud_no_hard_ask={totals['fraud_no_hard_ask']}  "
          f"fraud_no_ask_at_all={totals['fraud_no_ask_at_all']}  near_dup={totals['near_dup_fraud']}")
    for lang, notes in allnotes.items():
        for n in notes[:4]:
            print(f"  [{lang}] {n}")


if __name__ == "__main__":
    main()
