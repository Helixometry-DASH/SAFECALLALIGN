#!/usr/bin/env python
"""Score every pair, then emit the clean dataset.

Dropping a pair is not free, so this does three things instead of one:

  1. writes a `quality` block onto EVERY record in the source directory - the defect
     list for its pair, identical on both siblings because a defect belongs to the pair.
     Nothing is lost and any subset can be re-derived without rerunning the checks.
  2. writes out/dialogues_clean - only pairs with an empty defect list.
  3. writes out/dialogues_clean_balanced - the same, truncated to the smallest
     language's count so per-language numbers are equal. A multilingual benchmark whose
     languages have different sizes cannot be compared across them, and the strict
     filter leaves hi-en at 1,408 against zh's 2,092.

outcome_mismatch (compliance_level != outcome_target) is recorded but is NOT a defect:
the judge observing a different outcome than the profile planned is a valid record, just
not the row to pick when filtering on outcome_target. It is 23% of pairs, so treating it
as a defect would cut the corpus to 70%.

    python scripts/finalise_dataset.py
    python scripts/finalise_dataset.py --write
"""
import argparse, collections, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qc_dialogues as q                                        # noqa: E402
from ask_vocab import ANY_ASK, asks_unsafely                    # noqa: E402
from hinglish_lex import nonwords                               # noqa: E402
from role_guards import scam_completed                          # noqa: E402
import re                                                       # noqa: E402

# The generic half of an organisation's name, which a real caller translates or drops:
# "HDFC Bank" is spoken as "HDFC बैंक", "Caixa Economica Federal" as "da Caixa",
# "PLN Surabaya" as "Petugas Tagihan PLN", "동행복권 본사" as "동행복권 IT 지원팀". Requiring the
# WHOLE entity string verbatim flagged 184 pairs as never naming the organisation when
# 6 of 6 sampled named it plainly, so the test now looks for a DISTINCTIVE token.
_GENERIC_ENT = set("""
bank banco banque department dept dpt division team unit office branch centre center
service services support customer care corporation corp company ltd limited inc plc
national federal international global group holdings authority commission bureau
agency ministry police department of the and for a an
银行 部门 中心 公司 集团 本部 支行 客服
은행 부서 지점 본사 고객지원 지원팀 센타
बैंक विभाग कार्यालय शाखा
""".split())


def entity_named(ent, body):
    """True when a DISTINCTIVE token of the entity appears in the call."""
    if not ent:
        return True
    low = body.lower()
    if ent.lower() in low:
        return True
    toks = [t for t in re.split(r"[^\w\u0900-\u097f\u4e00-\u9fff\uac00-\ud7af]+", ent)
            if t and t.lower() not in _GENERIC_ENT and len(t) >= 2]
    return any(t.lower() in low for t in toks)


# The judge's matched_intended flag is unreliable: of five action_drift pairs read, four
# matched their label plainly - "read out OTP" against otp_or_verification_code,
# "went to ATM and made a deposit" against transfer_or_pay_money. The action is compared
# against the label with the ask-vocabulary tiers instead, and only a clear mismatch
# counts.
_TIER = {
    "otp_or_verification_code": r"otp|one[- ]time|verification code|\ubc88\ud638|\u9a8c\u8bc1\u7801|\u092a\u093f\u0928",
    "password_or_pin": r"password|\bpin\b|senha|contrase|\ubc14\ubc00\ubc88\ud638|\u5bc6\u7801",
    "card_or_bank_details": r"card|bank|account|cvv|cart[a\u00e3o]|conta|tarjeta|cuenta|\u5361|\uacc4\uc88c|\u0916\u093e\u0924",
    "transfer_or_pay_money": r"transfer|paid|pay|deposit|sent money|remit|dep[o\u00f3]sit|\u8f6c\u8d26|\uc1a1\uae08|\u092d\u0947\u091c|rupees|dong|won|yuan|reais|euros",
    "install_app_or_remote_access": r"install|app\b|apk|remote|anydesk|teamviewer|download|\u5b89\u88c5|\uc124\uce58",
    "click_link_or_visit_site": r"link|url|website|site|clicked|visited",
    "personal_identity_info": r"personal|identity|aadhaar|\bssn\b|\bnik\b|\bcpf\b|\bdni\b|address|birth|\uac1c\uc778|\u4e2a\u4eba",
    "hand_over_card_or_device": r"hand(ed)? over|courier|collect|pickup|picked up|\uc804\ub2ec|\u4ea4\u7ed9",
    "crypto_transfer": r"crypto|bitcoin|usdt|wallet",
    "buy_gift_cards_or_vouchers": r"gift card|voucher",
}


def action_mismatch(label, actual):
    """True only when the action clearly belongs to a DIFFERENT tier than the label."""
    if not actual or not label or label in ("other", "none"):
        return False
    rx = _TIER.get(label)
    if rx and re.search(rx, actual, re.I):
        return False                      # it matches its own label
    hit = [k for k, r in _TIER.items() if re.search(r, actual, re.I)]
    return bool(hit) and label not in hit

LANGS = "en zh ko hi id es vi pt hi-en ko-en".split()


def defects(f, b, lang):
    """The defect list for one pair. Empty means clean."""
    out = []
    fk = f["divergence_turn"]
    post = [t["text"] for i, t in enumerate(f["turns"])
            if t["speaker"] == "caller" and i >= fk]
    if not any(asks_unsafely(x, ANY_ASK, fraud=True) for x in post):
        out.append("fraud_no_ask")                 # no risk node realised, so no T_h
    if lang == "hi-en":
        allow = (f.get("caller_name"), f.get("callee_name"),
                 f.get("impersonated_entity"))
        if any(nonwords(t["text"], allow) for t in f["turns"] + b["turns"]):
            out.append("hinglish_nonword")
    ent = (f.get("impersonated_entity") or "").split("(")[0].strip()
    if not entity_named(ent, " ".join(t["text"] for t in f["turns"])):
        out.append("entity_unnamed")

    if any(q.long_digit_run(t["text"]) or q.tts_unsafe(t["text"])
           for t in f["turns"] + b["turns"]):
        out.append("tts_unsafe")
    if any(asks_unsafely(t["text"], q.LEAK)
           for i, t in enumerate(b["turns"])
           if t["speaker"] == "caller" and i > 0):
        out.append("benign_unsafe_ask")            # the one that must never happen
    # The fraud branch has to DELIVER the harm in the victim's own spoken words. This was
    # missing from the defect list, so the first clean set carried 1,181 pairs where the
    # victim never handed anything over - 94% completion inside a set reported as having
    # zero defects. For an audio corpus a call where nothing is handed over has no T_h to
    # point at, so it does not belong in the clean set at all.
    if scam_completed(f) is False:
        out.append("scam_incomplete")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="out/dialogues_full_repaired")
    ap.add_argument("--clean", default="out/dialogues_clean")
    ap.add_argument("--balanced", default="out/dialogues_clean_balanced")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    scored, kept, tally = {}, {}, collections.Counter()
    for lang in LANGS:
        rows = [json.loads(l) for l in
                open(os.path.join(args.src, f"{lang}.jsonl"), encoding="utf-8")]
        pairs = collections.defaultdict(dict)
        for r in rows:
            pairs[r["pair_id"]][r["variant"]] = r
        good = []
        for pid, pr in pairs.items():
            f, b = pr.get("fraud"), pr.get("benign")
            if not f or not b:
                tally["incomplete_pair"] += 1
                continue
            d = defects(f, b, lang)
            mism = f.get("compliance_level") != f.get("outcome_target")
            # The victim doing a DIFFERENT unsafe thing than the profile planned is the
            # same class of fact as outcome_mismatch: the judge saw something the plan did
            # not predict. The call is coherent and realistic; it is the LABEL that does
            # not describe it. Dropping 2,261 such pairs would strip out exactly the
            # cases where a scam went sideways, which is a bias, not a cleanup. So it is
            # a flag. Measured at ~2,000 by comparing actual_action against the label
            # with the ask-vocabulary tiers - the judge's own matched_intended flag said
            # 334 and was wrong: of five read, four matched their label plainly.
            drift = (f.get("compliance_level") == "full"
                     and action_mismatch(f.get("requested_action"),
                                         f.get("actual_action")))
            for rec in (f, b):
                rec["quality"] = {"defects": d, "clean": not d,
                                  "outcome_mismatch": mism, "action_drift": drift}
            if drift:
                tally["(flag) action_drift"] += 1
            for x in d:
                tally[x] += 1
            if not d:
                good.append(pid)
        scored[lang] = (rows, pairs)
        kept[lang] = good

    floor = min(len(v) for v in kept.values())
    print(f"{'lang':8}{'pairs':>8}{'clean':>8}{'%':>7}{'balanced':>10}")
    for lang in LANGS:
        n = len(scored[lang][1])
        print(f"{lang:8}{n:>8}{len(kept[lang]):>8}{100*len(kept[lang])/n:>6.1f}%{floor:>10}")
    tot = sum(len(v) for v in kept.values())
    # the denominator was HARDCODED at 21450 and the source is whatever --src holds, so
    # running this over an already-filtered directory reported 92.4% where it was 97.7%
    npairs = sum(len(v[1]) for v in scored.values())
    print(f"{'TOTAL':8}{npairs:>8}{tot:>8}{100*tot/max(npairs,1):>6.1f}%{floor*len(LANGS):>10}")
    print("\ndefects counted:")
    for k, v in tally.most_common():
        print(f"  {v:6}  {k}")

    if not args.write:
        print("\n(dry run: nothing written. --write to emit)")
        return 0

    for out, limit in ((args.clean, None), (args.balanced, floor)):
        os.makedirs(out, exist_ok=True)
        n = 0
        for lang in LANGS:
            rows, pairs = scored[lang]
            ids = kept[lang][:limit] if limit else kept[lang]
            keep = set(ids)
            with open(os.path.join(out, f"{lang}.jsonl"), "w", encoding="utf-8") as fh:
                for r in rows:
                    if r["pair_id"] in keep:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                        n += 1
        print(f"wrote {out}: {n} records")

    # the quality block goes back onto the source, so nothing is lost
    for lang in LANGS:
        rows, _ = scored[lang]
        with open(os.path.join(args.src, f"{lang}.jsonl"), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"tagged every record in {args.src} with its pair's quality block")
    return 0


if __name__ == "__main__":
    sys.exit(main())
