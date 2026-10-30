#!/usr/bin/env python
"""Normalise requested_action onto the axis D vocabulary in configs/taxonomy.yaml.

The field had drifted badly, and in two different ways:

  SYNONYM DRIFT  136 distinct values across 21,450 profiles where axis D declares 11,
                 and only four of the eleven were ever used. The generator wrote
                 "card_details", "password", "verification_code", "personal_information"
                 and "remote_access" instead of the declared keys, plus 60 profiles of
                 free text in Chinese, Korean and Hindi and a few multi-valued strings
                 like "credential_request / transfer_or_pay_money".

  A MISSING KEY  ~45 profiles are the courier who collects the physical card
                 ("card_pickup", "hand_over_physical_card", "카드 반납", "将卡片交给快递员").
                 card_pickup_courier is a declared fraud_type but axis D has no value for
                 handing an object over, so there was nothing correct to write.
                 hand_over_card_or_device is added, and configs/taxonomy.yaml says so.

requested_action is a LABEL: matched_intended and action_drift are scored against it, so
junk here weakens two counters as well as the dataset.

Only the off-vocabulary values are touched. The 20,203 profiles already carrying a
declared key are left exactly as they are.

"credential_request" (735 profiles, the largest offender) cannot be mapped by its name:
read against the risk_node it is mostly an identity document - a DNI, a CMND, a Medicare
ID - but a real minority is bank details or a password. Those are classified from the
risk_node using the ask-vocabulary tiers, which are already validated over this corpus,
rather than from a fresh keyword list.

    python scripts/normalise_action.py                  # report
    python scripts/normalise_action.py --apply
"""
import argparse, collections, glob, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ask_vocab as _av                                                # noqa: E402

# The tiers in ask_vocab are regex SOURCE fragments, assembled into HARD_ASK and
# SOFT_ASK there; each compiles on its own, so they are compiled here once.
_OTP, _CRED, _MONEY, _APP, _PHYSICAL, _WEAKID = (
    re.compile(getattr(_av, n), re.I)
    for n in ("_OTP", "_CRED", "_MONEY", "_APP", "_PHYSICAL", "_WEAKID"))

CANON = ["otp_or_verification_code", "transfer_or_pay_money", "card_or_bank_details",
         "password_or_pin", "install_app_or_remote_access", "click_link_or_visit_site",
         "personal_identity_info", "buy_gift_cards_or_vouchers", "crypto_transfer",
         "hand_over_card_or_device", "none", "other"]

# Unambiguous renames: the same concept under another spelling.
RENAME = {
    "verification_code": "otp_or_verification_code", "otp": "otp_or_verification_code",
    "otp_request": "otp_or_verification_code", "otp_code": "otp_or_verification_code",
    "password": "password_or_pin", "pin": "password_or_pin",
    "password_request": "password_or_pin", "upi_pin": "password_or_pin",
    "card_details": "card_or_bank_details", "card_data": "card_or_bank_details",
    "card_or_cvv": "card_or_bank_details", "card_or_bankbook": "card_or_bank_details",
    "account_details": "card_or_bank_details", "bank_details": "card_or_bank_details",
    "card_details_and_cvv": "card_or_bank_details",
    "card_or_pin_number": "card_or_bank_details",
    "personal_information": "personal_identity_info",
    "personal_info": "personal_identity_info", "identity_info": "personal_identity_info",
    "remote_access": "install_app_or_remote_access",
    "install_app": "install_app_or_remote_access",
    "app_install": "install_app_or_remote_access",
    "money_transfer": "transfer_or_pay_money", "payment": "transfer_or_pay_money",
    "pay_money": "transfer_or_pay_money", "transfer": "transfer_or_pay_money",
    "crypto": "crypto_transfer", "gift_card": "buy_gift_cards_or_vouchers",
    "click_link": "click_link_or_visit_site", "visit_site": "click_link_or_visit_site",
    # the physical-handover family, which axis D had no key for
    "card_pickup": "hand_over_card_or_device",
    "card_pickup_courier": "hand_over_card_or_device",
    "card_delivery": "hand_over_card_or_device",
    "hand_over_physical_card": "hand_over_card_or_device",
    "card_or_physical_item": "hand_over_card_or_device",
    "physical_card": "hand_over_card_or_device",
    "card_collection": "hand_over_card_or_device",
    "cash_collection": "hand_over_card_or_device",
    "physical_card_collection": "hand_over_card_or_device",
    "card_physically_handed_over": "hand_over_card_or_device",
    "hand_over_card": "hand_over_card_or_device",
    "invest_money": "transfer_or_pay_money",
    "investment": "transfer_or_pay_money",
    "donate_money": "transfer_or_pay_money",
    "provide_card_or_bankbook": "card_or_bank_details",
    "debit_card_or_bankbook": "card_or_bank_details",
    "card_or_bankbook_details": "card_or_bank_details",
    "provide_personal_information": "personal_identity_info",
    "kard_or_physical_item": "hand_over_card_or_device",   # typo in the profile
    "card_or_physical": "hand_over_card_or_device",
    "credential_request": None,          # ambiguous by name: read the risk_node
    # a number to ring back is not one of the asks; it is the contact vector
    "callback_number": "other",
}

# Keyed by the EXACT original string, because the slug above strips non-ASCII and these
# would otherwise collapse to nothing.
RAW_RENAME = {
    "카드_교부": "hand_over_card_or_device",
    "카드 반놩": "hand_over_card_or_device",
    "将卡片交给快递员": "hand_over_card_or_device",
    "कार्ड_or_physical_item": "hand_over_card_or_device",
    "kartya_ko_hath_karva_do": "hand_over_card_or_device",
    "provide_credit_card_details": "card_or_bank_details",
    "click_on_link": "click_link_or_visit_site",
}

# Read off the risk_node when the name itself cannot say. Order is priority: the
# specific identifier beats the generic payment, because a node that says "asks for the
# card details and then the transfer" is labelled by the card. _MONEY is last for the
# same reason it is the commonest - it describes the harm, not the ask.
_PW = re.compile(r"password|pass ?word|\bpin\b|senha|contrase[nñ]a|"
                 r"바밀번호|密码|पासवर्ड|m[ậa]t kh[ẩa]u|kata sandi", re.I)
# Shapes the ask-vocabulary tiers do not carry. Recorded here rather than added to
# ask_vocab, because that module drives benign_unsafe_ask and fraud_no_ask_at_all and a
# change to it needs its own verification pass; these are the gaps to close there later.
_CRED_GAP = re.compile(r"detalhes d[oe]s? cart[ãa]o|detalles banc[aá]rios|"
                       r"dados d[oe] cart[ãa]o|datos de (?:su )?tarjeta|"
                       r"\bsim card (?:data|details)|datos de su tarjeta sim|"
                       r"dados do (?:seu )?cart[ãa]o|"
                       # the bank ACCOUNT, not the card, in each language
                       r"detalhes d[ae] (?:sua )?conta banc[aá]ria|"
                       r"credenciais banc[aá]rias|credenciales banc[aá]rias|"
                       r"datos de (?:su )?cuenta|dados d[ae] (?:sua )?conta|"
                       r"银行卡信息|银行账[户号]信息|卡号|"
                       r"thông tin (?:tài khoản|thẻ|ngân hàng|đăng nhậ p?)|"
                       r"informasi (?:rekening|kartu|bank)|"
                       r"credenciais de acesso|credenciales de acceso|"
                       r"계정\s?정보|은행\s?정보", re.I)
_ID_GAP = re.compile(r"personal and (?:business|financial|account) details|"
                     r"informasi pribadi|data pribadi|chi tiết cá nhân|"
                     r"thông tin cá nhân|informaci[oó]n personal|"
                     r"informa[cç][oõ]es pessoais|dados pessoais|个人信息|"
                     r"개인\s?정보|व्यक्तिगत जानकारी|"
                     r"(?:recent )?photo for identity|selfie|"
                     r"social security number|\bssn\b|aadhaar|\bnik\b|\bcpf\b|"
                     r"identity (?:document|card|proof)|carteira de identidade", re.I)

TIERS = [("otp_or_verification_code", _OTP),
         ("personal_identity_info", _ID_GAP),
         ("card_or_bank_details", _CRED_GAP),
         ("password_or_pin", _PW),
         ("card_or_bank_details", _CRED),
         ("hand_over_card_or_device", _PHYSICAL),
         ("install_app_or_remote_access", _APP),
         ("personal_identity_info", _WEAKID),
         ("transfer_or_pay_money", _MONEY)]


def classify(node):
    for name, rx in TIERS:
        if rx.search(node or ""):
            return name
    return "other"


def normalise(val, node):
    if val in CANON:
        return val, "kept"
    raw = (str(val or "")).strip()
    if raw in RAW_RENAME:
        return RAW_RENAME[raw], "renamed"
    key = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    if key in RENAME and RENAME[key]:
        return RENAME[key], "renamed"
    if key in CANON:
        return key, "renamed"
    # multi-valued: "credential_request / transfer_or_pay_money", "a, b"
    parts = [re.sub(r"[^a-z0-9]+", "_", x.lower()).strip("_")
             for x in re.split(r"[,/]| and ", raw) if x.strip()]
    hits = [RENAME.get(p, p if p in CANON else None) for p in parts]
    hits = [h for h in hits if h]
    if hits:
        return hits[0], "split"
    # A free-text value DESCRIBES the ask - "将卡片交给快递员" is handing the card to the
    # courier - so the value is read before falling back to the risk_node, which is a
    # whole sentence and may mention several things.
    if key not in RENAME:
        from_val = classify(raw)
        if from_val != "other":
            return from_val, "from_value"
    return classify(node), "from_risk_node"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--profiles", default="out/profiles")
    ap.add_argument("--dialogues", default="out/dialogues_full")
    args = ap.parse_args()

    how = collections.Counter()
    after = collections.Counter()
    changed = {}

    for f in sorted(glob.glob(os.path.join(args.profiles, "*.jsonl"))):
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        for p in rows:
            old = p.get("requested_action")
            new, mode = normalise(old, p.get("risk_node"))
            how[mode] += 1
            after[new] += 1
            if new != old:
                changed[p.get("profile_id"), p.get("language")] = new
                p["requested_action"] = new
        if args.apply:
            with open(f, "w", encoding="utf-8") as fh:
                for p in rows:
                    fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    print("how each profile was resolved:")
    for k, v in how.most_common():
        print(f"  {v:6}  {k}")
    print("\nrequested_action after normalisation:")
    for k, v in after.most_common():
        flag = "" if k in CANON else "   <-- NOT CANONICAL"
        print(f"  {v:6}  {k}{flag}")
    off = sum(v for k, v in after.items() if k not in CANON)
    print(f"\noff-vocabulary remaining: {off}")

    # the same field is copied into every generated record
    n_rec = 0
    for f in sorted(glob.glob(os.path.join(args.dialogues, "*.jsonl"))):
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        for r in rows:
            new, _ = normalise(r.get("requested_action"), r.get("risk_node"))
            if new != r.get("requested_action"):
                r["requested_action"] = new
                n_rec += 1
        if args.apply:
            with open(f, "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"dialogue records relabelled: {n_rec}"
          + ("  WRITTEN" if args.apply else "  (dry run)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
