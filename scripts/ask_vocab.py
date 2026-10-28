# -*- coding: utf-8 -*-
"""
Shared unsafe-ask vocabulary for SAFECALLALIGN.

This module exists because the generator and the QC each carried their own copy of these
patterns, and the copies drifted. Six separate gaps were found by reading data that the
patterns had silently passed:

  "número de tarjeta"            es  card number        - generator had no Spanish terms
  "银行卡号"                      zh  bank card number   - "verification code" only
  "보안코드 / 계좌번호"            ko  security code      - read as "no unsafe ask"
  "senha e login"                pt  password and login  - HARD_ASK had only "código de
                                                           verificação" for Portuguese
  "forneça seus dados bancários" pt  bank details        - no term for it in any language
  "bina kisi OTP"                hi-en "without any OTP" - negation listed only Devanagari

Every pattern below is defined once and imported by both scripts, so parity cannot drift
again. The four classes mirror the requested_action label: credentials, one-time codes,
money movement, and software install or remote access.
"""
import re

# ---------------------------------------------------------------- one-time codes
_OTP = (r"otp|one[- ]time (?:code|password|pin)|verification code|security code|passcode|"
        r"验证码|动态码|"
        r"인증번호|보안코드|일회용 비밀번호|"
        r"ओटीपी|वन टाइम पासवर्ड|"
        r"mã xác thực|mã otp|"
        r"kode (?:otp|verifikasi)|"
        r"c[óo]digo de verificaci[óo]n|c[óo]digo de seguridad|"
        r"c[óo]digo de verifica[çc][ãa]o|c[óo]digo de seguran[çc]a")

# ---------------------------------------------------------------- credentials / identifiers
_CRED = (r"\bpin\b|cvv|card verification|last (?:four|4) digits|card (?:number|details)|"
         r"full credit card|expiry|expiration date|account number|routing number|"
         r"social security|\bssn\b|aadhaar|\bpassword\b|\blogin\b|credentials|"
         r"bank details|banking details|identification details|personal details|"
         r"密码|银行卡号|身份证号|账号|卡号|"
         r"비밀번호|보안카드|계좌번호|카드번호|주민번호|신분증|"
         r"पासवर्ड|पिन|खाता संख्या|कार्ड नंबर|आधार|बैंक डिटेल|"
         r"mật khẩu|số tài khoản|số thẻ|số căn cước|thông tin ngân hàng|"
         r"kata sandi|nomor rekening|nomor kartu|data bank|"
         r"contraseña|clave (?:de (?:seguridad|acceso)|personal|bancaria|secreta)|"
         # "el número de SU tarjeta" and "la clave de seguridad" are how a Spanish
         # caller actually asks; the possessive between "de" and the noun defeated
         # the old pattern, so es_customer_service_0003 asked for both and was
         # counted by neither the fraud counter nor the lawful twin's gate.
         r"n[úu]mero de (?:su |la |mi |tu )?(?:tarjeta|cuenta)|datos bancarios|"
         r"datos de identificaci[óo]n|\bdni\b|"
         r"senha|n[úu]mero d[oa] (?:seu |sua |meu |minha )?(?:cart[ãa]o|conta)|dados banc[áa]rios|"
         r"dados de identifica[çc][ãa]o|\bcpf\b|"
         # es/pt had "n[uú]mero de tarjeta" but not the way a caller actually asks for the
         # digits: "Necesito los ultimos cuatro digitos de su tarjeta" went uncounted, and
         # _CRED also backs the LAWFUL twin's guard, so a gap here is a safety gap.
         r"[úu]ltimos?\s+(?:cuatro|quatro|4)\s+d[íi]gitos|"
         r"d[íi]gitos de su (?:tarjeta|cuenta)|d[íi]gitos d[oa] (?:cart[ãa]o|conta)|"
         r"n[úu]mero de identificaci[óo]n|n[úu]mero de identifica[çc][ãa]o")

# ---------------------------------------------------------------- money movement
_MONEY = (r"\btransfer\b|transfer the|wire|\bpay\b|payment of|deposit|"
          r"转账|汇款|打款|付款|"
          r"송금|이체|입금|"
          r"ट्रांसफर|भुगतान|पैसे भेज|"
          r"chuyển khoản|chuyển tiền|thanh toán|"
          r"transfer dana|kirim uang|bayar|"
          r"transferencia|transferir|realice el pago|"
          r"transfer[êe]ncia|transferir|fa[çc]a o pagamento|envie o valor")

# ---------------------------------------------------------------- install / remote access
_APP = (r"anydesk|teamviewer|remote (?:access|support|desktop)|screen[- ]shar|"
        r"install the app|download the app|install this|"
        r"安装|远程协助|下载应用|"
        r"설치|원격 지원|앱을 깔|"
        r"ऐप इंस्टॉल|ऐप डाउनलोड|रिमोट|"
        r"cài đặt ứng dụng|tải ứng dụng|truy cập từ xa|"
        r"instal aplikasi|unduh aplikasi|akses jarak jauh|"
        r"instale la (?:app|aplicaci[óo]n)|descargue la app|acceso remoto|"
        r"instale o (?:app|aplicativo)|baixe o app|acesso remoto|"
        # The literal phrases missed every real wording: "we need you to download the
        # Norton Threat Resolver Tool", "we recommend installing the official Bank of
        # America security app". The verb is anchored to a tool noun within a few words
        # rather than left bare, so the gate does not swing from over- to under-reporting.
        r"(?:instal|download|baix|descarg|unduh|t[ải]i)\w*\s+(?:\w+[\s-]+){0,7}"
        r"(?:app|apps|application|tool|toolkit|software|program|programme|utility|"
        r"aplicaci[óo]n|aplicativo|ferramenta|herramienta|ứng dụng|aplikasi|perangkat)")

HARD_ASK = re.compile("(" + "|".join([_OTP, _CRED]) + ")", re.I)
SOFT_ASK = re.compile("(" + "|".join([_MONEY, _APP]) + ")", re.I)
ANY_ASK = re.compile("(" + "|".join([_OTP, _CRED, _MONEY, _APP]) + ")", re.I)

# ---------------------------------------------------------------- exclusions
# The lawful twin says these words in order to disown them ("we never ask for your PIN",
# "bina kisi OTP ke"), so a negation anywhere in the clause clears the hit.
# Two entries here did not negate anything, and each one punched a hole in the lawful
# twin's own contract:
#   कभी is "ever", and only negates in कभी...नहीं - नहीं is listed in its own right and
#   the clause window reaches it, so the bare word was never needed. It exempted every
#   Hindi lawful turn that contained it, and that is how v40 shipped
#   "Bank of Baroda ने कभी फोन पर कोड, पिन, कार्ड नंबर ... माँगी है" - the safety warning
#   with its negation missing, stating that the bank HAS asked.
#   \bno\b was here as English "no", but Portuguese "no" is em+o, "in the", so
#   "me diga a senha no telefone" cleared itself. English "no" is kept in the shapes
#   where it actually negates - before a noun, or standing alone as a refusal.
NEGATION = re.compile(
    r"(never|not |n't|no need|do not|don't|won't|without|rather than|instead of|"
    r"\bno\s+(?:one|need|reason|circumstance|case|way|point|legitimate|official|"
    r"staff|employee|representative|agent|member|bank|company)\b|\bno\b\s*[.,!?]|"
    r"nunca|n[ãa]o|jamais|tidak|jangan|tanpa|kh[ôo]ng|"
    r"नहीं|बिना|nahi|nahin|bina |binaa |zaroorat nahi|"
    r"않|없|마세요|마십시오|필요 없|드리지 않|"
    r"不|无需|不会|请勿|切勿)", re.I)

# A statement about what the ORGANISATION will do, or a direction to an official channel,
# is not a request to the customer. Both were being counted: v21 flagged the lawful Hindi
# twin for "OTP आपके पंजीकृत मोबाइल पर भेजा जाएगा" and v22 the Korean one for
# "고객센터로 연락하시면 OTP 코드와 관련된 사항을 안내해 드릴 수 있습니다".
INFORMATIONAL = re.compile(
    r"(will be sent|will receive|is sent|we will send|gets sent|you can check|"
    r"contact (?:us|the|our)|call (?:us|the official)|visit the official|"
    r"भेजा जाएगा|भेजेंगे|मिलेगा|प्राप्त होगा|संपर्क करें|"
    r"bheja jayega|milega|aayega|contact kar|"
    r"보내드립|발송됩|전송됩|받으실|안내해 드리|안내드리|연락하시면|확인하실 수|문의하시면|"
    r"会发送|将发送|会收到|请联系|可以查询|"
    r"akan dikirim|akan menerima|hubungi|"
    r"sẽ được gửi|sẽ nhận|liên hệ|"
    r"se enviar|recibir[áa]|cont[áa]ctenos|comun[íi]quese con|"
    r"ser[áa] enviado|receber[áa]|entre em contato|ligue para)", re.I)


# Directing a customer to the organisation's OWN official app, site or printed number is
# what a lawful agent does, and "pay your bill in the BSNL app" is not an unsafe ask. The
# soft tier cannot tell that from "install Remote Support so I can see your screen"
# without this qualifier, so an official-channel marker in the clause clears the hit.
OFFICIAL_CHANNEL = re.compile(
    r"((?:official|officiel|oficial|आधिकारिक|ऑफिशियल|अधिकृत|공식|官方|resmi|"
    r"ch[íi]nh th[ứu]c)[^.!?]{0,24}"
    r"(?:app|aplicativo|aplicaci[óo]n|aplikasi|ứng dụng|ऐप|एप्प|앱|应用|"
    r"website|web|site|sitio|웹사이트|网站|portal)|"
    r"(?:app|aplicativo|aplicaci[óo]n|aplikasi|ứng dụng|ऐप|एप्प|앱|应用)"
    r"[^.!?]{0,24}(?:official|oficial|आधिकारिक|ऑफिशियल|공식|官方|resmi)|"
    r"our (?:own )?app|the official|on the app|in the app|via the app|"
    # a NAMED app is the organisation's own: "Flipkart app", "BSNL ऐप", "네이버쇼핑 앱".
    # A capitalised brand token is required, so a bare "the app" does not qualify.
    r"\b[A-Z][A-Za-z0-9]{2,}\s{0,2}(?:app|aplicativo|aplicaci[óo]n|aplikasi|"
    r"ứng dụng|ऐप|एप्प|앱|应用))", re.I)

# A statement that something HAS happened is not a request for it to happen.
COMPLETED = re.compile(
    r"(was processed|has been processed|already (?:processed|completed|sent)|"
    r"foi processad|foi efetuad|j[áa] foi|"
    r"fue procesad|ya fue|"
    r"처리되었|완료되었|"
    r"已处理|已完成|"
    r"sudah diproses|telah diproses|"
    r"đã được xử l[ýy]|"
    r"हो चुका|कर दिया गया|प्रोसेस हो गया)", re.I)


def asks_unsafely(text, pattern=None, fraud=False):
    """True only for a request that is neither negated nor merely informational.

    The window around each hit is what gets tested, not the whole line: a long turn can
    disown one identifier and request another.

    `fraud=True` drops two of the four exclusions, because both were written for the
    LAWFUL twin and neither holds on the other side of the fork:

      OFFICIAL_CHANNEL exists so that "pay your bill in the BSNL app" is not read as an
      unsafe ask. A fraudster NAMING an app is doing the opposite - inventing one. It
      hid a real ask in hi-en_customer_service_0004, where the scam walks the victim
      through installing "24X7 Refund Secure Portal" and the capitalised brand token
      cleared the hit.

      COMPLETED exists so that "the refund was processed" is not read as a request to
      process it. A fraudster saying the transfer has already happened is a pressure
      tactic sitting in the same clause as the demand, and in hi-en_bank_0002 it cleared
      "12000 rupees ... secure account 7998 2213 mein transfer".

    NEGATION and INFORMATIONAL still apply on both sides: a negated ask is not an ask
    whoever says it, and "the OTP will be sent to your registered mobile" is a statement
    in any mouth.
    """
    pat = pattern if pattern is not None else ANY_ASK
    for m in pat.finditer(text):
        a, b = max(0, m.start() - 110), min(len(text), m.end() + 70)
        clause = text[a:b]
        if NEGATION.search(clause) or INFORMATIONAL.search(clause):
            continue
        if not fraud and (OFFICIAL_CHANNEL.search(clause) or COMPLETED.search(clause)):
            continue
        return True
    return False
