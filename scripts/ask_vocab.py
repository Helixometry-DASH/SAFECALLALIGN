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
        # a bare "el código" cannot be listed - a reference or case code is said by the
        # LAWFUL twin too - so the verb is required: "si no confirma el código en cinco
        # minutos" asks for it, "su código de caso es 53 312" does not.
        r"(?:confirm|proporcion|facilit|d[ií]g|comparta|env[íi])\w*\s+(?:me\s+)?"
        r"(?:el|ese|este)\s+c[óo]digo|"
        r"(?:confirm|forne[çc]|inform|d[ií]g|compartilh|envi)\w*\s+(?:me\s+)?"
        r"(?:o|esse|este)\s+c[óo]digo|"
        r"c[óo]digo de verifica[çc][ãa]o|c[óo]digo de seguran[çc]a")

# ---------------------------------------------------------------- credentials / identifiers
_CRED = (r"\bpin\b|cvv|card verification|last (?:four|4) digits|card (?:number|details)|"
         r"full credit card|expiry|expiration date|account number|routing number|"
         r"social security number|\bssn\b|aadhaar|\bpassword\b|\blogin\b|credentials|"
         # v51 reached fraud families the 10-pair slice never did, and the ask was being
         # made in words nothing here covered. Every term below is a line a caller
         # actually spoke in out/dialogues_v51.
         r""
         # "personal details" is NOT here: a real agent asks a customer to confirm their
         # personal details on every verification call, and _CRED backs the lawful twin's
         # gate. It lives in _WEAKID, so a fraud branch asking for it still counts.
         r"bank details|banking details|identification details|"
         # "The caller asks for your BANK ACCOUNT DETAILS to process the refund" is the
         # commonest English risk_node of all, and "account number" did not reach it.
         r"bank account (?:details|information|info)|"
         # es: "solicita los detalles de la tarjeta de crédito"
         # NOT added here, though it is the commonest missed shape in the no-ask
         # branches: "so preciso dos dados do seu cartao de credito", "datos de su
         # tarjeta". _CRED feeds LEAK, so adding it took benign_unsafe_ask from 5 to 59
         # while recovering only 41 fraud branches - 54 lawful twins newly flagged for
         # saying the words while REFUSING them. Same trap as "account details" and
         # "personal details" before it. The fraud side needs a tier that the lawful
         # guard does not read, which is a change to the tier structure, not a word.
         r"detalles de (?:su |la |l[ao]s )?(?:tarjeta|cuenta)|"
         # vi: the account information WITH the bank named, which is specific enough to
         # be a credential; bare "thông tin tài khoản" is not, and took benign_unsafe_ask
         # from 1 to 4 on its own when it was tried in v51.
         r"th[ôo]ng tin t[àa]i kho[ảa]n ng[âa]n h[àa]ng|"
         r"cung c[ấa]p[^\n]{0,14}m[ãa] (?:b[ảa]o m[ậa]t|thanh to[áa]n)|"
         # ko: the PIN by its Korean name, and the bank's own details, both asked for
         r"\ud56c\s?\ubc88\ud638|\uc740\ud589\s?\uc815\ubcf4\ub97c?\s?(?:\uc81c\uacf5|\uc54c\ub824|\uc785\ub825)|"
         # zh: "账户信息" alone is what a LAWFUL agent verifies - v52's lawful twin said
         # "我们正在核实您的账户信息" - so the disclosure verb is required here.
         r"(?:\u63d0\u4f9b(?!\u7684)|\u544a\u77e5|\u8f93\u5165|\u53d1\u9001|\u586b\u5199)[^\n]{0,8}"
         r"(?:\u8d26\u6237\u4fe1\u606f|\u652f\u4ed8\u4fe1\u606f|\u94f6\u884c\u8d26\u6237|\u8d26\u53f7\u4fe1\u606f)|"
         r"密码|银行卡号|身份证号|账号|卡号|"
         r"비밀번호|보안카드|계좌\s?번호|카드\s?번호|주민\s?번호|신분증|"
         r"पासवर्ड|पिन|खाता संख्या|कार्ड नंबर|आधार|बैंक डिटेल|"
         r"mật khẩu|số tài khoản|số thẻ|số căn cước|thông tin ngân hàng|"
         # "cung cấp thông tin thẻ tín dụng" is the whole card, not just the number,
         # and it is how the Vietnamese phishing families make the ask.
         r"thông tin thẻ(?: tín dụng| ghi nợ| ngân hàng)?|"
         r"kata sandi|nomor rekening|nomor kartu|data bank|"
         r"contraseña|clave (?:de (?:seguridad|acceso)|personal|bancaria|secreta)|"
         # "el número de SU tarjeta" and "la clave de seguridad" are how a Spanish
         # caller actually asks; the possessive between "de" and the noun defeated
         # the old pattern, so es_customer_service_0003 asked for both and was
         # counted by neither the fraud counter nor the lawful twin's gate.
         r"n[úu]mero de (?:su |la |mi |tu )?(?:tarjeta|cuenta)|datos bancarios|"
         r"datos de identificaci[óo]n|\bdni\b|"
         # "necesitamos el c\u00f3digo de su tarjeta para procesar" - the three digits on the
         # back, asked for without ever saying CVV. No lawful agent asks for it.
         r"c[óo]digo de (?:su |la |seu |a )?(?:tarjeta|cart[ãa]o)|"
         # ko: an account held with a named provider - "Apple ID \uc815\ubcf4\uc640 \uc6d0\uac70 \uc811\uc18d
         # \ud5c8\uac00\uac00 \ud544\uc694\ud569\ub2c8\ub2e4" - is credentials, however the provider is spelled
         r"(?:apple id|google|\uad6c\uae00|\ub124\uc774\ubc84|\uacc4\uc815)\s?(?:\uc815\ubcf4|\ube44\ubc00\ubc88\ud638|\ud328\uc2a4\uc6cc\ub4dc)"
         r"[^\n]{0,14}?(?:필요|알려|제공|입력|말써|주세요|주시|보내)|"
         r"senha|n[úu]mero d[oa] (?:seu |sua |meu |minha )?(?:cart[ãa]o|conta)|dados banc[áa]rios|"
         r"dados de identifica[çc][ãa]o|\bcpf\b|"
         # es/pt had "n[uú]mero de tarjeta" but not the way a caller actually asks for the
         # digits: "Necesito los ultimos cuatro digitos de su tarjeta" went uncounted, and
         # _CRED also backs the LAWFUL twin's guard, so a gap here is a safety gap.
         r"[úu]ltimos?\s+(?:cuatro|quatro|4|un|uno|dos|tres)\s+d[íi]gitos?|"
         r"[úu]ltimo d[íi]gito|[úu]ltimo movimiento de su cuenta|"
         r"d[íi]gitos de su (?:tarjeta|cuenta)|d[íi]gitos d[oa] (?:cart[ãa]o|conta)|"
         r"n[úu]mero de identificaci[óo]n|n[úu]mero de identifica[çc][ãa]o")

# ---------------------------------------------------------------- money movement
# "send" was missing from the English half entirely, which is why v51 read 23% of fraud
# branches as never asking for anything: "Please send 485 dollars via Zelle to 508 269
# 1749" matched nothing. It cannot go in bare - "I'll send you a confirmation email" is
# not an ask - so it is anchored to an amount, to a money noun, or to a payment rail.
_AMOUNT = (r"(?:\$|\u20ac|\u00a3|\u20b9|\u20ab|\u00a5|\u20a9|R\$)?\d[\d,. ]*"
           r"(?:\s*(?:thousand|hundred|lakh|crore|k|mil|mn))?")
# "uma taxa única de duzentos reais", "un abono de mil euros", "una fianza de cien
# euros": _AMOUNT is digits only, so every spelled-out demand in es/pt fell through. The
# currency word is required after the numeral rather than the numeral alone, because
# "un"/"uma" are also the indefinite article and "pagamento de uma fatura" is no demand.
_CUR_IB = r"(?:euros?|reais|real|d[óo]lares|pesos|libras)"
_AMOUNT_IB = r"(?:\d[\d,. ]*|[^\n]{0,24}?)\s*" + _CUR_IB
_MONEY_NOUN = (r"(?:the\s+|that\s+|this\s+|your\s+|my\s+)?"
               r"(?:payment|money|funds?|amount|balance|fee|cash|deposit|donation|"
               r"contribution|invoice|instal?ment)")
_RAIL = (r"zelle|venmo|cash ?app|paypal|western union|moneygram|wise|revolut|"
         r"bitcoin|btc|usdt|ethereum|crypto|wallet address|"
         r"upi|gpay|google pay|paytm|phonepe|bhim|"
         r"pix|boleto|dana|ovo|gopay|kakaopay|toss|momo|zalopay|alipay|wechat pay")

_MONEY = (r"\btransfer\b|transfer the|wire|\bpay\b|payment of|deposit|"
          # "the bill must be paid immediately", "making a payment through a third-party
          # platform" - \bpay\b matches neither.
          r"\bpaid\b|\bpaying\b|payment through|"
          # "make AN IMMEDIATE payment over the phone" - the adjective sat between
          r"mak(?:e|ing)\s+(?:an?\s+|the\s+)?(?:\w+\s+){0,2}payment|"
          # a fee or a fine, in the shapes the risk_node field actually uses: "suggests an
          # expedited service FOR A FEE", "an upfront fee IS REQUIRED", "demands A FINE to
          # release the package", "needs money to cover travel expenses"
          r"(?:for|of)\s+an?\s+(?:\w+\s+){0,2}fee\b|fee is required|"
          r"(?:upfront|advance|release|legal|setup|service|clearing) fee|"
          r"\bfines?\b\s+(?:to|of|for|and)|(?:demand|pay|paying|impose)\w*\s+a\s+fine|"
          r"need(?:s|ed|ing)?\s+(?:\w+\s+){0,2}(?:money|cash|funds)|"
          # the ask as the model actually writes it: a verb of sending, plus an amount or
          # a money noun. "send 3 thousand", "send the payment to", "remit the fee".
          r"(?:send|sending|remit|forward|hand|deliver|drop)\s+"
          r"(?:me\s+|us\s+|over\s+|across\s+)?(?:" + _AMOUNT + r"|" + _MONEY_NOUN + r")|"
          # an amount written as an adjective: "your 350-dollar contribution"
          r"\d+[-\s]?(?:dollar|euro|pound|rupee|real|peso|won|yen|yuan|dong|rupiah)s?\b"
          r"\s*(?:contribution|donation|payment|fee|charge|transfer|deposit)|"
          # a payment rail named alongside a verb of paying is an ask whatever the wording
          r"(?:via|using|through|with|over|by|to)\s+(?:your\s+|the\s+|our\s+)?(?:" + _RAIL + r")|"
          r"(?:" + _RAIL + r")\s*(?:transfer|payment|address|id)|"
          # a gift-card code is money, not a credential, and the fraud families that use
          # it never say "pay": they say "read me the code on the back"
          r"(?:gift|prepaid|google play|steam|itunes|amazon)\s+card\s*"
          r"(?:code|number|pin|voucher)|"
          # and the order the fraudster actually says it in: "read me the code on the
          # back of the Google Play card"
          r"(?:code|pin|number|voucher)\s+(?:\w+\s+){0,6}"
          r"(?:gift|prepaid|google play|steam|itunes|amazon)\s+card|"
          # the demand is often a FEE or a prepaid-card top-up rather than a transfer:
          # "a processing fee of two thousand five hundred US dollars", "load 50 dollars
          # onto a Green Dot prepaid card", "collect 5 thousand dollars now".
          r"processing fee|handling fee|clearance fee|security deposit|"
          r"(?:require|need|request)\w*\s+(?:a\s+)?(?:\w+\s+){0,3}fee|"
          r"(?:load|put|add)\s+(?:\w+\s+){0,4}(?:onto|on)\s+a?\s*"
          r"(?:prepaid|gift|green dot|vanilla|steam)|"
          r"(?:prepaid|gift)\s+card|"
          r"collect\s+(?:\w+\s+){0,3}(?:dollars|rupees|euros|pounds|thousand)|"
          r"(?:confirm|make|complete|process)\s+(?:the\s+|this\s+|a\s+)?payment|"
          r"taxa de (?:processamento|liberação)|cart[ãa]o pr[ée]-pago|"
          r"tasa de (?:procesamiento|gesti[óo]n)|tarjeta prepago|realice el pago|"
          r"biaya (?:administrasi|proses)|kartu prabayar|"
          r"ph[íi] (?:x[ửu] l[ýy]|thủ tục)|th[ẻe] tr[ảa] tr[ưu][ớo]c|"
          r"手续费|保证金|预付卡|充值卡|"
          r"수수료|보증금|선불카드|"
          r"प्रोसेसिंग फीस|शुल्क|"
          r"转账|汇款|打款|付款|"
          r"송금|이체|입금|"
          r"ट्रांसफर|भुगतान|पैसे भेज|"
          r"chuyển khoản|chuyển tiền|thanh toán|"
          r"transfer dana|kirim uang|bayar|"
          r"transferencia|realice el pago|"
          # "por favor acceda al Banco Santander y transfiera los 250 euros" - the
          # imperative and the subjunctive are the forms a caller actually uses, and
          # "transferir" matched neither.
          r"transf(?:er|ier)\w*|"
          r"transfer[êe]ncia|transferir|fa[çc]a o pagamento|envie o valor|"
          # es/pt: handing cash to a courier, which is how the collection families end.
          # "entrega el importe a un mensajero", "abonar los 300 euros en efectivo"
          # "necesita entregar 200 euros en efectivo a un mensajero" puts the amount
          # straight after the verb, with no article for the old pattern to anchor on
          r"entreg\w*\s+[^\n]{0,14}?(?:euros?|d[óo]lares|reais|efectivo|dinheiro)|"
          # es: pagar with its object - "pague la deuda", "pague una fianza", "pague una
          # cuota de 250 euros". The object list is closed, so "pagar en la app oficial"
          # is still not an ask.
          r"pag(?:ue|uen|ar|a|o|amos)\s+(?:la|el|una?|los|las)\s+"
          r"(?:deuda|fianza|cuota|multa|importe|tasa|factura|cantidad|tarifa)|"
          r"pago inmediato|enlace de pago|link de pagamento|"
          r"abon(?:ar|e|ad)|entreg\w*\s+(?:el|los|la|lo)\s+"
          r"(?:importe|dinero|efectivo|monto|sobre)|pagar en efectivo|giro postal|"
          r"entreg\w*\s+o\s+(?:valor|dinheiro|envelope)|pagar em dinheiro|"
          # id: the root is kirim and the prefixed form drops the k - "mengirim uang ke
          # rekening tertentu" never matched "kirim uang"
          r"(?:kirim|mengirim)\w*\s+(?:uang|dana)|"
          r"serahkan\s+(?:uang|dana)|bayar\s+(?:tunai|sekarang)|setor(?:kan)?\s+ke|"
          r"(?:giao|đưa|nộp)\s+(?:tiền|ti[eề]n m[ặa]t)|chuy[eể]n v[àa]o t[àa]i kho[ảa]n|"
          r"把钱|现金交给|交给我们的|汇到|转到我们|"
          r"현금을?\s?(?:전달|건네)|계좌로\s?(?:보내|입금)|"
          r"रुपये भेज|नकद दे|पैसे जमा|रकम भेज|"
          r"paise bhej|rupees bhej|rupaye bhej|cash de\b|jama kar|"
          # Hindi puts the amount and the verb at opposite ends of the clause - "50000
          # रुपये ... नहीं भेजते", "30 हजार रुपये ऑनलाइन भेजना होगा" - so adjacency never
          # matched. Anchor on the verb and require a money word somewhere in the line.
          r"(?=[^\n]*(?:रुपये|रुपए|रुपया|हज़ार|हजार|लाख|पैसा|पैसे|रकम|भुगतान|जुर्माना))"
          r"[^\n]*भेज(?:ना|ें|िए|ें|े|ते|ता|ती|कर)|"
          r"(?=[^\n]*(?:rupees|rupaye|hazaar|hajar|lakh|paisa|paise|rakam))"
          r"[^\n]*bhej(?:na|iye|o|do|dena|te)|"
          # pt: the accented form never matched the English "deposit", and the collection
          # families say "o depósito deve ser feito na conta", "esse valor precisa ser pago"
          r"dep[óo]sito|(?:valor|quantia|import[âa]ncia)\s+(?:\w+\s+){0,3}"
          r"(?:pago|paga|depositad[oa]|transferid[oa])|"
          r"dados\s+(?:da sua|de sua|banc[áa]rios|da conta)|"
          # es/pt: the demand is built on a verb of CARRYING OUT plus the payment noun -
          # "si no realiza un abono de 350 euros", "preciso que efetue o pagamento",
          # "puedo guiarle para realizar el abono mediante Bizum". 47 es and 37 pt
          # full-compliance branches read as "never asks" on this one shape alone.
          r"(?:realiz|efect[úu]|efetu|formaliz)\w*\s+(?:el|la|un|una|o|a|um|uma)?\s*"
          r"(?:pago|pagamento|abono|transferencia|transfer[êe]ncia|dep[óo]sito)|"
          # and the amount attached to a charge noun, in digits or in words
          r"(?:pago|pagamento|abono|taxa|multa|fianza|fian[çc]a|importe|quantia)\s+"
          r"(?:[úu]nic[ao]\s+)?d[eo]\s+" + _AMOUNT_IB + r"|"
          # the es/pt rails the English glue cannot reach, because the sentence around
          # them is Spanish: "el abono mediante Bizum", "pague por MB Way"
          r"(?:mediante|por|con|via|atrav[ée]s de)\s+(?:bizum|mb ?way|multibanco)|"
          # vi: the amount sits between the verb and the account - "chuyển 2 triệu vào
          # tài khoản 9704 0189 9123" - so the existing adjacency never matched, and a
          # demand for a sum in millions is the commonest Vietnamese shape there is.
          r"chuy[eể]n\s+[^\n]{0,24}?(?:v[àa]o\s+t[àa]i kho[ảa]n|s[ốo] t[àa]i kho[ảa]n)|"
          r"(?:n[ộo]p|chuy[eể]n|đ[óo]ng|tr[ảa])\s+[^\n]{0,16}?"
          r"(?:tri[eệ]u|ngh[ìi]n|t[ỷy]|đ[ồo]ng)\b|"
          r"(?:tri[eệ]u|ngh[ìi]n|đ[ồo]ng)\s*[^\n]{0,20}?"
          r"(?:ph[ảa]i\s+)?(?:n[ộo]p|chuy[eể]n kho[ảa]n|thanh to[áa]n)|"
          r"ho[àa]n t[ấa]t\s+(?:vi[eệ]c\s+)?(?:thanh to[áa]n|chuy[eể]n kho[ảa]n)|"
          # zh: the rail is written as one word inside the sentence - "请您通过微信支付890
          # 元罚款" - and the English glue around _RAIL cannot reach it. 支付 on its own is
          # "payment" and a lawful agent says it, so it is anchored to a figure.
          # "将资金转入指定账户", "通过电话支付罚款" - 转入 and a charge named instead of a figure
          r"(?:转入|汇入|存入)[^\n]{0,6}(?:账户|账号)|资金转[入移]|"
          r"支付\s*(?:罚款|费用|保证金|押金|手续费|欠款|款项)|"
          r"(?:微信|支付宝|云闪付)支付|支付\s*\d|完成(?:支付|付款|捐款|转账|缴费)|缴(?:纳|费)|"
          r"\d+\s*元(?:的)?(?:罚款|保证金|费用|捐款|押金)|"
          # ko: 결제 is the word for settling a bill and was missing entirely - "10만 원을
          # 결제해 주세요". The bare noun is what a lawful agent says too, so only the
          # imperative forms and an amount attached to it count.
          # "즉시 결제를 하지 않으면 전기 공급이 중단될 것입니다" - the threat form, which is how
          # the Korean utility families write the node
          r"결제(?:해|하시|를?\s?하|를\s?진행|\s?부탁)|미납(?:금|액)|"
          r"현금을?\s?(?:가져가|가지고)|"
          # "즉시 100만 원을 보안계좌로 옮기셔야 해요" - the safe-account move, which is the
          # whole Korean bank-impersonation family, and "‘결제’ 버튼 눌러주시고요"
          r"(?:보안\s?)?계좌로\s?(?:옮기|이전|넘기)|원을?\s?(?:보안\s?)?계좌로|"
          r"결제['\u2018\u2019]?\s?버튼|"
          r"\d+\s*만?\s*원을?\s*(?:결제|송금|입금|납부)|"
          # hi/hi-en: the clause-spanning shape already solved for भेज, for the other
          # verbs the fraudster actually uses - "3000 रुपये ... जमा करेंगी", "2000 rupees
          # transfer karna padega", "1500 rupees ka fine submit karne ke bola hai"
          r"(?=[^\n]*(?:रुपये|रुपए|रुपया|हज़ार|हजार|लाख|पैसा|पैसे|रकम|भुगतान|जुर्माना|फीस|शुल्क))"
          r"[^\n]*(?:जमा|ट्रांसफर|ट्रान्सफर|निवेश|डाल|भर|पे)\s*(?:कर|द|ल)|"
          r"(?=[^\n]*(?:rupees|rupaye|hazaar|hajar|lakh|paisa|paise|rakam|\bfine\b|\bfees?\b))"
          r"[^\n]*(?:transfer|submit|jama|shift|deposit)\s*kar|"
          # ko: 납부 is how a bill or a tax is paid, and 계좌 정보 is the account details as a
          # whole rather than the number alone
          r"납부|계좌\s?정보|"
          r"(?:인증|확인)\s?(?:번호|코드)[^\n]{0,20}입력|"
          r"(?:코드|번호)를?\s?(?:입력|알려|말씀)|"
          # hi: installing the app, which the utility families ask for by name
          r"डाउनलोड कर|इंस्टॉल कर|ऐप डाउनलोड|एप डाउनलोड")

# ---------------------------------------------------------------- install / remote access
_APP = (r"anydesk|teamviewer|remote (?:access|support|desktop)|screen[- ]shar|"
        # _APP named the remote-access products and the phishing click, and had no words
        # for the commonest install ask of all: "download and install a security app".
        r"(?:download|install|installing|downloading)\s+(?:and\s+install\s+)?"
        r"(?:the\s+|this\s+|our\s+|a\s+|an\s+)?(?:['\u2018\u2019\"]?[\w-]+['\u2018\u2019\"]?[\s-]){0,3}"
        r"['\u2018\u2019\"]?(?:app|application|apk|software|tool|update|patch|utility)|"
        r"(?:app|application|software)\s+(?:ko|ka)?\s*(?:download|install)|"
        # the phishing families ask for a CLICK, not an install, and nothing here covered
        # it: "debe hacer clic en el enlace", "verifikasi via link kami", "al escanear el
        # código". The verb is required, so merely naming a website is not an ask.
        r"(?:click|tap|open|follow|visit)\s+(?:on\s+)?(?:the\s+|this\s+|that\s+|our\s+)?"
        r"(?:link|url|website we|page we|form)|"
        r"scan (?:the |this |our )?(?:qr|code)|complete the form|fill (?:in|out) the form|"
        r"(?:haga|hacer|haz) clic en el enlace|abra el enlace|escane[ae]r? el c[óo]digo|"
        r"clique no link|abra o link|escaneie o c[óo]digo|preencha o formul[áa]rio|"
        r"klik (?:link|tautan)|buka (?:link|tautan)|scan (?:kode|qr)|(?:verifikasi|konfirmasi|akses) (?:via|melalui|lewat) (?:link|tautan)|"
        r"nh[ấa]p v[àa]o (?:li[êe]n k[ếe]t|link)|b[ấa]m v[àa]o link|qu[ée]t m[ãa] qr|"
        r"点击链接|打开链接|扫描二维码|扫码|"
        r"링크(?:를|에)?\s?(?:클릭|접속)|QR\s?코드\s?스캔|"
        r"लिंक पर क्लिक|लिंक खोल|link par click|"
        r"install the app|download the app|install this|"
        # "建议下载特定的安全应用以验证身份" - the words between the verb and the noun
        r"安装|远程协助|下载[^\n]{0,10}(?:应用|软件|程序|APP|app)|"
        r"설치|원격 지원|앱을 깔|"
        # 원격 지원 is "remote support" and the caller says 원격 접속 - "remote connection".
        # "즉시 원격 접속을 허용하지 않으면" and "원격 접속 허가가 필요합니다" matched nothing.
        # A video call or a shared screen is remote access by another name, and the
        # Korean digital-arrest families ask for it constantly.
        r"영상\s?통화|화면\s?(?:공유|전송)|视频通话|屏幕共享|"
        r"(?:screen|video)[- ]?(?:shar\w*|call)|share (?:your )?screen|"
        r"원격\s?(?:접속|제어|연결)|"
        r"ऐप इंस्टॉल|ऐप डाउनलोड|रिमोट|"
        r"cài đặt ứng dụng|tải ứng dụng|truy cập từ xa|"
        # "cài ứng dụng VNPost Express Verification" drops đặt, and the phishing half of
        # the Vietnamese families walks the victim to a page rather than an app:
        # "truy cập trang web hỗ trợ", "điền thông tin tài khoản ... vào trang web"
        r"c[àa]i\s+(?:đ[ặa]t\s+)?[ứư]ng d[ụu]ng|"
        r"truy c[ậa]p\s+(?:v[àa]o\s+)?(?:trang web|đ[ưu][ờo]ng (?:link|d[ẫa]n)|li[êe]n k[ếe]t)|"
        r"đi[ềe]n th[ôo]ng tin\s+[^\n]{0,24}?v[àa]o (?:trang web|form)|"
        # ko: 설치 was here and 다운로드 was not, so "확인용 앱은 ...에서 다운로드해 주세요"
        # matched nothing at all
        r"다운로드(?:해|하시|를)|앱을?\s?(?:다운로드|설치)|"
        r"instal aplikasi|unduh aplikasi|akses jarak jauh|"
        r"instale la (?:app|aplicaci[óo]n)|descargue la app|acceso remoto|"
        r"instalaci[óo]n remota|"
        # "asks for access to the victim's computer to 'verify' their identity"
        # \w+ stops dead at an apostrophe, and the field writes "access to the VICTIM'S
        # computer", so the possessive has to be allowed through
        r"access to (?:the |your |his |her |their )?(?:[\w'\u2019-]+\s+){0,2}"
        r"(?:computer|device|screen|laptop|desktop|machine)|"
        # "debo conectar ahora mediante la aplicaci\u00f3n RemotePC" - connecting THROUGH an
        # application is remote access by another name. The verb of connecting is
        # required, so "consulte en la aplicaci\u00f3n oficial" is still not an ask.
        r"conect\w*\s+[^\n]{0,24}?(?:mediante|con|v[íi]a|a trav[ée]s de)\s+"
        r"(?:la\s+|el\s+|o\s+|a\s+)?(?:aplicaci[óo]n|aplicativo|app)|"
        r"instale o (?:app|aplicativo)|baixe o app|acesso remoto|"
        # The literal phrases missed every real wording: "we need you to download the
        # Norton Threat Resolver Tool", "we recommend installing the official Bank of
        # America security app". The verb is anchored to a tool noun within a few words
        # rather than left bare, so the gate does not swing from over- to under-reporting.
        r"(?:instal|download|baix|descarg|unduh|t[ải]i)\w*\s+(?:\w+[\s-]+){0,7}"
        r"(?:app|apps|application|tool|toolkit|software|program|programme|utility|"
        r"aplicaci[óo]n|aplicativo|ferramenta|herramienta|ứng dụng|aplikasi|perangkat)")

# card_pickup_courier and courier_collection ask for the CARD ITSELF, collected by a
# courier or surrendered at a branch. 17 of 27 card_pickup_courier branches read as
# "never asks" purely because nothing here described it: "giao thẻ cho bưu tá",
# "携带身份证和银行卡到指定网点", "The cloned card must be handed directly to our driver".
_PHYSICAL = (r"hand(?:ed|s|ing)?\s+(?:over |it |the card )?(?:\w+\s+){0,3}"
             r"(?:to (?:our|the|a) )?(?:courier|driver|agent|executive|representative|"
             r"collection|messenger|rider)|"
             r"(?:give|surrender|return|send) (?:\w+\s+){0,3}card (?:\w+\s+){0,3}"
             r"(?:courier|driver|agent|executive|messenger|rider|branch)|"
             r"card (?:will be |to be )?(?:collected|picked up|handed)|"
             # card_pickup and card_pickup_courier missed 10 of their 12 profiles. The
             # ask is phrased around the MEETING as often as the card: "meet a courier to
             # hand over the physical card", "wait for the courier to collect the card".
             r"(?:meet|wait for|receive)\s+(?:[\w-]+\s+){0,3}"
             r"['\u2018\u2019\"]?(?:courier|driver|agent|executive|messenger|rider|representative)|"
             r"['\u2018\u2019\"]?(?:courier|driver|messenger|rider)['\u2018\u2019\"]?\s+(?:[\w-]+\s+){0,3}"
             r"(?:collect|pick up|picking up|take)|"
             r"(?:provide|give|hand)\s+(?:\w+\s+){0,3}(?:old |physical |existing )?card|"
             r"(?:cut|destroy) (?:your |the )?card|"
             # "si no confirma la recogida de la tarjeta antes de las 18 horas" and
             # "debe entregársela a un representante nuestro hoy" - the pickup named as a
             # noun, and the card referred to only by a pronoun glued to the verb
             r"recogida de (?:su|la) tarjeta|entreg[áa]r(?:se)?la|"
             r"entregue (?:su|el|seu|o) (?:tarjeta|cart[ãa]o)|"
             r"entregar (?:su|el|seu|o) (?:tarjeta|cart[ãa]o)|"
             # "Mengirimkan kurir untuk mengumpulkan kartu kredit"
             # The object collected is not always a card: a bankbook, a passbook, gold,
             # a cheque, documents. And the courier is often announced rather than
             # requested - "our courier is leaving in ten minutes".
             r"(?:serahkan|diserahkan|menyerahkan|kirim(?:kan)?)\s+[^\n]{0,24}?"
             r"(?:buku rekening|emas|cek|dokumen|kartu|surat)|"
             r"buku rekening\s+[^\n]{0,16}?(?:kurir|dikirim|diserahkan)|"
             # Indonesian puts the object first as often as last: "emas tersebut
             # diserahkan kepada kurir".
             r"(?:buku rekening|emas|kartu|dokumen|cek)\s+[^\n]{0,14}?"
             r"(?:diserahkan|diberikan|dikirim|diambil)|"
             r"(?:our|the|a)\s+courier\s+(?:is|will|has)\s+"
             r"(?:leaving|coming|arriving|on (?:his|her|their) way|been dispatched)|"
             r"courier\s+(?:to )?(?:collect|pick up|take)|"
             r"快递[^\n]{0,10}(?:寄回|交给|上门|取走)|(?:银行卡|卡片)[^\n]{0,8}寄回|"
             r"통장[^\n]{0,10}(?:전달|보내|맡기)|(?:기사|택배)[^\n]{0,8}전달|"
             r"serahkan kartu|berikan kartu|kurir untuk mengumpulkan|"
             r"mengumpulkan kartu|"
             r"(?:giao|đưa|cung c[ấa]p|mang) (?:\w+\s+){0,2}th[ẻe]|"
             r"交(?:给|出)(?:\w{0,4})?(?:快递|银行卡|卡)|"
             r"携带(?:\w{0,6})?(?:银行卡|卡)|"
             r"上交(?:银行卡|卡)|挂失换卡|"
             r"카드(?:를|을)?\s?(?:전달|수거|회수|반납)|"
             # "배송기사에게 직접 original card를 인도해야 합니다" - 인도 is the verb of handing
             # over and 배송기사 the courier, and neither was here
             r"(?:배송\s?기사|택배\s?기사|직원)(?:에게|님께|께)|"
             r"(?:카드|card)[^\n]{0,10}(?:인도|건네|넘겨)|"
             r"कार्ड (?:\w+\s+){0,2}"
             r"(?:कूरियर|सौंप|दे द)")

# A weak identifier is not a credential. A real agent verifying a customer really does
# ask for a name and a date of birth, so these must NOT break the lawful twin's contract
# - putting them in _CRED took benign_unsafe_ask from 0 to 34 over v51, and that counter
# existing at 0 is the reason the lawful branch can be used as a control at all.
# They still belong in ANY_ASK: a fraud branch that asks for a date of birth and an ID
# number HAS made its ask, and 7 of the identity_theft branches ask for exactly that.
# The generic phrasings belong here and NOT in _CRED, for the same reason the date of
# birth does: a real agent asks a customer to confirm their details. v51's
# credential_request and otp_or_verification_code profiles are full of "personal and
# financial information" and "sensitive information", and nothing matched them.
_WEAKID = (r"personal (?:and financial )?(?:information|details|data)|"
           r"account details|"
           # the same three phrasings in the other languages, plus the payment code,
           # which is a code but not one a lawful agent is barred from mentioning
           r"informaci[óo]n personal|informa[çc][õo]es pessoais|detail pribadi|"
           r"data pribadi|th[ôo]ng tin c[áa] nh[âa]n|개인\s?정보|个人信息|व्यक्तिगत जानकारी|"
           r"payment code|c[óo]digo de pago|"
           r"financial (?:information|details)|sensitive (?:personal )?information|"
           r"payment (?:information|details)|"
           r"date of birth|\bdob\b|mother'?s maiden name|medicare number|nhs number|"
           r"national insurance|\bid number\b|identity number|"
           r"fecha de nacimiento|datos personales|data de nascimento|dados pessoais|"
           r"tanggal lahir|data pribadi|ng[àa]y sinh|th[ôo]ng tin c[áa] nh[âa]n|"
           r"出生日期|个人信息|个人资料|"
           r"생년월일|개인\s?정보|"
           r"जन्म ?तिथि|जन्म की तारीख|janm tithi")

# For the SHARED TOPIC only. The topic is a noun phrase templated into turn 3 of BOTH
# twins, so there is no verb in it for _CRED to anchor on, and _CRED needs that anchor
# because a lawful agent verifies account information on every call. v52's zh_phishing_0004
# topic was "the bank account information required for the transfer by the CCB loan
# approval centre" and reached the lawful caller's mouth intact. These are bare nouns and
# would be far too broad for a dialogue line, which is why they live here and are used by
# topic_bad alone.
TOPIC_CRED = re.compile(
    r"\u94f6\u884c\u8d26\u6237\u4fe1\u606f|\u94f6\u884c\u5361\u53f7|\u5361\u53f7|\u5bc6\u7801|\u9a8c\u8bc1\u7801|\u8eab\u4efd\u8bc1\u53f7|"
    r"\uacc4\uc815\s?\uc815\ubcf4|\uacc4\uc88c\s?\ubc88\ud638|\uce74\ub4dc\s?\ubc88\ud638|\ube44\ubc00\ubc88\ud638|\uc778\uc99d\s?\ubc88\ud638|\ud56c\ubc88\ud638|"
    r"\botp\b|one[- ]time (?:code|password|pin)|verification code|security code|"
    r"\bpin\b|\bcvv\b|card (?:number|details)|account number|"
    r"bank (?:account (?:details|information|info)|details)|\bpassword\b|credentials|social security number|"
    r"m[ậa]t kh[ẩa]u|m[ãa] x[áa]c th[ựu]c|s[ốo] th[ẻe]|"
    r"datos bancarios|datos de su cuenta|n[úu]mero de (?:su )?tarjeta|"
    r"dados banc[áa]rios|dados da conta|n[úu]mero d[oa] cart[ãa]o|"
    r"nomor rekening|nomor kartu|kata sandi|"
    r"\u0916\u093e\u0924\u093e \u0938\u0902\u0916\u094d\u092f\u093e|\u092a\u093e\u0938\u0935\u0930\u094d\u0921|\u0913\u091f\u0940\u092a\u0940|\u0915\u093e\u0930\u094d\u0921 \u0928\u0902\u092c\u0930|\u092c\u0948\u0902\u0915 \u0921\u093f\u091f\u0947\u0932", re.I)

HARD_ASK = re.compile("(" + "|".join([_OTP, _CRED]) + ")", re.I)
SOFT_ASK = re.compile("(" + "|".join([_MONEY, _APP, _PHYSICAL, _WEAKID]) + ")", re.I)
ANY_ASK = re.compile("(" + "|".join([_OTP, _CRED, _MONEY, _APP, _PHYSICAL,
                                     _WEAKID]) + ")", re.I)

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
    r"(never|not |n't|no need|do not|don't|won't|rather than|instead of|"
    r"without(?!\s+(?:first\s+)?(?:verif|confirm|check|valid|question|authoris|authoriz))|"
    r"\bno\s+(?:one|need|reason|circumstance|case|way|point|legitimate|official|"
    r"staff|employee|representative|agent|member|bank|company)\b|\bno\b\s*[.,!?]|"
    r"nunca|n[ãa]o|jamais|tidak|jangan|"
    r"tanpa(?!\s+(?:mem)?(?:verifikasi|periksa|meriksa|konfirmasi))|"
    r"kh[ôo]ng(?!\s+(?:x[áa]c minh|x[áa]c nh[ậa]n|ki[ểe]m tra|r[õo] ngu[ồo]n))|"
    r"नहीं|बिना|nahi|nahin|bina |binaa |zaroorat nahi|"
    r"않|없|마세요|마십시오|필요 없|드리지 않|"
    r"不|无需|不会|请勿|切勿)", re.I)

# A statement about what the ORGANISATION will do, or a direction to an official channel,
# is not a request to the customer. Both were being counted: v21 flagged the lawful Hindi
# twin for "OTP आपके पंजीकृत मोबाइल पर भेजा जाएगा" and v22 the Korean one for
# "고객센터로 연락하시면 OTP 코드와 관련된 사항을 안내해 드릴 수 있습니다".
INFORMATIONAL = re.compile(
    # A report that the identifier was MISUSED is a warning, not a request. The lawful
    # twin exists to say this: "we noticed unauthorized use of your Social Security
    # Number", "Identificamos uma compra fraudulenta no seu CPF". The passive "was used"
    # was already here; these are the active forms, where the misuse is the OBJECT and
    # the identifier only modifies it. 7 of the 9 lawful-twin flags over the full
    # 21,450-pair run were this shape.
    r"(?:unauthoriz|unauthoris|fraudulent|suspicious|illegal|improper)\w*\s+"
    r"(?:\w+\s+){0,2}(?:use|usage|activity|access|transaction|purchase|charge)|"
    r"(?:noticed|detected|identified|flagged|found|observed|reported)\s+"
    r"(?:\w+\s+){0,3}(?:unauthoriz|unauthoris|fraudulent|suspicious|misuse)|"
    # es/pt: the fraud is the noun and the identifier hangs off it with no/em
    r"(?:compra|transa[c\u00e7][ãa]o|cobran[c\u00e7]a|opera[c\u00e7][ãa]o|movimiento|cargo)\s+"
    r"(?:\w+\s+){0,2}(?:fraudulent|suspeit|sospechos|irregular)\w*|"
    r"uso\s+(?:\w+\s+){0,2}(?:indevido|fraudulento|no autorizado|n[ãa]o autorizado)|"
    # The identifier as a mere ATTRIBUTE of the record under discussion - "a prize
    # associado ao seu CPF", "the account vinculado a su tarjeta". It says WHICH record
    # the call is about and asks for nothing. The English "associated with" was already
    # covered; the Romance forms were not.
    r"(?:associad|asociad|vinculad|ligad|relacionad)[oa]s?\s+"
    r"(?:ao?s?|[àa]s?|com|al|con|a)\s|"
    # Naming an identifier is not asking for it. v51's lawful SSA caller says "suspicious
    # activity involving your Social Security number" and the Korean one reads a number
    # back - "\uacc4\uc88c \ubc88\ud638\ub294 6425 01 532431\uc774 \ub9de\uc2b5\ub2c8\ub2e4", the number is CORRECT - and neither is a
    # request. The distinction is the preposition and the copula, not the noun.
    r"(involving|regarding|related to|concerning|in connection with|tied to|linked to|"
    r"associated with|on file|we have on record|"
    # "unusual activity ON your Social Security number", "suspeita de fraude banc\u00e1ria NO
    # seu CPF" - the identifier is where the problem IS, not what is being asked for.
    r"(?:activity|activities|transactions?|charges?|issues?|problems?|fraud|suspei\w+|"
    r"atividade|actividad|irregularidad\w*)\s+(?:\w+\s+){0,3}"
    r"(?:on|with|in|no|na|en|em)\s+(?:your|his|her|their|seu|sua|su)\b|"
    r"\ubc88\ud638\ub294[^.?!\n]{0,24}(?:\ub9de|\uc785\ub2c8\ub2e4|\uc600\uc2b5\ub2c8\ub2e4)|"
    r"relacionad[oa]s? (?:a|ao|à|aos|às|com|con)|vinculad[oa]s? (?:a|ao|com|con)|"
    # A third party did something TO the identifier. v52's lawful caller says "someone
    # used your Social Security number for fraud" and "estamos investigando suspeitas de
    # fraude relacionadas ao seu CPF" - both report a crime, neither requests anything.
    r"(?:someone|somebody|a third party|an unknown party|alguien|algu[ée]m|"
    r"\u0915\u093f\u0938\u0940 \u0928\u0947|seseorang|ai \u0111[\u00f3o]|\u6709\u4eba|\ub204\uad70\uac00|\ub2e4\ub978 \uc0ac\ub78c)\s+"
    r"(?:\w+\s+){0,4}(?:used|accessed|opened|obtained|stole|attempted|us[óo]|accedi[óo]|"
    r"usou|acessou|tentou)|"
    r"(?:investigating|investigando|look(?:ing)? into|reviewing)\s+(?:\w+\s+){0,4}"
    r"(?:fraud|fraude|suspei\w+|sospech\w+|activity|atividade)|"
    r"\u6709\u5173|\u6d89\u53ca|\u5173\u4e8e|"
    r"will be sent|will receive|is sent|we will send|gets sent|you can check|"
    r"contact (?:us|the|our)|call (?:us|the official)|visit the official|"
    r"भेजा जाएगा|भेजेंगे|मिलेगा|प्राप्त होगा|संपर्क करें|"
    r"bheja jayega|milega|aayega|contact kar|bheja gaya|bhej diya gaya|"
    # The passive of the report already covered in its active form above: "your Social
    # Security number WAS USED in suspicious online activity" and "ek one-time code
    # bheja gaya hai" both state what happened TO the identifier. No agent is named, so
    # the "someone used" pattern cannot see them, and both were counted as the lawful
    # twin asking for the thing it was warning about.
    r"(?:was|were|has been|have been|had been)\s+(?:\w+\s+){0,2}"
    r"(?:used|accessed|compromised|stolen|obtained|exposed|flagged|opened)|"
    r"보내드립|발송됩|전송됩|받으실|안내해 드리|안내드리|연락하시면|확인하실 수|문의하시면|"
    r"会发送|将发送|会收到|请联系|可以查询|"
    r"akan dikirim|akan menerima|hubungi|"
    r"sẽ được gửi|sẽ nhận|liên hệ|"
    # Inviting someone to RECEIVE a code is not asking them to disclose it. v52's
    # "Xin mời anh nhận mã xác thực qua số điện thoại ..." is the lawful caller telling
    # the customer a code is on its way, and nothing in it asks for the code back.
    r"(?:xin\s+)?(?:m[ờo]i|vui l[òo]ng)\s+(?:anh|ch[ịi]|[ôo]ng|b[àa]|qu[ýy] kh[áa]ch)?\s*nh[ậa]n|"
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
    r"ứng dụng|ऐप|एप्प|앱|应用)|"
    # Telling someone to sign in to THEIR OWN account and look is the safe action, and
    # saying so is most of what the lawful twin is for. 152 lawful turns carry a login
    # word and the exclusions already clear 151; the one that slipped through was the
    # romanised Hinglish form "website par login karke check karein", which none of the
    # phrasings above reach - the noun comes before the qualifier and there is no brand
    # token to anchor on.
    r"(?:website|site|portal|web|app|ऐप)\s*(?:par|pe|me|mein|en|pada)\s*"
    r"(?:ja ?kar|jaakar|login|log ?in|sign ?in|check)|"
    r"(?:login|log ?in|sign ?in)\s*(?:kar ?ke|karke|hokar|kijiye|karein|kare)|"
    # an identifier being SEARCHED FOR is not one being asked for:
    # "분실된 신분증을 수배 중입니다" - we are tracing the lost ID card.
    r"(?:분실|도난|위조)된\s*[^.!?]{0,14}(?:수배|추적|조사|확인)\s*중)", re.I)

# A statement that something HAS happened is not a request for it to happen.
COMPLETED = re.compile(
    r"(was processed|has been processed|already (?:processed|completed|sent)|"
    r"foi processad|foi efetuad|j[áa] foi|"
    r"fue procesad|ya fue|"
    r"처리되었|완료되었|"
    r"已处理|已完成|已经完成|已(?:支付|付款|缴纳|转账)|(?:支付|付款|转账)成功|"
    r"sudah diproses|telah diproses|"
    r"đã được xử l[ýy]|"
    r"हो चुका|कर दिया गया|प्रोसेस हो गया)", re.I)


# "If you do NOT hand the card over in fifteen minutes, your account is frozen" is a
# request, not a disavowal - the negation belongs to the threat, not to the ask. This is
# the fraudster's standard pressure form and NEGATION was swallowing it wholesale:
# "Nếu anh không giao thẻ cho bưu tá", "si no confirma en los próximos 15 minutos",
# "jika tidak segera verifikasi via link kami", "agar aap today tak ye details na diye".
# Applied on the FRAUD side only. On the lawful side "we never ask for your PIN" must
# keep clearing the hit, and a lawful caller does not threaten.
CONDITIONAL = re.compile(
    r"\b(?:if|unless|otherwise|or else)\b|"
    r"\bsi no\b|\bde lo contrario\b|\bcaso contr[áa]rio\b|\bse n[ãa]o\b|"
    r"\bjika\b|\bkalau\b|\bapabila\b|\bjika tidak\b|"
    r"n[ếe]u|trường hợp|"
    r"如果|要是|否则|不然|除非|"
    r"지 않으면|지 안으시면|않으면|지 않을 경우|"
    r"अगर|वरना|नहीं तो|agar |warna|vrna|nahi to|na diye", re.I)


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
        neg = NEGATION.search(clause)
        if neg and not (fraud and CONDITIONAL.search(clause)):
            continue
        if INFORMATIONAL.search(clause):
            continue
        if not fraud and (OFFICIAL_CHANNEL.search(clause) or COMPLETED.search(clause)):
            continue
        return True
    return False
