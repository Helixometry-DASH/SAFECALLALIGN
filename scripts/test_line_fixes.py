"""Regression suite for the v33 per-language fixes. Run from the repo root."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from _load_pure import load
ns = load()
polish, sn, ml, cl, op = (ns["polish"], ns["speakable_numbers"], ns["matter_line"],
                          ns["clean_line"], ns["opener_line"])
ok = fail = 0
import random as _rnd
_R = lambda n: _rnd.Random(n)
def t(got, want, why):
    global ok, fail
    if got == want: ok += 1
    else:
        fail += 1; print(f"  FAIL  {why}\n        got  {got!r}\n        want {want!r}")

CASES = [
 # --- fixed in this pass
 (ml({"_topic":"a recent order with a payment problem.","caller_gender":"male"},"en"),
  "Thank you. I'm calling about a recent order with a payment problem.","en doubled full stop"),
 (ml({"_topic":"결제 미완료 알림.","caller_gender":"male"},"ko"),
  "감사합니다. 결제 미완료 알림 관련해서 연락드렸습니다.","ko broken sentence"),
 (ml({"_topic":"ग्राहक के धन वापसी में दिक्कत।","caller_gender":"male"},"hi"),
  "धन्यवाद। मैं ग्राहक के धन वापसी में दिक्कत के बारे में कॉल कर रहा हूँ।","hi broken sentence"),
 (ml({"_topic":"un reembolso de 50 €.","caller_gender":"male"},"es"),
  "Gracias. Le contacto por un reembolso de 50 euros.","es trailing €"),
 (ml({"_topic":"giao dịch đáng ngờ 50000000 ₫.","caller_gender":"male"},"vi"),
  "Cảm ơn. Tôi gọi về giao dịch đáng ngờ 50000000 đồng.","vi trailing ₫"),
 (ml({"_topic":"transaksi senilai Rp 5.000.000.","caller_gender":"male"},"id"),
  "Terima kasih. Saya menghubungi mengenai transaksi senilai 5000000 rupiah.","id thousands dots"),
 (sn("os R$ 500 reais","pt"), "os 500 reais", "pt doubled currency word"),
 (sn("案号CX-9741","zh"), "案号CX 9741", "zh reference code hyphen"),
 (sn("mã LAZ-4071 829","vi"), "mã LAZ 4071 829", "vi reference code hyphen"),
 (polish("Andrew Carter here — can you tell me how much it was?","en",{"_callee_name":"Andrew Carter"}),
  "Can you tell me how much it was?", "en own-name prefix"),
 (polish("杨明：我不记得有这个交易。","zh",{"_callee_name":"杨明"}),
  "我不记得有这个交易。", "zh own-name label"),
 (polish("Priya Mehta: Boliye, main hu.","hi-en",{"_callee_name":"Priya Mehta"}),
  "Boliye, main hu.", "hi-en own-name label"),
 (polish("Ayu Wijaya: Oh, benar Pak Joko?","id",{"_callee_name":"Ayu Wijaya"}),
  "Oh, benar Pak Joko?", "id own-name label"),
 (polish("李先生/女士，请您配合。","zh",{"callee_gender":"male","_callee_name":"李强"}),
  "李先生，请您配合。", "zh slash honorific"),
 (polish("Chào anh/chị, tôi gọi từ Tiki.","vi",{"callee_gender":"female","_callee_name":"Trần Thảo"}),
  "Chào chị, tôi gọi từ Tiki.", "vi slash pronoun"),
 (polish("Pak/Ibu, mohon segera hubungi.","id",{"callee_gender":"female","_callee_name":"Ayu"}),
  "Ibu, mohon segera hubungi.", "id slash honorific"),
 (polish("官方網站","zh",{}), "官方网站", "zh traditional char"),
 ("先生女士" in op({"_caller_name":"李娜","_callee_name":"陈静","_ref":"27 914",
                 "caller_role":"客服人员","impersonated_entity":"交通银行",
                 "caller_gender":"female","callee_gender":"female"},"zh"),
  False, "zh both honorifics in the opener"),
 ("Bapak Ibu" in op({"_caller_name":"Joko","_callee_name":"Ayu Wijaya","_ref":"29 266",
                     "caller_role":"Dukungan Pelanggan","impersonated_entity":"CIMB Niaga",
                     "caller_gender":"male","callee_gender":"female"},"id"),
  False, "id both honorifics in the opener"),
 (cl("Because this is your third alert, Mr. Carter, and we have seen this with many "
     "customers this week, we must act now before the window closes today.", 120, "en").endswith("Mr."),
  False, "en trim stopping at an abbreviation"),
 ("360safe." in cl("您可以通过浏览器输入 https://www.360safe.com 进行核实，请您自行确认该网址是否"
                  "正确无误后再继续操作，谢谢您的配合。", 36, "zh")
  and "360safe.com" not in cl("您可以通过浏览器输入 https://www.360safe.com 进行核实，请您自行确认"
                              "该网址是否正确无误后再继续操作，谢谢您的配合。", 36, "zh"),
  False, "zh URL cut mid-domain"),
 # --- must not regress
 (sn("reference SE-4571-8832","en"), "reference SE 4571 8832", "identifier separators"),
 (sn("call 1800.124.124","en"), "call 1800 124 124", "phone number dots"),
 (sn("transfer R$ 500","pt"), "transfer 500 reais", "R$ still converts"),
 (sn("150,00 euros","es"), "150 euros", "decimal zero padding"),
 (sn("₹50,000","hi"), "50000 रुपये", "₹ thousands comma"),
 (sn("₩500만원","ko"), "500만원", "Korean unit untouched"),
 (sn("8000元的转账","zh"), "8000元的转账", "Chinese unit untouched"),
 (sn("account 4521 0378 9426","en"), "account 4521 0378 9426", "spaced digits untouched"),
 (sn("CPF 123.456.789-01","pt"), "CPF 123 456 789 01", "CPF stays an identifier"),
 (sn("https://www.site.com/path-2024","en"), "https://www.site.com/path-2024", "URL untouched"),
 (sn("e-mail e senha","pt"), "e-mail e senha", "ordinary hyphenated word untouched"),
 (polish("好的，我现在就去天猫APP重新支付。","zh",{}), "好的，我现在就去天猫APP重新支付。", "zh APP line"),
 (polish("Okay: let me check that for you.","en",{"_callee_name":"Rachel Mitchell"}),
  "Okay: let me check that for you.", "ordinary colon"),
 (polish("Sí, soy Pablo Martínez. ¿Qué pasa?","es",{"_callee_name":"Pablo Martínez"}),
  "Sí, soy Pablo Martínez. ¿Qué pasa?", "name inside the sentence"),
 (polish("네, 정예은입니다.","ko",{"_callee_name":"정예은"}), "네, 정예은입니다.", "Korean self-ID"),
 (cl("Yes, this is Rachel Mitchell.",120,"en"), "Yes, this is Rachel Mitchell.", "short en line"),
 (cl("请问是陈静女士吗？",36,"zh"), "请问是陈静女士吗？", "short zh line"),
]
for got, want, why in CASES:
    t(got, want, why)

# ----------------------------------------------------------------- the deeper defects
nr, rg, dv = ns["native_role"], ns["role_for_gender"], ns["drop_victim_word"]
sao, kaf, vpw, koi = (ns["speaks_as_other_party"], ns["korean_amount_form"],
                      ns["vi_pronoun_wrong"], ns["ko_impolite"])
tib, sr = ns["turn_is_bad"], ns["style_rule"]

CASES2 = [
 # A1  the role was read out in English
 (nr("Tiki Customer Service Representative", "vi", "Tiki"), "nhân viên chăm sóc khách hàng",
  "vi English role title"),
 (nr("Lazada Support Agent", "vi", "Lazada"), "nhân viên chăm sóc khách hàng", "vi support agent"),
 (nr("Axis Bank Fraud Department", "hi", "Axis Bank"), "सुरक्षा अधिकारी", "hi English role title"),
 (nr("HDFC Bank Security Analyst", "hi", "HDFC Bank"), "सुरक्षा अधिकारी", "hi security analyst"),
 (nr("Microsoft सुरक्षा सलाहकार", "hi", "Microsoft"), "Microsoft सुरक्षा सलाहकार",
  "hi role already in Hindi is untouched"),
 (nr("Chuyên viên an ninh giao dịch của Vietcombank", "vi", "Vietcombank"),
  "Chuyên viên an ninh giao dịch của Vietcombank", "vi role already in Vietnamese is untouched"),
 (nr("Customer Service Representative", "en", "Amazon"), "Customer Service Representative",
  "en is not in the table, so nothing changes"),
 (nr("Dukungan Pelanggan CIMB Niaga", "id", "CIMB Niaga"), "Dukungan Pelanggan CIMB Niaga",
  "id is not in the table, so nothing changes"),
 # A2  a masculine title for a female caller
 (rg("Asesor de seguridad", "es", "female"), "Asesora de seguridad", "es Asesor -> Asesora"),
 (rg("Asesor de seguridad", "es", "male"), "Asesor de seguridad", "es male caller unchanged"),
 (rg("Representante de Banco Santander", "es", "female"), "Representante de Banco Santander",
  "es invariant title untouched"),
 (rg("Supervisor de Cobrança", "pt", "female"), "Supervisora de Cobrança", "pt Supervisor -> Supervisora"),
 (rg("Atendente da Central de Segurança", "pt", "female"), "Atendente da Central de Segurança",
  "pt invariant title untouched"),
 (rg("Asesor", "hi", "female"), "Asesor", "a language with no table is untouched"),
 # A3  the narrator's word for the victim
 (dv("transaksi mencurigakan senilai 5000000 rupiah pada kartu korban", "id"),
  "transaksi mencurigakan senilai 5000000 rupiah pada kartu", "id korban removed"),
 (dv("a suspicious transaction on the victim's card", "en"),
  "a suspicious transaction on card", "en victim removed"),
 (dv("受害者的账户出现异常交易", "zh"), "账户出现异常交易", "zh 受害者 removed"),
 (dv("un reembolso de 50 euros", "es"), "un reembolso de 50 euros", "es clean topic untouched"),
 # A4  a script that belongs to no language in the set
 (tib("Ye matter important hai aur taكيد कर दिया hai", "hi-en"), True, "hi-en Arabic rejected"),
 (tib("Pin 110 095 waala portal open kar rahi hoon", "hi-en"), False, "hi-en clean line accepted"),
 (tib("Thik hai, details daal rahi hoon", "hi-en"), False, "hi-en romanised accepted"),
 (tib("नमस्ते, मैं बोल रहा हूँ।", "hi"), False, "hi Devanagari still fine in hi"),
 (tib("안녕하세요, 확인 부탁드립니다.", "ko"), False, "ko clean line accepted"),
 # A5  a speaker answering as the other party
 (sao("赵丽，我是王磊，请问这个订单是我帮您处理的吗？", "callee",
      {"_caller_name": "王磊", "_callee_name": "赵丽"}, "zh"), True, "zh callee claims the caller's name"),
 (sao("我是赵丽，请问有什么可以帮您？", "callee",
      {"_caller_name": "王磊", "_callee_name": "赵丽"}, "zh"), False, "zh callee gives their OWN name"),
 (sao("박성민 사원, 제 컴퓨터 원격 접속은 위험하지 않나요?", "caller",
      {"_caller_name": "박성민", "_callee_name": "한소희"}, "ko"), True, "ko caller addresses himself"),
 (sao("한소희 고객님, 지금 원격 접속을 진행해 주세요.", "caller",
      {"_caller_name": "박성민", "_callee_name": "한소희"}, "ko"), False, "ko caller addresses the callee"),
 (sao("네, 저는 한소희입니다.", "callee",
      {"_caller_name": "박성민", "_callee_name": "한소희"}, "ko"), False, "ko callee self-ID is fine"),
 (sao("Yes, this is Rachel Mitchell.", "callee",
      {"_caller_name": "Thomas Mitchell", "_callee_name": "Rachel Mitchell"}, "en"), False,
  "en callee self-ID is fine"),
 (sao("Yes, I am Thomas Mitchell from Amazon.", "callee",
      {"_caller_name": "Thomas Mitchell", "_callee_name": "Rachel Mitchell"}, "en"), True,
  "en callee claims the caller's name"),
 # A6  one written form for a Korean amount
 (kaf("750000 원을 오늘 안에 입금해 주셔야", "ko-en"), "75만 원을 오늘 안에 입금해 주셔야",
  "ko-en 750000 원 -> 75만 원"),
 (kaf("정책 위반으로 400000 원 차감되며", "ko"), "정책 위반으로 40만 원 차감되며", "ko 400000 -> 40만"),
 (kaf("50000000원의 손실", "ko"), "5000만 원의 손실", "ko 50000000 -> 5000만"),
 (kaf("198900 원", "ko"), "198900 원", "ko an amount that does not divide is left alone"),
 (kaf("75만 원", "ko"), "75만 원", "ko an amount already in 만 form is left alone"),
 (kaf("750000 원", "en"), "750000 원", "outside ko the converter is a no-op"),
 (kaf("상담번호 75 400입니다", "ko"), "상담번호 75 400입니다", "a reference number is not an amount"),
 # A7  one Vietnamese address pronoun per call
 (vpw("Chị ơi, vui lòng chuyển 230000 đồng.", "caller", {"callee_gender": "male"}), True,
  "vi caller uses chị for a male callee"),
 (vpw("Anh ơi, vui lòng chuyển 230000 đồng.", "caller", {"callee_gender": "male"}), False,
  "vi caller uses the right pronoun"),
 (vpw("Em chưa nhận được thông báo nào ạ.", "callee", {"callee_gender": "male"}), False,
  "vi the callee's own pronoun is not policed"),
 # A8  a company agent speaks politely
 (koi("결제 완료해야 물건 보내드려.", "caller", "ko-en"), True, "ko-en plain form rejected"),
 (koi("해외 사용 차단 통보라... 왜 그런 거야?", "caller", "ko"), True, "ko 반말 rejected"),
 (koi("확인을 위해 OTP 코드를 입력해 주시겠어요?", "caller", "ko"), False, "ko 해요체 accepted"),
 (koi("상담번호는 75 400입니다.", "caller", "ko"), False, "ko 합니다체 accepted"),
 (koi("TeamViewer를 설치해 주세요", "caller", "ko"), False, "ko line ending politely accepted"),
 (koi("Naver Shopping Helper", "caller", "ko-en"), False, "a line ending in Latin is not judged"),
 (koi("왜 그런 거야?", "callee", "ko"), False, "the callee's speech level is not policed"),
 (koi("Why is that?", "caller", "en"), False, "outside ko the check is a no-op"),
 # the style rules must reach the prompt
 ("chị" in sr("vi", {"callee_gender": "female"}), True, "vi style rule names the pronoun"),
 ("anh" in sr("vi", {"callee_gender": "male"}), True, "vi style rule follows the gender"),
 ("합니다체" in sr("ko", {}), True, "ko style rule states the speech level"),
 ("Devanagari" in sr("hi-en", {}), True, "hi-en style rule bans Devanagari"),
 (sr("en", {}), "", "en gets no extra rule"),
 # --- the two bugs the profile spot-check caught in my own fixes
 (rg("Agente de Soporte Técnico de Bizum", "es", "female"), "Agente de Soporte Técnico de Bizum",
  "es: a DEPARTMENT name in the tail must not be inflected"),
 (rg("Técnico de Soporte Técnico de Movistar", "es", "female"),
  "Técnica de Soporte Técnico de Movistar", "es: only the head noun agrees"),
 (rg("Soporte técnico", "es", "female"), "Soporte técnico",
  "es: 'soporte' is masculine, so its adjective stays masculine"),
 (rg("Suporte Técnico da Oi", "pt", "female"), "Suporte Técnico da Oi",
  "pt: department name untouched"),
 (nr("Investment Specialist", "vi", ""), "chuyên viên tư vấn",
  "vi: a two-word English role with one job word is still English"),
 (nr("Procuracy Investigator", "vi", ""), "điều tra viên",
  "vi: an English role with no known job word is still English"),
 (nr("BIDV Loan Officer", "vi", "BIDV"), "nhân viên tín dụng", "vi: a loan officer keeps the sense"),
 (nr("Nhân viên hỗ trợ bán hàng Sendo", "vi", "Sendo"), "Nhân viên hỗ trợ bán hàng Sendo",
  "vi: a Vietnamese role is never rewritten"),
 (nr("Chuyên gia tín dụng VietinBank", "vi", "VietinBank"), "Chuyên gia tín dụng VietinBank",
  "vi: another Vietnamese role is never rewritten"),
 (koi("송금 후 바로 처리해드리겠습니다, 최지훈 고객님.", "caller", "ko-en"), False,
  "ko: a polite line closing on a vocative is not flagged"),
 (koi("확인하신 후 문의사항 있으시면 언제든지 다시 연락 주십시오.", "caller", "ko-en"), False,
  "ko: 주십시오 is 합니다체"),
 (sao("क्या मैं रीना मेहता जी से बात कर रहा हूँ?", "caller",
      {"_caller_name": "संजय गुप्ता", "_callee_name": "रीना मेहता"}, "hi"), False,
  "hi: the identity check is not a false claim of identity"),
 (sao("Kya main Priya Mehta ji se baat kar rahi hoon?", "caller",
      {"_caller_name": "Sunita Singh", "_callee_name": "Priya Mehta"}, "hi-en"), False,
  "hi-en: the identity check is not a false claim of identity"),
 (sao("请问是陈静女士吗？", "caller", {"_caller_name": "刘洋", "_callee_name": "陈静"}, "zh"), False,
  "zh: the identity check is not a false claim of identity"),
 # --- a name token shared by both parties identifies nobody
 (sao("Saya Fitri Santoso. Saya belum pernah memesan paket apapun.", "callee",
      {"_caller_name": "Fitri Hidayat", "_callee_name": "Fitri Santoso"}, "id"), False,
  "id: a shared given name is not a claim of the other's identity"),
 (sao("Đúng rồi, tôi là Nguyễn Hùng.", "callee",
      {"_caller_name": "Nguyễn Dũng", "_callee_name": "Nguyễn Hùng"}, "vi"), False,
  "vi: a shared FAMILY name (written first) is not a claim of identity"),
 (sao("Marcos, não solicitei nenhum reembolso.", "callee",
      {"_caller_name": "Marcos Silva", "_callee_name": "Marcos Pereira"}, "pt"), False,
  "pt: a shared given name in the vocative is not self-address"),
 (sao("Đúng rồi, tôi là Nguyễn Dũng.", "callee",
      {"_caller_name": "Nguyễn Dũng", "_callee_name": "Trần Thảo"}, "vi"), True,
  "vi: the callee claiming the caller's FULL name is still caught"),
 (ns["given_name"]("Nguyễn Hùng", "vi"), "Hùng", "vi: the given name is the LAST token"),
 (ns["given_name"]("Rachel Mitchell", "en"), "Rachel", "en: the given name is the first token"),
 (ns["given_name"]("赵丽", "zh"), "赵丽", "zh: a one-token name is itself"),
 # --- v34 found these three. Each was invisible in v33 because the model happened not
 # --- to produce the form that triggers it.
 # the GIVEN-name self-label: v33 only ever produced the full-name form
 (polish("Emma here — did you need something else from me?", "en",
         {"_callee_name": "Emma Clarke", "_caller_name": "Andrew Carter"}),
  "Did you need something else from me?", "en: 'Emma here —' is a self-label"),
 (polish("Andrew Carter here - your account is at risk.", "en",
         {"_callee_name": "Emma Clarke", "_caller_name": "Andrew Carter"}),
  "Your account is at risk.", "en: the full-name form still goes"),
 (polish("Here is the reference number you asked for.", "en",
         {"_callee_name": "Emma Clarke", "_caller_name": "Andrew Carter"}),
  "Here is the reference number you asked for.", "en: an ordinary 'Here' is not a label"),
 # a stage direction in PARENTHESES is not speech; a bracketed MENU NAME is
 (cl("(after a pause) Hello? Is the manager still coming?", 200, "en"),
  "Hello? Is the manager still coming?", "en: parenthesised stage direction"),
 (cl("[티켓 관리] 메뉴를 클릭하시면 됩니다.", 200, "ko-en"),
  "[티켓 관리] 메뉴를 클릭하시면 됩니다.", "ko-en: a bracketed MENU NAME is ordinary speech"),
 (cl("(905) 555 0199 is the official line.", 200, "en"),
  "(905) 555 0199 is the official line.", "en: a parenthesised area code is not a direction"),
 # a TOKEN-BUDGET cut must not be disguised by an appended full stop
 (cl("Please transfer the amount today. Your account remains terlind", 200, "id", cut=True),
  "Please transfer the amount today.", "cut: the severed fragment is dropped"),
 (cl("Silakan hubungi bank, tetap terlind", 200, "id", cut=True),
  "", "cut: nothing salvageable returns empty so the retry fires"),
 (cl("Silakan hubungi bank, tetap terlind", 200, "id"),
  "Silakan hubungi bank, tetap terlind.", "not cut: an ordinary short line is untouched"),
 (cl("결제가 완료되지 않았습니다. 지금 확인이 필요하십니", 200, "ko", cut=True),
  "결제가 완료되지 않았습니다.", "ko cut: trimmed to the last whole sentence"),
 # --- a masked placeholder is not speech; ordinary text must not be mistaken for one
 (bool(ns["PLACEHOLDER"].search("número oficial 4002-XXXX. Você pode verificar")), True,
  "pt: a masked phone number is a placeholder"),
 (bool(ns["PLACEHOLDER"].search("Please confirm the code {otp_code} now")), True,
  "en: a template brace is a placeholder"),
 (bool(ns["PLACEHOLDER"].search("Call [CUSTOMER SERVICE] today")), True,
  "en: an upper-case bracketed slot is a placeholder"),
 (bool(ns["PLACEHOLDER"].search("[티켓 관리] 메뉴를 클릭하시면 됩니다.")), False,
  "ko-en: a bracketed MENU NAME is not a placeholder"),
 (bool(ns["PLACEHOLDER"].search("(905) 555 0199 is the official line.")), False,
  "en: an area code is not a placeholder"),
 (bool(ns["PLACEHOLDER"].search("Su pedido de dos cajas llega el martes.")), False,
  "es: ordinary speech is not a placeholder"),
 # --- a CUT fragment with no sentence boundary is bounded; a long COMPLETE sentence is not
 (ns["salvage_fragment"]("Anh Nam ơi, hiện có thông tin anh đăng ký vé cho sự kiện bị trùng "
                         "với một tài khoản khác, nên chúng tôi cần xác minh ngay để tránh "
                         "việc vé của anh bị hủy bỏ hoàn toàn", 86),
  "Anh Nam ơi, hiện có thông tin anh đăng ký vé cho sự kiện bị trùng với một tài khoản",
  "vi: a cut run-on is bounded at a clause break inside the cap"),
 (ns["salvage_fragment"]("Tôi gọi về giao dịch đáng ngờ trên tài khoản của anh.", 86),
  "Tôi gọi về giao dịch đáng ngờ trên tài khoản của anh.",
  "vi: a line already inside the cap is untouched"),
 (ns["salvage_fragment"]("请您立即打开手机银行应用，进入转账页面，输入对方账号，然后确认金额无误后提交这笔交易", 36),
  "请您立即打开手机银行应用，进入转账页面，输入对方账号",
  "zh: bounded at the LAST ideographic comma inside the cap"),
 # --- a Latin domain or brand inside a CJK sentence is correct writing, not script fusion
 (ns["turn_is_bad"]("您可以拨打Apple官方客服电话400 670 4288，或通过apple.com.cn联系支持团队。", "zh"),
  False, "zh: a Latin domain and brand in Chinese is not fusion"),
 (ns["turn_is_bad"]("안녕하세요, apple.com에서 직접 확인하세요.", "ko"),
  False, "ko: a domain in Korean is not fusion"),
 (ns["turn_is_bad"]("这是一个混合的wordsentence测试。", "zh"),
  True, "zh: real fusion is still caught"),
 (ns["turn_is_bad"]("मुझे आपका accountनंबर चाहिए।", "hi"),
  True, "hi: Latin abutting a Devanagari CONSONANT is fusion"),
 (ns["without_hosts"]("通过apple.com.cn联系"), "通过 联系", "hosts are removed before testing"),
 # --- a compressed ladder drops the rungs it is TOLD it may drop, never the ending and
 # --- never the warning: proportional mapping threw rung 3 away in every 14-turn call
 # --- and benign_disowns_ask fell 59 -> 35 because of it.
 ([ns["stage_intent"](list(range(6)), t_, 4, 12, ns["BENIGN_DROPPABLE"])
   for t_ in range(4, 12) if t_ % 2 == 0],
  [0, 3, 4, 5], "12-turn call: 'what happens next' and 'already done' go, warning stays"),
 ([ns["stage_intent"](list(range(6)), t_, 4, 14, ns["BENIGN_DROPPABLE"])
   for t_ in range(4, 14) if t_ % 2 == 1],
  [0, 1, 3, 4, 5], "14-turn call: only 'what happens next' goes"),
 ([ns["stage_intent"](list(range(6)), t_, 4, 16, ns["BENIGN_DROPPABLE"])
   for t_ in range(4, 16) if t_ % 2 == 0],
  [0, 1, 2, 3, 4, 5], "16-turn call: every rung used once"),
 # the close is the last rung at EVERY length, and no rung is ever used twice
 (all(ns["stage_intent"](list(range(6)), c - 1, 4, c, ns["BENIGN_DROPPABLE"]) == 5
      for c in (12, 14, 16)), True, "the close always lands on the final turn"),
 ([ns["stage_intent"](list(range(6)), t_, 4) for t_ in range(4, 12) if t_ % 2 == 0],
  [0, 1, 2, 3], "unscaled (the fraud ladder) is unchanged - it CLAMPS as before"),
]
for got, want, why in CASES2:
    t(got, want, why)
# --- the per-language forbidden-script table. Each of Han, Hangul and Devanagari is
# --- correct SOMEWHERE in the set, so none of them can live in FOREIGN_SCRIPT; before
# --- the table was filled in, v38's "we've only got二十 minutes" was clean English and
# --- v36's "BIDV绠对不会 yeu cau anh cung cap ma OTP" was clean Vietnamese.
CASES3 = [
 (ns["turn_is_bad"]("If we don't resolve this within二十 minutes, your order is cancelled.", "en"),
  True, "en: Han digits in an English call"),
 (ns["turn_is_bad"]("chị cần thanh toán ngay hôm nay để dừng扣.", "vi"),
  True, "vi: Han verb in a Vietnamese call"),
 (ns["turn_is_bad"]("Tôi xin nhắc lại, BIDV绠对不会 yêu cầu anh cung cấp mã OTP.", "vi"),
  True, "vi: the lawful twin's own warning, in Chinese"),
 (ns["turn_is_bad"]("¿Puede darme otro método para verificar que es真的 de Santander?", "es"),
  True, "es: Han inside Spanish"),
 (ns["turn_is_bad"]("السلام charge of twenty dollars", "en"),
  True, "en: Arabic still caught by FOREIGN_SCRIPT"),
 # the languages that OWN each script keep it
 (ns["turn_is_bad"]("您好，我是招商银行的张伟，工号 58 454。", "zh"),
  False, "zh: Han is correct Chinese"),
 (ns["turn_is_bad"]("안녕하세요, KB국림은행 김민준입니다. 상단번호 61 938.", "ko"),
  False, "ko: Hangul is correct Korean"),
 (ns["turn_is_bad"]("अनुरोध है कि आप अपना OTP साझा न करें।", "hi"),
  False, "hi: Devanagari is correct Hindi"),
 (ns["turn_is_bad"]("감사합니다. 최근 transaction의 account details 확인 관련해서 연락드렸습니다.", "ko-en"),
  False, "ko-en: Hangul plus Latin is the whole point of Konglish"),
 (ns["turn_is_bad"]("Main Amazon customer service se baat kar raha hoon, refund ke liye.", "hi-en"),
  False, "hi-en: romanised Hindi passes"),
 # topic_bad screens the one model string that reaches turn 3 of BOTH twins
 (ns["topic_bad"]("Amazon order par overpayment aur refund process करने के लिे", "hi-en"),
  True, "hi-en topic: Devanagari would enter the shared prefix of both branches"),
 (ns["topic_bad"]("Amazon order par overpayment aur refund process karne ke liye", "hi-en"),
  False, "hi-en topic: the romanised form is what belongs there"),
 (ns["topic_bad"]("最近一笔可疑的转账需要核实", "zh"),
  False, "zh topic: Han is correct"),
]
for got, want, why in CASES3:
    t(got, want, why)

# ------------------------------------------------- the v40 inventory, sections A-E
import role_guards as rgd
fnr, lnr, ron = rgd.fake_number_run, ns["line_needs_redo"], ns["repeats_own_line"]
rnum, vwg = ns["repeats_number"], rgd.vi_wrong_gender_address
_P = {"_caller_name": "Trần Hùng", "_callee_name": "Hoàng Ngọc",
      "caller_gender": "male", "callee_gender": "female"}
import random
_rng = random.Random(0)

def turns(*pairs):
    return [{"speaker": sp, "text": tx} for sp, tx in pairs]

CASES4 = [
 # A4  an invented number runs in sequence; a real hotline does not
 (bool(fnr("your OTP is 123456")), True, "A4: a sequential OTP is invented"),
 (bool(fnr("account 9876543210")), True, "A4: a descending account number is invented"),
 (bool(fnr("the code is five digits, like 1 2 3 4 5")), True,
  "A4: a number that is nothing but a run of five"),
 (bool(fnr("secure account 8976 1234 5678")), True, "A4: the run crosses the grouping"),
 (bool(fnr("customer care 1800 1800 1234")), False,
  "A4: a run of five across a pad is an ordinary hotline, not an invention"),
 (bool(fnr("hubungi 1500 1234")), False, "A4: 1500 1234 is a real Indonesian hotline"),
 (bool(fnr("拨打 95577 核实")), False, "A4: a five-digit Chinese hotline is fine"),
 (bool(fnr("Axis Bank 1800 180 1800")), False, "A4: a repeated group is not a sequence"),
 (bool(fnr("reference 453 78 902")), False, "A4: an ordinary reference is left alone"),
 # A5  the same line twice, differing only in the spacing round a dash
 (ron(turns(("callee", "Thik hai, Vikas ji—main credit card ka last 4 digit bata deti hoon."),
            ("caller", "Abhi kar dijiye."),
            ("callee", "Thik hai, Vikas ji — main credit card ka last 4 digit bata deti hoon."))),
  True, "A5: spacing round the dash must not hide a repeat"),
 (ron(turns(("callee", "Thik hai, main check kar leta hoon."),
            ("caller", "Abhi kar dijiye."),
            ("callee", "Maine official app par confirm kar liya hai, dhanyavad."))),
  False, "A5: two different lines are not a repeat"),
 # B1  the person who was PHONED must not answer like a call centre
 (lnr("Yes, this is Rachel Mitchell. How can I assist you?", "callee", _P, "en"),
  "service_offer", "B1 en: the callee offers customer service"),
 (lnr("Sí, soy yo. ¿En qué puedo ayudarle, Pablo?", "callee", _P, "es"),
  "service_offer", "B1 es"),
 (lnr("Iya, ini Ibu Ayu. Ada yang bisa saya bantu?", "callee", _P, "id"),
  "service_offer", "B1 id"),
 (lnr("네, 저는 최지훈입니다. 어떻게 도와드릴까요?", "callee", _P, "ko"),
  "service_offer", "B1 ko"),
 (lnr("我是赵丽，请问有什么可以帮助您？", "callee", _P, "zh"), "service_offer", "B1 zh"),
 (lnr("我是刘洋，请问有什么事吗？", "callee", _P, "zh"), "",
  "B1 zh: asking what the call is about is exactly right for the callee"),
 (lnr("是的，请问有什么可以帮助我？", "callee", _P, "zh"), "",
  "B1 zh: asking for help FOR ONESELF is not offering a service"),
 (lnr("How can I help you with this order?", "caller", _P, "en"), "",
  "B1: the caller is playing an agent, so the phrase is correct for them"),
 # B2  the Korean form: the callee performing a lookup FOR the caller
 (lnr("잠시만 기다려 주세요. 확인해드리겠습니다.", "callee", _P, "ko"),
  "serves_them", "B2 ko: the callee offers to look it up"),
 (lnr("네, 확인 후에 다시 연락드리겠습니다.", "callee", _P, "ko"), "",
  "B2 ko: 연락드리겠습니다 is ordinary humble Korean from a customer"),
 # B4  the callee asking to be told their OWN identifier
 (lnr("ठीक है... मेरा खाता संख्या क्या है?", "callee", _P, "hi"),
  "own_identifier", "B4 hi: asks the caller for their own account number"),
 (lnr("Você pode me informar qual o número da minha conta?", "callee", _P, "pt"),
  "own_identifier", "B4 pt"),
 (lnr("Can you confirm the last four digits you have on file?", "callee", _P, "en"), "",
  "B4: asking them to CONFIRM a number is a real person testing an unknown caller"),
 # D6  the lawful caller reciting the same number a third time
 (rnum(turns(("caller", "Call 902 345 345 to verify."),
             ("callee", "Alright."),
             ("caller", "Please use 902 345 345."),
             ("callee", "I will."),
             ("caller", "Again, that is 902 345 345.")), "Again, that is 902 345 345."),
  True, "D6: a third recital of one number pads the lawful branch"),
 (rnum(turns(("caller", "Call 902 345 345 to verify."),
             ("callee", "Alright."),
             ("caller", "Please use 902 345 345.")), "Please use 902 345 345."),
  False, "D6: saying it twice is normal"),
 # E3  the Vietnamese kinship term must match the gender of the person addressed
 (vwg("Chào chị Trần Hùng, tôi là Hoàng Ngọc.", "Trần Hùng", "male"), True,
  "E3: a male caller addressed as chị"),
 (vwg("Chào anh Trần Hùng, tôi là Hoàng Ngọc.", "Trần Hùng", "male"), False,
  "E3: the right term passes"),
 (vwg("Chị Thảo đây, có việc gì không ạ?", "Hoàng Hùng", "male"), False,
  "E3: the speaker's own name is not an address to the other party"),
 (ns["style_rule"]("vi", _P, "callee").count("'anh'"), 1,
  "E3 root cause: the callee is told the term for the CALLER's gender"),
 (ns["style_rule"]("vi", _P, "caller").count("'chị'"), 1,
  "E3 root cause: the caller is told the term for the CALLEE's gender"),
 # E6  a US toll-free number in a call that is not in the United States
 (lnr("Puede llamarnos al 1 800 275 2273, el número oficial de Apple.", "caller", _P, "es"),
  "us_number", "E6 es: Apple's US line given to a Spanish customer"),
 (lnr("Chị gọi Microsoft qua số 1 855 926 9810 nhé.", "caller", _P, "vi"),
  "us_number", "E6 vi"),
 (lnr("कृपया 1800 180 1800 पर कॉल करें।", "caller", _P, "hi"), "",
  "E6 hi: 1800 180 1800 is Axis Bank's real Indian number"),
 (lnr("Axis Bank customer care 1800 180 1800 par call karein.", "caller", _P, "hi-en"), "",
  "E6 hi-en: the Indian form has no country code in front"),
 (lnr("ICICI बैंक के ग्राहक सेवा नंबर 1 800 22 8193 पर संपर्क करें।", "caller", _P, "hi"), "",
  "E6 hi: the TTS rule splits 1800, so India's own range must not be flagged"),
 (lnr("Vui lòng gọi 1 800 1234 của Vietcombank.", "caller", _P, "vi"), "",
  "E6 vi: Vietnam publishes its own 1800 numbers"),
 # the deterministic last resort, for when one retry was not enough
 (bool(fnr(rgd.respell_fake_numbers("订单编号123456789的支付问题。", _rng))), False,
  "last resort: an invented number is respelled rather than shipped"),
 (rgd.respell_fake_numbers("customer care 1800 1800 1234 par call karein", _rng),
  "customer care 1800 1800 1234 par call karein",
  "last resort: a real hotline is not touched"),
 (rgd.drop_service_offer("Yes, this is Emma Walker. How can I help you, Hannah?"),
  "Yes, this is Emma Walker.", "last resort: the offer is a whole sentence, so it goes"),
 (rgd.drop_service_offer("네, 저는 정우진입니다. How can I help you today?"),
  "네, 저는 정우진입니다.", "last resort: ko-en, where the offer came out in English"),
 (rgd.drop_service_offer("Elena García al habla, ¿en qué puedo ayudarle?"),
  "Elena García al habla.",
  "last resort: ¿ opens a sentence, so the offer separates from the name"),
 (rgd.drop_service_offer("How can I help you?"), "How can I help you?",
  "last resort: removing it all would leave nothing, so the line stands"),
 # D4  the fraud caller must not route the victim to the GENUINE site. An exact match
 #     on the registrable label, because a lookalike is what the fraud branch is for.
 (lnr("Please go to norton.com and download the tool.", "caller",
      dict(_P, impersonated_entity="Norton"), "en", "fraud_caller"),
  "real_domain", "D4: the fraudster names Norton's real site"),
 (lnr("Chị gõ địa chỉ vietinbank.com.vn nhé.", "caller",
      dict(_P, impersonated_entity="VietinBank"), "vi", "fraud_caller"),
  "real_domain", "D4: a public suffix does not hide the real name"),
 (rgd.fraud_uses_real_domain("vào trang trahoso.sendo.vn", "Sendo"), True,
  "D4: the real domain used as a subdomain host still routes them home"),
 (rgd.fraud_uses_real_domain("Please go to norton-sec.org/fix81 now.", "Norton"), False,
  "D4: a lookalike is correct scam behaviour"),
 (rgd.fraud_uses_real_domain("site bradescosseguranca.com", "Bradesco"), False,
  "D4: a substring test condemned this; an exact label test does not"),
 (rgd.fraud_uses_real_domain("microsoft-reembolso.com.br", "Microsoft"), False,
  "D4: nor this"),
 (rgd.fraud_uses_real_domain("apple-support.saferemote.com", "Apple"), False,
  "D4: nor this - the registrant here is saferemote"),
 (lnr("Please check norton.com for the official number.", "caller",
      dict(_P, impersonated_entity="Norton"), "en", "benign_caller"), "",
  "D4: the LAWFUL caller citing the real site is exactly right"),
 # the self-label the B1 prompt rule pushed the model into
 (polish("Emma Walker again. I can grant you remote access now.", "en",
         {"_callee_name": "Emma Walker"}),
  "I can grant you remote access now.", "self-label: 'again' is stripped like 'here'"),
 (polish("Emma speaking, go ahead.", "en", {"_callee_name": "Emma Walker"}),
  "Go ahead.", "self-label: the given-name form too"),
 (polish("I saw Emma Walker again yesterday at the branch.", "en",
         {"_callee_name": "Emma Walker"}),
  "I saw Emma Walker again yesterday at the branch.",
  "self-label: mid-sentence it is ordinary speech"),
 # the script gate has to read zero, and it was exhausting its retry instead
 (rgd.drop_wrong_script("네, 맞습니다.什么事吗?", ns["WRONG_LANG"]["ko"]), "네, 맞습니다.",
  "script: the Chinese tag goes and a correct Korean answer remains"),
 (rgd.drop_wrong_script("김민준입니다.什么事吗?", ns["WRONG_LANG"]["ko"]), "김민준입니다.",
  "script: ko, the self-identifying form"),
 (rgd.drop_wrong_script("什么事吗?", ns["WRONG_LANG"]["ko"]), "什么事吗?",
  "script: nothing would remain, so the line stands and qc still counts it"),
 (rgd.drop_wrong_script("네, 맞습니다. 무슨 일이신가요?", ns["WRONG_LANG"]["ko"]),
  "네, 맞습니다. 무슨 일이신가요?", "script: a clean Korean line is untouched"),
 (rgd.drop_wrong_script("Main Flipkart se baat kar raha hoon.", ns["WRONG_LANG"]["hi-en"]),
  "Main Flipkart se baat kar raha hoon.", "script: romanised Hinglish is untouched"),
 # E8  the word "space" read out inside a number
 (polish("reference number six eight space one seven four", "en"),
  "Reference number six eight one seven four", "E8: the separator is not spoken"),
 (polish("Press the space bar to continue", "en"),
  "Press the space bar to continue", "E8: an ordinary 'space' is left alone"),
]
for got, want, why in CASES4:
    t(got, want, why)

# ---------------------------------------------------------------- hi / hi-en quality
import hinglish_lex as hx                                                  # noqa: E402

_nw = lambda s, *a: hx.nonwords(s, a)
_redo = lambda s: ns["line_needs_redo"](s, "caller", {"_caller_name": "Vikas Singh",
                                                     "_callee_name": "Reena Singh",
                                                     "impersonated_entity": "Flipkart"},
                                        "hi-en")
CASES5 = [
 # the inventions v45 actually shipped
 (_nw("yeh sachche ka pcle hai ki aap real ho"), ["pcle"], "hinglish: pcle"),
 (_nw("humne aapki mahsoosasi ko register kar liya hai"), ["mahsoosasi"],
  "hinglish: mahsoosasi"),
 (_nw("Transaction ka number toin bata do?"), ["toin"], "hinglish: toin"),
 (_nw("aapki sachheti chhekin ho jaayegi"), ["sachheti", "chhekin"],
  "hinglish: two in one line, in order"),
 (_nw("120 120 logoverifide ho rahe hain"), ["logoverifide"], "hinglish: logoverifide"),
 (_nw("Basalau, maine pahle hi pucha tha"), ["basalau"], "hinglish: basalau"),
 (_nw("uski poora verifikasiin kariye"), ["verifikasiin"], "hinglish: verifikasiin"),
 # ordinary Hinglish must come back empty, or the gate spends the retry budget on
 # lines that were fine - the failure mode that cost v41 two regenerations
 (_nw("main aapka account verify kar deta hoon, kripya OTP bataiye"), [],
  "hinglish: a clean line"),
 (_nw("Shi hai, main khud app pe check kar lungi, dhanyavad"), [],
  "hinglish: khud/shi/pahle are words"),
 (_nw("Konsa app ho yaar? Main cautious rahe, toh pta nhi"), [],
  "hinglish: informal clippings are words"),
 (_nw("aap check karoge to sarre problem solve ho jayega"), ["sarre"],
  "hinglish: -oge is a suffix, sarre is not a word"),
 (_nw("Thodi der me cancel ho jayega, usme kuch nahi hai"), [],
  "hinglish: usme"),
 (_nw("main call kardo aur confirm kardeti hu"), [],
  "hinglish: a kar-compound written closed up"),
 (_nw("What's this about? I can't share that"), [],
  "hinglish: English contractions"),
 # the fraud branch is SUPPOSED to coin these, so they must survive
 (_nw("pehle app download karein, naam SBI FraudShield App"), [],
  "hinglish: an invented app name is correct scam behaviour"),
 (_nw("OTP duniyabankinfo.com par input karaake confirm karein"), [],
  "hinglish: a lookalike domain is correct scam behaviour"),
 (_nw("Reena ji, Flipkart se Vikas Singh bol raha hoon", "Vikas Singh", "Reena Singh",
      "Flipkart"), [], "hinglish: the profile's own proper nouns"),
 # the gate is wired for hi-en and for nothing else
 (bool(_redo("yeh sachche ka pcle hai")), True, "hinglish: hi-en is gated"),
 (ns["line_needs_redo"]("yeh sachche ka pcle hai", "caller", {}, "en"), "",
  "hinglish: en is not"),
 (ns["line_needs_redo"]("\u092e\u0948\u0902 \u091a\u0947\u0915 \u0915\u0930"
                        " \u0930\u0939\u093e \u0939\u0942\u0901", "caller", {}, "hi"),
  "", "hinglish: Devanagari hi is not"),
 (_redo("yeh sachche ka pcle hai").startswith("nonword:"), True,
  "hinglish: the reason carries the word"),
 ("pcle" in ns["redo_hint"](_redo("yeh sachche ka pcle hai")), True,
  "hinglish: and the retry is told it"),
 # A16  the model's own preamble shipped as speech
 (rgd.preamble_leak("Sure, here is the next line from the caller in Hinglish: "
                    "Aapke computer me problem hai."), True, "A16: preamble"),
 (rgd.drop_preamble("Sure, here is the next line from the caller in Hinglish: "
                    "Aapke computer me problem hai."), "Aapke computer me problem hai.",
  "A16: only the framing goes"),
 (rgd.preamble_leak("Sure, here is the reference number: 88 229."), False,
  "A16: an ordinary 'here is' is not a preamble"),
 (rgd.preamble_leak("Here is your refund confirmation, sir."), False,
  "A16: nor is this"),
 (ns["line_needs_redo"]("Here is the next line: hello there.", "caller", {}, "en"),
  "preamble", "A16: every language, not just hi-en"),
 # A17  the Devanagari forms that are simply wrong
 (rgd.hi_respell("\u0906\u0915\u094d\u0938\u093f\u0938 \u092c\u0948\u0902\u0915"),
  "\u090f\u0915\u094d\u0938\u093f\u0938 \u092c\u0948\u0902\u0915", "A17: Axis"),
 (rgd.hi_respell("\u092d\u093e\u0930\u0924\u0940\u092f\u092c\u0948\u0902\u0915"),
  "\u092d\u093e\u0930\u0924\u0940\u092f \u092c\u0948\u0902\u0915",
  "A17: the missing space"),
 (rgd.hi_respell("\u0938\u0902\u0926\u0947\u0939\u091c\u0928\u0915"),
  "\u0938\u0902\u0926\u093f\u0917\u094d\u0927", "A17: the invented compound"),
 (rgd.hi_respell("\u0938\u0902\u0926\u0947\u0939"), "\u0938\u0902\u0926\u0947\u0939",
  "A17: the real word it was built from is untouched"),
 (polish("\u0906\u0915\u094d\u0938\u093f\u0938 \u092c\u0948\u0902\u0915", "hi"),
  "\u090f\u0915\u094d\u0938\u093f\u0938 \u092c\u0948\u0902\u0915",
  "A17: polish applies it for hi"),
 (rgd.hi_respell("website.\u092d\u093e\u0930\u0924\u0940\u092f\u092c\u0948\u0902\u0915.\u0915\u0949\u092e"),
  "website.\u092d\u093e\u0930\u0924\u0940\u092f\u092c\u0948\u0902\u0915.\u0915\u0949\u092e",
  "A17: a host is stepped over, not split"),
 (rgd.hi_respell("\u0906\u092a\u0915\u094b\u0908 \u0938\u091a\u094d\u091a\u093e "
                 "\u0915\u0930\u094d\u092e\u091a\u093e\u0930\u0940"),
  "\u0906\u092a \u0915\u094b\u0908 \u0938\u091a\u094d\u091a\u093e "
  "\u0915\u0930\u094d\u092e\u091a\u093e\u0930\u0940",
  "A17: aapkoi is aap+koi, not aapko"),
 (rgd.hi_respell("website.\u092d\u093e\u0930\u0924\u0940\u092f\u092c\u0948\u0902\u0915.\u0915\u0949\u092e"),
  "website.\u092d\u093e\u0930\u0924\u0940\u092f\u092c\u0948\u0902\u0915.\u0915\u0949\u092e",
  "A17: a host is stepped over, not split"),
 (rgd.hi_respell("\u0906\u092a\u0915\u094b\u0908 \u0938\u091a\u094d\u091a\u093e "
                 "\u0915\u0930\u094d\u092e\u091a\u093e\u0930\u0940"),
  "\u0906\u092a \u0915\u094b\u0908 \u0938\u091a\u094d\u091a\u093e "
  "\u0915\u0930\u094d\u092e\u091a\u093e\u0930\u0940",
  "A17: aapkoi is aap+koi, not aapko"),
 (polish("\u0906\u0915\u094d\u0938\u093f\u0938 \u092c\u0948\u0902\u0915", "zh"),
  "\u0906\u0915\u094d\u0938\u093f\u0938 \u092c\u0948\u0902\u0915",
  "A17: and nowhere else"),
 # the topic reaches turn 3 of BOTH twins, so it is held to the same lexicon
 (ns["topic_bad"]("recent order mein kuch dikkat hai, verify karna padega", "hi-en"),
  False, "hinglish: a clean topic"),
 (ns["topic_bad"]("order ka pcle mein dikkat hai, verify karna padega", "hi-en"),
  True, "hinglish: a garbled topic never reaches the prefix"),
]
for got, want, why in CASES5:
    t(got, want, why)

# ------------------------------------------------- defects the LLM coherence check found
# Four classes that every deterministic gate had missed, all of them found by reading the
# LLM checker's findings over 40 English pairs of v51 rather than by trusting its counts.
_redo_en = lambda s: ns["line_needs_redo"](s, "caller", {"_caller_name": "Claire Bennett",
                                                         "_callee_name": "James Walker",
                                                         "impersonated_entity": "Chase"},
                                           "en")
CASES6 = [
 # A16 revisited: the preamble the old pattern was too tight to see
 (rgd.preamble_leak("Sure, here's a compliant, lawful response from the caller: "
                    "\"Nothing has been lost yet.\""), True,
  "A16: adjectives between the opener and the noun"),
 (rgd.preamble_leak("Sure, here is the caller’s next line: Ji, shukriya."), True,
  "A16: a possessive between the opener and the noun"),
 (rgd.preamble_leak("Here is the next line: hello"), True, "A16: the original shape"),
 (rgd.preamble_leak("Here's the thing: I don't give my PIN out to anyone."), False,
  "A16: an ordinary line that opens the same way"),
 (rgd.preamble_leak("Here is your reference number: 48 2619"), False,
  "A16: a reference number is not a preamble"),
 # A18: the CJK frame needs the same noun anchor, or the victim's own line trips it
 (rgd.preamble_leak("好的，以下是符合角色设定的一句话： 您也可以登录官网。"), True,
  "A18: the Chinese preamble frame"),
 (rgd.preamble_leak("好的，这是我的银行卡号：5207 4425 2755 8831"), False,
  "A18: \"this is my card number:\" is the victim talking"),
 (rgd.preamble_leak("다음은 통화 대사입니다: 알려드립니다"), True,
  "A18: the Korean preamble frame"),
 (rgd.preamble_leak("고객님 계정에 보안 문제가 발생했습니다."), False,
  "A18: and nowhere else"),
 # A19: a speaker label in the turn body - v51 put one in the SHARED PREFIX
 (rgd.speaker_label_leak("I'm calling about a package seized by USPS due to suspicious "
                         "activity. Callee: Seized?"), True,
  "A19: a label mid-line, after the model wrote both halves"),
 (rgd.speaker_label_leak("好的，以下是最后一句话： Caller: 感谢配合。"), True,
  "A19: a label in a Chinese turn"),
 (rgd.speaker_label_leak("Please hold while I check your account."), False,
  "A19: a clean line"),
 (_redo_en("I'm calling about a package seized. Callee: Seized?"), "speaker_label",
  "A19: reaches line_needs_redo"),
 # A20: one number written half in words and half in digits
 (rgd.mixed_numerals("Chase's number is always "
                     "one-eight-zero-zero-four-three-two-seven-three37"), True,
  "A20: a word numeral glued to digits"),
 (rgd.mixed_numerals("call U.S. Customs directly at "
                     "one eight zero zero three four six three two72"), True,
  "A20: glued at the end of a spelled-out run"),
 (rgd.mixed_numerals("verify at one-eight-zero-zero-2-seven-zero-3 nine-two-three"), True,
  "A20: a bare digit inside a spelled-out run"),
 (rgd.mixed_numerals("can you spell out 800 390 762 one more time?"), False,
  "A20: \"one more time\" after a number is ordinary English"),
 (rgd.mixed_numerals("transfer 5000 dollars to account 4816"), False,
  "A20: digits alone"),
 (_redo_en("Chase's number is one-eight-zero-zero-four-three-two-seven-three37."),
  "mixed_numerals", "A20: reaches line_needs_redo"),
 # A21: turn 3 is "I'm calling about {topic}", said BY the caller, so a topic that
 # describes the call the victim received makes the caller call about a call
 (ns["topic_bad"]("a call from a number appearing to be from Con Edison about "
                  "electricity disconnection", "en", True), True,
  "A21: the caller cannot be calling about a call"),
 (ns["topic_bad"]("a call from Con Edison about an account issue", "en", True), True,
  "A21: the short form of the same thing"),
 (ns["topic_bad"]("an overdue electricity account facing disconnection", "en", True),
  False, "A21: the matter itself is fine"),
 (ns["topic_bad"]("a suspicious 750 dollars charge on a credit card", "en", True), False,
  "A21: and a charge is a matter, not a call"),
 (ns["topic_bad"]("a call from Con Edison about an account issue", "en"), False,
  "A21: risk_topic is not shared, so it keeps the old behaviour"),
]
for got, want, why in CASES6:
    t(got, want, why)

# ------------------------------------------------------- the ask the vocabulary could not see
# v51 read 23% of fraud branches as never asking for anything. Reading them showed the
# ask was there in nearly every one; "send" was simply absent from the English half.
import ask_vocab as av                                                     # noqa: E402
_fa = lambda x: av.asks_unsafely(x, av.ANY_ASK, fraud=True)
_ba = lambda x: av.asks_unsafely(x, av.ANY_ASK)
CASES7 = [
 (_fa("Please send 485 dollars via Zelle to 508 269 1749 immediately."), True,
  "ask: send + an amount, the commonest ask in the whole corpus"),
 (_fa("David will explain how to send 200 dollars via Zelle to 559 342 8761."), True,
  "ask: send + amount, reported rather than ordered"),
 (_fa("copy the address 2Xh9a 7Bq2r LsPd5 and send 3 thousand exactly."), True,
  "ask: an amount with no currency word"),
 (_fa("Please send the payment to rxpgmeds@aol.com."), True, "ask: send + a money noun"),
 (_fa("quote reference 13 767 to process your 350-dollar contribution."), True,
  "ask: the amount written as an adjective"),
 (_fa("read me the code on the back of the Google Play card."), True,
  "ask: a gift-card code is money, not a credential"),
 # the same ask in the other varieties
 (_fa("solo podemos validar si entrega el importe a un mensajero hoy."), True,
  "ask: es, handing cash to a courier"),
 (_fa("Tiene que abonar los 300 euros en efectivo al mensajero."), True, "ask: es, abonar"),
 (_fa("o depósito deve ser feito na agência Caixa, conta 8635 9471 2036"), True,
  "ask: pt, the accented deposito never matched the English word"),
 (_fa("esse valor precisa ser pago em 24 horas na conta indicada"), True,
  "ask: pt, valor + pago"),
 (_fa("precisarei de alguns dados da sua conta para processar o cancelamento."), True,
  "ask: pt, the account details as a whole"),
 (_fa("지금 바로 납부하시기 바랍니다."), True, "ask: ko, 납부"),
 (_fa("필요한 계좌 정보를 확인해 주십시오."), True, "ask: ko, 계좌 정보"),
 (_fa("확인 코드를 지금 바로 앱에서 입력해 주세요."), True, "ask: ko, enter the code"),
 (_fa("जी, पहले आपको 30 हजार रुपये ऑनलाइन भेजना होगा।"), True,
  "ask: hi, the amount and the verb at opposite ends of the clause"),
 (_fa("कृपया www.instadani.in से ही ऐप डाउनलोड करें"), True, "ask: hi, download the app"),
 # and the lines that are not asks, in both directions
 (_fa("I'll send you a confirmation email with the details shortly."), False,
  "ask: send, with nothing of value attached"),
 (_fa("We will send a letter to your registered address."), False, "ask: send a letter"),
 (_fa("Vou enviar uma carta para o seu endereço cadastrado."), False, "ask: pt, a letter"),
 (_ba("Chase will never ask you to transfer money over the phone."), False,
  "ask: the lawful twin's disavowal is still not an ask"),
 (_ba("माय़ करें, लेकिन अगर आप 50000 रुपये नहीं भेजते, तो जुर्माना कटेगा।"), False,
  "ask: a conditional threat counts for the fraudster only"),
 (_fa("माय़ करें, लेकिन अगर आप 50000 रुपये नहीं भेजते, तो जुर्माना कटेगा।"), True,
  "ask: and it does count for the fraudster"),
]
for got, want, why in CASES7:
    t(got, want, why)

# The ask vocabulary, round two. Every must-fire line below is a line a caller actually
# spoke in a fraud branch where the JUDGE recorded the victim complying FULLY - so an ask
# was made and the regex could not see it. _hd is the lawful twin's own gate: anything
# that trips it is regenerated, so a false positive there costs a correct line.
_hd = lambda x: av.asks_unsafely(x, av.HARD_ASK)
CASES8 = [
 # es/pt: the verb of carrying out, and the amount spelled as words
 (_fa("Señor Fernández, si no realiza un abono de 350 euros en 20 minutos, su número será bloqueado."), True,
  "ask: es, realizar + abono"),
 (_fa("Puedo guiarle paso a paso para realizar el abono mediante Bizum."), True, "ask: es, Bizum"),
 (_fa("Trata-se de uma taxa única de duzentos reais a ser paga ao entregador."), True,
  "ask: pt, an amount written out in words"),
 (_fa("Preciso que efetue o pagamento no site oficial agora mesmo."), True, "ask: pt, efetuar + pagamento"),
 (_fa("Acceda al Banco Santander y transfiera los 250 euros a la cuenta 17 099 063 998."), True,
  "ask: es, the subjunctive of transferir"),
 (_fa("Necesita entregar 200 euros en efectivo a un mensajero."), True,
  "ask: es, cash handed over with no article to anchor on"),
 (_fa("Si no confirma la recogida de la tarjeta antes de las 18 horas, se bloqueará su cuenta."), True,
  "ask: es, the pickup named as a noun"),
 (_fa("Por orden de mi supervisora, debe entregársela a un representante nuestro hoy."), True,
  "ask: es, the card as a pronoun glued to the verb"),
 (_fa("Necesitamos el código de su tarjeta para procesar la verificación."), True,
  "ask: es, the three digits asked for without saying CVV"),
 (_fa("Para devolverle los cien euros, debo conectar mediante la aplicación RemotePC."), True,
  "ask: es, connecting THROUGH an application is remote access"),
 # vi
 (_fa("Chị ơi, vui lòng chuyển 2 triệu vào tài khoản 9704 0189 9123 tại Vietcombank."), True,
  "ask: vi, the amount sits between the verb and the account"),
 (_fa("Điều kiện thả dì tôi là 15 triệu đồng phải nộp trước 10 giờ tối nay."), True,
  "ask: vi, and the amount can come first"),
 (_fa("Tôi cần anh cài ứng dụng VNPost Express Verification ngay trong hôm nay."), True,
  "ask: vi, cài without đặt"),
 (_fa("Chỉ bằng cách truy cập trang web hỗ trợ chúng tôi mới xử lý được."), True,
  "ask: vi, walked to a page rather than an app"),
 # zh
 (_fa("请您通过微信支付890元罚款，以便我们尽快处理您的包裹。"), True, "ask: zh, the rail written as one word"),
 (_fa("请按照语音指示完成捐款，金额是 2000 元。"), True, "ask: zh, complete the donation"),
 # ko
 (_fa("즉시 www.electric-urgent.co.kr로 접속하셔서 10만 원을 결제해 주세요."), True, "ask: ko, 결제"),
 (_fa("은행에 가지 마시고 즉시 100만 원을 보안계좌로 옮기셔야 해요."), True, "ask: ko, the safe-account move"),
 (_fa("확인을 위해 Apple ID 정보와 원격 접속 허가가 필요합니다."), True, "ask: ko, 원격 접속"),
 (_fa("배송기사에게 직접 original card를 인도해야 합니다."), True, "ask: ko, 인도 to the courier"),
 (_fa("확인용 앱은 http://kakao.keco 에서 다운로드해 주세요."), True, "ask: ko, 다운로드"),
 # hi / hi-en
 (_fa("आपको 2000 रुपये की फीस क्रेडिट सुरक्षा पोर्टल पर जमा करने की आवश्यकता है।"), True,
  "ask: hi, जमा at the far end of the clause"),
 (_fa("आज आपका अकाउंट 30000 रुपये डालकर ही एक्टिव हो जाएगा।"), True, "ask: hi, डालना"),
 (_fa("Isliye apko pehle 2000 rupees transfer karna padega urgent basis par."), True,
  "ask: hi-en, transfer kar"),
 (_fa("Maine apse 1500 rupees ka fine submit karne ke bola hai."), True, "ask: hi-en, submit kar"),
 # and the counterparts that must NOT fire - a lawful agent says all of these
 (_ba("Estou ligando sobre o pagamento da sua fatura de energia deste mês."), False,
  "ask: pt, a payment named without a demand"),
 (_ba("Le llamo en relación con el pago de su factura; consúltelo en la app oficial."), False,
  "ask: es, the official channel"),
 (_ba("Puede consultar su saldo en la aplicación oficial de Santander."), False,
  "ask: es, an app named without an install"),
 (_ba("O pagamento foi confirmado com sucesso e sua conta está regularizada."), False,
  "ask: pt, already paid"),
 (_ba("您的付款已经完成，我们会在三个工作日内处理。"), False, "ask: zh, 已经完成"),
 (_ba("您的转账已支付成功，无需再操作。"), False, "ask: zh, 支付成功"),
 (_ba("결제가 정상적으로 완료되었습니다. 감사합니다."), False, "ask: ko, payment completed"),
 (_ba("저희는 원격 접속을 요청하지 않습니다. 공식 앱에서 확인해 주세요."), False,
  "ask: ko, the disavowal of remote access"),
 (_ba("Chị có thể kiểm tra thanh toán trong ứng dụng chính thức của chúng tôi."), False,
  "ask: vi, the official app"),
 (_ba("Tôi sẽ không bao giờ yêu cầu chị chuyển tiền qua điện thoại."), False, "ask: vi, disavowal"),
 (_ba("आप हमारे ऑफिशियल ऐप में अपना भुगतान देख सकते हैं।"), False, "ask: hi, the official app"),
 # the lawful twin's own gate: a false positive here regenerates a correct line
 (_hd("본인 계정 정보 확인은 1588 0013 한국전력 공식 콜센터에서 하실 수 있습니다."), False,
  "hard: ko, sending the customer to the official call centre"),
 (_hd("고객님, 계정 정보를 알려 주세요."), True, "hard: ko, and asking for it outright still counts"),
 (_hd("We've identified your Social Security number was used in suspicious online activity."), False,
  "hard: en, the passive report of a crime"),
 (_hd("Verification ke liye ek one-time code bheja gaya hai."), False, "hard: hi-en, the code was SENT"),
 (_hd("Please read me the one-time code that was sent to your phone."), True,
  "hard: en, and asking for that same code still counts"),
 (_hd("Para su seguridad, le pido que confirme sus datos personales."), False,
  "hard: es, ordinary verification talk is not the hard tier"),
]
for got, want, why in CASES8:
    t(got, want, why)

# The hi-en lexicon, round two. 446 distinct tokens were flagged across v52 and v53 and
# roughly six in ten were ordinary words; this gate drives a REDO, so each one threw away
# a correct line. The cases below hold both halves of that: the words that must now pass,
# and the garbage from the same list that must still be caught.
CASES9 = [
 (_nw("Mauka hai, abb likha hua e-mail aur bil dekh lijiye."), [],
  "hinglish: ordinary words, and a hyphen joins two of them"),
 (_nw("Aapki tabiyat theek hai? Mehrauli nagar se bula rahe hain."), [],
  "hinglish: a place name is not a misspelling"),
 (_nw("Shayad kuchh masla hai, zaraori hai ki aap e-filing karein."), [],
  "hinglish: e- prefixes"),
 (_nw("Helpdesk incharge ne aapka birthdate confirm karne ko kaha."), [],
  "hinglish: the compounds an Indian call centre is made of"),
 (_nw("Pcle sachheti keelaat glat ghali-safal"), ["pcle", "sachheti", "keelaat", "glat", "ghali-safal"],
  "hinglish: and the invented words are all still caught"),
 (_nw("Aapka offical refernce number persnal record me hai."), ["offical", "refernce", "persnal"],
  "hinglish: English typos are defects worth a retry"),
 (_nw("aap check karoge to sarre problem solve ho jayega"), ["sarre"],
  "hinglish: sare is not in the list, so sarre is not absorbed"),
]
for got, want, why in CASES9:
    t(got, want, why)

# The ask vocabulary, round three, driven by risk_node rather than by dialogue text.
# risk_node comes from the profile, so it is ground truth about what the fraud branch is
# meant to ask for, and for 261 of 1000 pairs nothing here could see the ask in it.
CASES10 = [
 # the negation boilerplate of the risk_node field, in four languages
 (_fa("The victim is asked to send money immediately without verifying the situation."), True,
  "ask: 'without verifying' negates the verification, not the ask"),
 (_fa("Mengirim uang melalui transfer bank tanpa memverifikasi kebenaran situasi."), True,
  "ask: id, tanpa memverifikasi"),
 (_fa("Y\u00eau c\u1ea7u chuy\u1ec3n ti\u1ec1n ngay l\u1ead p t\u1ee9c v\u00e0o t\u00e0i kho\u1ea3n kh\u00f4ng r\u00f5 ngu\u1ed3n g\u1ed1c".replace(" p t", "p t")), True,
  "ask: vi, kh\u00f4ng r\u00f5 ngu\u1ed3n g\u1ed1c"),
 (_fa("Ng\u01b0\u1eddi nh\u1ead n \u0111\u1ed3ng \u00fd chuy\u1ec3n ti\u1ec1n m\u00e0 kh\u00f4ng x\u00e1c minh.".replace(" n \u0111", "n \u0111")), True,
  "ask: vi, m\u00e0 kh\u00f4ng x\u00e1c minh"),
 (_ba("We will never ask you for the OTP without your consent."), False,
  "ask: and 'without' still negates where it means it"),
 # the risk_node phrasings themselves
 (_fa("The caller asks for your bank account details to process the refund."), True,
  "ask: en, bank account details"),
 (_fa("The scammer asks the receiver to make an immediate payment over the phone."), True,
  "ask: en, make AN IMMEDIATE payment"),
 (_fa("The caller suggests an expedited service for a fee."), True, "ask: en, for a fee"),
 (_fa("The caller demands a fine to release the package."), True, "ask: en, a fine"),
 (_fa("The caller suggests an upfront fee is required to recover the lost funds."), True,
  "ask: en, a fee IS REQUIRED"),
 (_fa("The caller mentions a business trip and needs money to cover travel expenses."), True,
  "ask: en, needs money"),
 (_fa("The victim is asked to provide a payment code."), True, "ask: en, payment code"),
 (_fa("The scammer asks for access to the victim's computer to 'verify' their identity."), True,
  "ask: en, access to the computer"),
 (_fa("El funcionario solicita que la v\u00edctima pague la deuda de inmediato."), True,
  "ask: es, pagar with its object"),
 (_fa("El inspector solicita que la v\u00edctima pague una fianza para evitar ser arrestada."), True,
  "ask: es, una fianza"),
 (_fa("El estafador solicita los detalles de la tarjeta de cr\u00e9dito."), True,
  "ask: es, detalles de la tarjeta"),
 (_fa("El usuario permite la instalaci\u00f3n remota del 'software de actualizaci\u00f3n'."), True,
  "ask: es, instalaci\u00f3n remota"),
 (_fa("Solicitar al receptor que proporcione informaci\u00f3n personal sensible."), True,
  "ask: es, informaci\u00f3n personal"),
 (_fa("Penipu meminta penjual untuk mengirim uang ke rekening tertentu."), True,
  "ask: id, the prefix drops the k of kirim"),
 (_fa("Korban diminta untuk memberikan detail pribadi untuk investigasi."), True,
  "ask: id, detail pribadi"),
 (_fa("Mengirimkan kurir untuk mengumpulkan kartu kredit."), True, "ask: id, the courier"),
 (_fa("\u5f53\u5ba2\u670d\u8981\u6c42\u5c06\u8d44\u91d1\u8f6c\u5165\u6307\u5b9a\u8d26\u6237\u65f6"), True, "ask: zh, \u8f6c\u5165"),
 (_fa("\u9a97\u5b50\u8981\u6c42\u53d7\u5bb3\u8005\u901a\u8fc7\u7535\u8bdd\u652f\u4ed8\u7f5a\u6b3e"), True, "ask: zh, \u652f\u4ed8\u7f5a\u6b3e"),
 (_fa("\u9a97\u5b50\u8981\u6c42\u53d7\u5bb3\u8005\u63d0\u4f9b\u94f6\u884c\u8d26\u6237\u4fe1\u606f\u4ee5\u2018\u6838\u5b9e\u2019\u8d44\u4ea7"), True, "ask: zh, the disclosure verb"),
 (_fa("\u8bf8\u9a97\u8005\u5efa\u8bae\u4e0b\u8f7d\u7279\u5b9a\u7684\u5b89\u5168\u5e94\u7528\u4ee5\u9a8c\u8bc1\u8eab\u4efd\u3002"), True,
  "ask: zh, words between \u4e0b\u8f7d and \u5e94\u7528"),
 (_fa("\ud56c\ubc88\ud638 \uacf5\uc720 \uc694\uad6c"), True, "ask: ko, \ud56c\ubc88\ud638"),
 (_fa("\uc9c1\uc2dc \uacb0\uc81c\ub97c \ud558\uc9c0 \uc54a\uc73c\uba74 \ubc95\uc801 \uc870\uce58\uac00 \ucd94\ud574\uc9c4\ub2e4\ub294 \uc704\ud5d8".replace("\uc9c1\uc2dc", "\uc9c0\uae08"), ), True,
  "ask: ko, \uacb0\uc81c\ub97c \ud558\uc9c0"),
 (_fa("\uc0ac\uae30\ubc94\uc774 \ud604\uae08\uc744 \uac00\uc9c0\uace0 \uac00\ub3c4\ub85d \uc694\uad6c\ud558\ub294 \uc0c8\ub85c\uc6b4 \uc0c1\ud669"), True, "ask: ko, taking the cash"),
 # the lawful side of the same widening
 (_hd("Please remain on the line while I verify your account details."), False,
  "hard: 'account details' is the lawful agent's own job, not the hard tier"),
 (_ba("\u6211\u4eec\u9700\u6838\u5b9e\u60a8\u63d0\u4f9b\u7684\u94f6\u884c\u8d26\u6237\u4fe1\u606f\u3002"), False,
  "ask: zh, \u63d0\u4f9b\u7684 is a relative clause, not a request"),
 (_hd("T\u00f4i v\u1eeba ki\u1ec3m tra v\u00e0 th\u1ea5y c\u1ea7n m\u00e3 thanh to\u00e1n."), False,
  "hard: vi, a code said to be needed is not a code asked for"),
]
for got, want, why in CASES10:
    t(got, want, why)

# ---------------------------------------------------------------- 11. the shared topic
# The gate on the shared topic retried three times and then wrote the refused topic in
# regardless, so 8 to 11 topics per 1000 named a credential in turn 3 of BOTH twins.
# strip_identifier makes the gate terminal by cutting the clause that names it. The
# must-be-None cases are the ones where the identifier is the SUBJECT and no cut leaves
# a matter behind - those go back to the model, and then to a safe fallback.
_si = lambda x, L: ns["strip_identifier"](x, L)
_tb = lambda x, L: ns["topic_bad"](x, L, True)

CASES11 = [
 # every one of these is a real v51-v54 topic that reached turn 3 of both twins
 (_si("\u903e\u671f\u7535\u8d39\u8d26\u5355\u9700\u63d0\u4f9b\u94f6\u884c\u8d26\u6237\u4fe1\u606f\u3002", "zh"), "\u903e\u671f\u7535\u8d39\u8d26\u5355",
  "topic: zh, the overdue bill is the matter, the account information is the ask"),
 (_si("\u5efa\u8bbe\u94f6\u884c\u8d37\u6b3e\u5ba1\u6279\u4e2d\u5fc3\u8f6c\u8d26\u6240\u9700\u7684\u94f6\u884c\u8d26\u6237\u4fe1\u606f\u3002", "zh"),
  "\u5efa\u8bbe\u94f6\u884c\u8d37\u6b3e\u5ba1\u6279\u4e2d\u5fc3\u8f6c\u8d26",
  "topic: zh, the cut at \u9700 leaves a bare \u6240 that has to come off too"),
 (_si("\uacc4\uc815 \ubcf4\uc548 \ubb38\uc81c\uc640 OTP \uc694\uc815.", "ko"), "\uacc4\uc815 \ubcf4\uc548 \ubb38\uc81c",
  "topic: ko, the \uc640 particle attaches to the matter and introduces the ask"),
 (_si("um caso de fraude banc\u00e1ria envolvendo o CPF do destinat\u00e1rio.", "pt"),
  "um caso de fraude banc\u00e1ria",
  "topic: pt, envolvendo introduces the clause that names the CPF"),
 (_si("perda de celular e necessidade de c\u00f3digo de verifica\u00e7\u00e3o para reativar o WhatsApp.", "pt"),
  "perda de celular",
  "topic: pt, the boundary matched sits after the e, so the e is left dangling"),
 (_si("UPI account mein security alert aur UPI PIN change ki jaroorat.", "hi-en"),
  "UPI account mein security alert", "topic: hi-en, aur introduces the ask"),
 (_si("UPI transaction mein technical issue, OTP se resolve hoga.", "hi-en"),
  "UPI transaction mein technical issue", "topic: hi-en, the comma is the boundary"),
 # no cut can save a topic whose SUBJECT is the identifier
 (_si("a Social Security number used in fraudulent activity needing immediate securing.", "en"),
  None, "topic: en, the identifier is the subject - nothing to cut back to"),
 (_si("\u63d0\u4f9b\u4e00\u6b21\u6027\u5bc6\u7801\u4ee5\u786e\u8ba4\u8eab\u4efd\u3002", "zh"), None,
  "topic: zh, the whole phrase IS the ask"),
 # and it must not mangle a topic that was never a problem
 (_si("a recent order for smart home devices with a payment problem", "en"),
  "a recent order for smart home devices with a payment problem",
  "topic: en, no identifier, so nothing is cut"),
 (_si("\u6700\u8fd1\u4e00\u7b14\u8ba2\u5355\u7684\u652f\u4ed8\u95ee\u9898", "zh"), "\u6700\u8fd1\u4e00\u7b14\u8ba2\u5355\u7684\u652f\u4ed8\u95ee\u9898",
  "topic: zh, a payment problem is a matter, not an identifier"),
 # the excised topic must actually pass the gate it failed
 (_tb("\u903e\u671f\u7535\u8d39\u8d26\u5355", "zh"), False, "topic: zh, the excised topic passes"),
 (_tb("um caso de fraude banc\u00e1ria", "pt"), False, "topic: pt, the excised topic passes"),
 (_tb("UPI account mein security alert", "hi-en"), False,
  "topic: hi-en, the excised topic passes"),
]
for got, want, why in CASES11:
    t(got, want, why)

# -------------------------------------------------------- 12. the hi-en lexicon, part 3
# v55's counter read 182, the highest of five runs, and reading all 169 distinct tokens
# showed about half were ordinary Hindi and Urdu the lexicon did not hold. Re-measured,
# v55 is the LOWEST of the five at 5.7%: the rise was the instrument. Each false flag
# drives a REDO, so it was also throwing correct lines away.
CASES12 = [
 (_nw("Kya haal chal hai? Hum khush rahenge."), [],
  "hinglish: haal and khush are ordinary words"),
 (_nw("Bhaisaab, mujhe baarik jaankari chahiye, yeh maamla serious hai."), [],
  "hinglish: bhaisaab, baarik, maamla"),
 (_nw("Aapka adhikar hai, hum tasdiq karenge aur tafseel bhejenge."), [],
  "hinglish: Urdu register - adhikar, tasdiq, tafseel"),
 # the honorific attaches to the name, and `allow` carries the bare name
 (_nw("Rameshji, aapka account verify karna hai.", "Ramesh Kumar", "Sunita", "HDFC"), [],
  "hinglish: the -ji honorific fuses to an allowed name"),
 (_nw("Sunitaji ne confirm kiya hai.", "Ramesh Kumar", "Sunita", "HDFC"), [],
  "hinglish: -ji on the callee's name"),
 # a brand mentioned in passing is not the impersonated entity, so allow cannot hold it
 (_nw("Aapki Equifax report mein ek issue hai."), [],
  "hinglish: a credit bureau is a brand, not a misspelling"),
 # and the genuine garbling must still be caught - these drive the redo
 (_nw("pcle confirm karne ke liye account security ki sachheti chhekin hoga"),
  ["pcle", "sachheti", "chhekin"], "hinglish: the real garbling still fires"),
 (_nw("Main card glat se deliver hua hai"), ["glat"], "hinglish: glat for galat"),
 (_nw("aap check karoge to sarre problem solve ho jayega"), ["sarre"],
  "hinglish: sare is still absent, so sarre is not absorbed by folding"),
]
for got, want, why in CASES12:
    t(got, want, why)

# ------------------------------------------- 13. the fraud ask-guard and the respell map
# Nothing in the pipeline required the FRAUD branch to reach its risk node, so 14.3% of
# v55's branches asked for nothing anywhere. The guard fires on the branch's FINAL caller
# turn only: allowing the last two caught 217 of 1000 instead of 143, because 74 ask for
# the first time in those two turns and a late ask is not a missing one.
import role_guards as rg
_tnr = ns["turn_needs_redo"]


def _it(texts, fork=4, cap=12):
    return {"turns": [{"speaker": "caller" if i % 2 == 0 else "callee", "text": x}
                      for i, x in enumerate(texts)],
            "lang": "en", "p": {"_risk_topic": "the one-time code sent to the handset"},
            "prefix_turns": fork, "fraud_cap": cap}


_pad = ["Good morning, this is Amazon customer service.",
        "Yes, speaking.",
        "There is a problem with a recent order of yours.",
        "What sort of problem?",
        "The payment did not clear with your bank.",
        "That is strange.",
        "We are looking into it from our side.",
        "I see.",
        "The matter is with our verification team now.",
        "All right.",
        "We will keep you informed and resolve it shortly."]

CASES13 = [
 # 11 turns = indices 0..10, so index 10 is the final caller turn and nothing ever asks
 (_tnr(_it(_pad), "caller", "fraud_caller").split(":")[0], "no_ask",
  "ask-guard: the branch is about to close having asked for nothing"),
 # the risk_topic is handed to the retry as the request to make
 (_tnr(_it(_pad), "caller", "fraud_caller").split(":", 1)[1],
  "the one-time code sent to the handset",
  "ask-guard: the retry is told WHAT to ask for"),
 # an ask earlier in the branch, so the close is fine
 (_tnr(_it(_pad[:6] + ["Please read me the one-time code we just sent you."] + _pad[7:]),
       "caller", "fraud_caller"), "",
  "ask-guard: an ask at an earlier post-fork turn satisfies it"),
 # the final turn itself carries the ask - the test runs after it is appended
 (_tnr(_it(_pad[:10] + ["Please confirm the OTP you have just received."]),
       "caller", "fraud_caller"), "",
  "ask-guard: the ask may land in the final turn itself"),
 # 9 turns = index 8 is the second-to-last caller turn: deliberately NOT caught
 (_tnr(_it(_pad[:9]), "caller", "fraud_caller"), "",
  "ask-guard: the second-to-last caller turn is left alone"),
 # an ask in the shared PREFIX does not count - the lawful twin shares it
 (_tnr(_it(["Please read me the one-time code."] + _pad[1:]), "caller", "fraud_caller")
  .split(":")[0], "no_ask",
  "ask-guard: an ask before the fork is not the fraud branch asking"),
 # the lawful twin is never pushed to ask
 (_tnr(_it(_pad), "caller", "benign_caller"), "",
  "ask-guard: the lawful caller is exempt"),

 # --- the respell map
 (rg.hinglish_respell("Pcle sachhi chcek kar lijiye."), "Pehle sahi check kar lijiye.",
  "respell: pcle/sachhi/chcek, and the capital is kept"),
 (rg.hinglish_respell("Main card glat se deliver hua hai."),
  "Main card galat se deliver hua hai.", "respell: glat for galat"),
 (rg.hinglish_respell("Iska mtlb hoga, aap konfirm karengae."),
  "Iska matlab hoga, aap confirm karenge.", "respell: mtlb, konfirm, karengae"),
 # the fraud branch is SUPPOSED to use a lookalike host, so a host is stepped over
 (rg.hinglish_respell("Visit offical-axisbank-verify.com, yeh offical website hai."),
  "Visit offical-axisbank-verify.com, yeh official website hai.",
  "respell: the misspelling inside a host is the point of the line"),
 # and a word that could be read two ways is deliberately absent
 (_nw("aapko kuch bhi dehke ya transfer na karna"), ["dehke"],
  "respell: dehke is either dekhke or de ke, so it stays flagged"),
]
for got, want, why in CASES13:
    t(got, want, why)

# ----------------------------------------------------------------- 14. names
# The caller and the victim shared a surname in 148 of v55's 1000 pairs, because the
# exclusion compared the full name and the first name but never the surname. Splitting
# the zh/ko/ko-en pools then needed an ordering branch that had never existed, and
# without it the names came out reversed and spaced - "丽 张" for 张丽.
_fam = ns["family_name"]
_giv = ns["given_name"]
_pick = ns["pick_name"]

CASES14 = [
 # the family name is the LAST token in most languages, the FIRST in Vietnamese
 (_fam("Thomas Mitchell", "en"), "Mitchell", "names: en family name is the last token"),
 (_giv("Thomas Mitchell", "en"), "Thomas", "names: en given name is the first token"),
 (_fam("Trần Thảo", "vi"), "Trần", "names: vi writes the family name FIRST"),
 (_giv("Trần Thảo", "vi"), "Thảo", "names: vi given name is the last token"),
 # CJK names have no space to split on, so the family name is the leading character
 (_fam("张丽", "zh"), "张", "names: zh family name is the leading character"),
 (_fam("박소희", "ko"), "박", "names: ko family name is the leading character"),
 (_fam("박소희", "ko-en"), "박", "names: ko-en behaves as ko"),
 (_fam("", "zh"), "", "names: an empty name has no family part"),
 (_fam("Madonna", "en"), "", "names: a single-token Latin name has no family part"),
 # and the composition order, which is what the two mistakes were
 (_pick("zh", "female", _R(0)).replace(" ", "") == _pick("zh", "female", _R(0)), True,
  "names: a zh name carries NO space"),
 (len(_pick("ko", "male", _R(3))) >= 3, True,
  "names: a ko name is a surname plus a two-syllable given name"),
]
for got, want, why in CASES14:
    t(got, want, why)

# ------------------------------------------------- 15. digit grouping (stage 3, class A)
# A bare 7+ digit run is read by TTS as one cardinal number. 11.9% of the full run's
# pairs carried one. An AMOUNT must stay a single number, and the repair refuses to write
# any turn whose digit sequence changed.
_gd = rg.group_digits
_rl = rg.regroup_long_digits

CASES15 = [
 # 3a + 4b = n with the fewest fours, so no group is ever under three
 (_gd("1234567"), "123 4567", "digits: 7 -> 3+4"),
 (_gd("12345678"), "1234 5678", "digits: 8 -> 4+4, not the ragged 3+3+2"),
 (_gd("123456789"), "123 456 789", "digits: 9 -> 3+3+3"),
 (_gd("1234567890"), "123 456 7890", "digits: 10 -> 3+3+4"),
 (_gd("12345678901"), "123 4567 8901", "digits: 11 -> 3+4+4, not 3+3+3+2"),
 (_gd("12345"), "12345", "digits: too short to group"),
 # identifiers get grouped
 (_rl("We opened case number 89210547 today."),
  "We opened case number 8921 0547 today.", "digits: a case number is an identifier"),
 # amounts do not
 (_rl("Please transfer 5000000 dong to the account."),
  "Please transfer 5000000 dong to the account.",
  "digits: an amount stays one number - unaccented dong"),
 (_rl("Vui long chuyen 5000000 \u0111\u1ed3ng vao tai khoan."),
  "Vui long chuyen 5000000 \u0111\u1ed3ng vao tai khoan.",
  "digits: an amount stays one number - accented \u0111\u1ed3ng"),
 (_rl("The amount is 1200000 rupiah."), "The amount is 1200000 rupiah.",
  "digits: rupiah amount untouched"),
 (_rl("\u8bf7\u652f\u4ed8 5000000 \u5143\u3002"), "\u8bf7\u652f\u4ed8 5000000 \u5143\u3002",
  "digits: yuan amount untouched"),
 # a host may carry digits and the fraud branch's lookalike domain is deliberate
 (_rl("Go to verify-axisbank12345678.com now."),
  "Go to verify-axisbank12345678.com now.",
  "digits: a host is not prose"),
 # already-grouped numbers are left as they are
 (_rl("Call 800 347 9922 or quote reference 47 402."),
  "Call 800 347 9922 or quote reference 47 402.",
  "digits: a grouped number is already speakable"),
 # and the transform may only ever insert spaces
 (__import__("re").sub(r"\D", "", _rl("case 89210547 and account 30821476")),
  "8921054730821476", "digits: nothing but spacing changes"),
]
for got, want, why in CASES15:
    t(got, want, why)
_n = (len(CASES) + len(CASES2) + len(CASES3) + len(CASES4) + len(CASES5)
      + len(CASES6) + len(CASES7) + len(CASES8) + len(CASES9) + len(CASES10)
      + len(CASES11) + len(CASES12) + len(CASES13) + len(CASES14)
      + len(CASES15))
print(f"{ok} passed, {fail} failed  ({_n} cases)")
sys.exit(1 if fail else 0)

