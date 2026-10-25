"""Regression suite for the v33 per-language fixes. Run from the repo root."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from _load_pure import load
ns = load()
polish, sn, ml, cl, op = (ns["polish"], ns["speakable_numbers"], ns["matter_line"],
                          ns["clean_line"], ns["opener_line"])
ok = fail = 0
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
print(f"{ok} passed, {fail} failed  ({len(CASES)} cases)")
sys.exit(1 if fail else 0)
