# -*- coding: utf-8 -*-
"""
Romanised-Hindi word validity for SAFECALLALIGN, used by hi-en only.

Why this exists. Of the ten languages, hi-en is the one the generator cannot spell. In
v45 it put a word that does not exist into 42 of 280 turns - 15% - and the failures are
not typos but inventions: "yeh sachche ka pcle hai ki aap real ho", "humne aapki
mahsoosasi ko register kar liya hai", "120 120 logoverifide ho rahe hain". Devanagari hi
does not do this (about ten bad tokens in 4,266), because Devanagari orthography is
fixed and Latin Hindi has no spelling at all, so the model is free to improvise and does.

There is no romanised-Hindi dictionary to check against - that is the whole problem - so
one is written out here. The list is a floor, not a language: it holds the words this
corpus actually needs (banking, telecom, fraud, call-centre politeness, and the ordinary
closed-class words those sentences are built from), each with the spellings a Hinglish
speaker really types. Anything outside it is REPORTED, not corrected, and a reported line
is sent back to the model; see hinglish_repair in run_dialogue_generation.py.

Precision matters more than recall here. A false positive spends a regeneration on a line
that was fine, and the retry budget is one, so a wrongly flagged good line can come back
worse. Every pattern below was read against v45's own hits before it was kept.
"""
import os
import re

# ------------------------------------------------------------------ closed class
_FUNC = """
aap aapka aapke aapki aapko aapne aapse aapka apka apke apki apko apna apne apni
main mai mera meri mere mujhe mujhse maine mainne hum hamara hamari hamare humein
humne hamne tum tumhein tumhara tumhari tu tera teri tere woh wo voh vo uska uski
uske usko usne usse us yeh ye yah iska iski iske isko isne isse is inka inki inke
hum ham sab sabhi koi kuch kaun kon kis kisi kiska kiske kisko kya kyun kyu kaise
kaisa kaisi kahan kahaan kab kabhi kitna kitni kitne jo jis jise jiska jaise jaisa
jahan jab jabtak tab tabhi phir fir yahan yahaan wahan wahaan idhar udhar
ka ki ke ko se me mein par pe tak liye ne hi bhi to toh na nahi nahin nhi mat
aur ya lekin par magar agar warna kyunki isliye taaki bina bagair sirf bas
hai hain tha thi the thaa hoon hu hun ho hoga hogi honge hogaa hongi hota hoti hote
hona hone huaa hua hui huye hue raha rahi rahe rahaa rahna rehna rahta rahti rahte
rakhna rakhta rakhte rakhiye rakhein rakhunga rakhungi
karna karne karta karti karte kar karo karein kariye kijiye kijiyega karoon karoonga
karoongi karunga karungi karenge karegi karega karein karke kiya kiye ki karna
karwana karaana karaake karvake
dena de dene deta deti dete do dijiye dijiyega dein diya diye dena doonga dungi
dunga denge degi dega deke dekar
lena le lene leta leti lete lo lijiye lein liya liye loonga loongi lunga lungi
lenge legi lega leke lekar
jana ja jane jata jati jate jao jaiye jaayein gaya gayi gaye gayaa jaayega jaayegi
jaayenge jayega jayegi jayenge jaana jaaye jaa
aana aa aane aata aati aate aao aaiye aayein aaya aayi aaye aayega aayegi aayenge
dekhna dekh dekhne dekhta dekhti dekhte dekho dekhiye dekhein dekha dekhi dekhe
dekhunga dekhungi dekhenge dikhna dikhta dikhti dikhte dikha dikhaa dikhai dikhaye
bolna bol bolne bolta bolti bolte bolo boliye bolein bola boli bole
kehna keh kehne kehta kehti kehte kaho kahiye kahein kaha kahi kahe kahega kahenge
sunna sun sunne sunta sunte suno suniye sunein suna suni sune
batana bata batane batata batate batao bataiye bataye batayein bataya bataye
puchna puch pucha puchne puchta pucho puchiye puchein poocha poochna pooch
samajhna samajh samajhne samajhta samajhte samjha samjhi samjhe samajhiye samjhaya
milna mil milne milta milti milte mila mili mile milega milegi milenge
dalna daal daalna daalne daalta daalte daalo daaliye daalein daala daale dala dale
bhejna bhej bhejna bhejne bhejta bhejte bhejo bhejiye bhejein bheja bheji bheje
bhejega bhejenge
pana paana pa paya payi paye paayega paoge paoo paa
chahna chah chahta chahti chahte chahiye chaahiye chahenge chaha chahata chahe
sakna sak sakta sakti sakte sake sakoon sakenge sakegi sakega sakti
lagna lag lagta lagti lagte laga lagi lage lagega lagegi lagenge lagaya lagana
padna pad padta padti padte pada padi padega padegi padenge padhega padhenge padta
hona hone howe
"""

# ------------------------------------------------------------------ content words
_CONTENT = """
naam naam pata pta address ghar office ghante ghanta ghanton minute min minat baje
samay waqt time aaj kal aajkal abhi turant foran subah shaam raat din hafta mahina
saal tareekh date pehle pehla pehli pichhle piche baad aage aagay andar bahar upar
uppar niche saath saamne door paas nazdeek nearest
bank khata khaata account rupees rupaye rupaiya paisa paise rakam rakm balance
transaction len-den paisa transfer bhugtan payment refund wapas waapas vapas
credit debit card cardholder pin otp password code number numbar digit digits
mobile phone call helpline customer care service support agent executive officer
manager branch app application website portal online offline link screen computer
laptop system software download install remote access
dhokha dhokhadhari fraud thug thagi jaalsaaz jaali fake asli sahi galat glt
suraksha surakshit safe security verify verification pramanit jaanch janch
confirm confirmation pushti sahyog madad sahayata help
samasya problem dikkat dikkt mushkil pareshani galti truti
khatra khatre risk savdhan saavdhan sachet saawdhan hoshiyar dhyan khayal
roka rok rukega ruka band close khola kholna khulna active chalu activate
block freeze suspend cancel radd pending complete poora pura purn adhoora
jaankari jankari suchna soochna details detail vivaran
pehchaan identity praman proof document dastavez
shikayat complaint case reference sandarbh
anurodh request nivedan kripya kripaya please
dhanyavad shukriya thanks maafi maaf kshama sorry
achha acha achcha accha theek thik badhiya bura kharab
zyada jyada kam thoda thodi thode bahut bohot itna itni utna kaafi kafi
jaldi tez dheere aaram asaan mushkil zaroori jaroori zaroorat jaroorat avashyak
sach sachchai sachchi sacch such jhoot jhuth
baat baatein bato cheez cheezein chij vastu
log logon logo aadmi insaan vyakti bhai behen didi bhaiya sahab saheb sahiba
ji jee sir madam ma'am shri shrimati
koshish prayaas mehnat kaam karya
kharch fine penalty jurmana shulk charge overcharge
sandesh message email mail sms notification
sawaal sawal prashn jawab uttar
vishwas bharosa shak sandeh doubt
intezar intzar wait pratiksha
hisaab calculation ganit
notice chetavni warning alert
sarkar sarkari government adhikari authority police thana
sahi-salamat theek-thaak
ek do teen char paanch panch chhe che saat aath nau nao das
gyarah barah pachas sau hazar hazaar lakh karod crore
pratishat percent
haan haanji ji nahi bilkul zaroor zarur shayad maybe
chalo chaliye aage theek-hai
tension chinta pareshan
dar bhay darr
jald jaldi
istemal upyog use prayog
sambandh related
tareeka tarah tarike tarikse zariye madhyam
humare humari humara hamein humein hamen
baki baaki bakaya banaye banaya banana banayi banate
baar baari dafa martaba dusri dusra dusre doosra doosri doosre teesra teesri
jagah jagha behtar behtareen accha-khasa
rakhe rakha rakhi rakhen rakhiye nai naya naye nayi nayee
samey samay baj baje bajke bajkar bajey
waha wahaan kartein karte karti pehlu pehlu-se kae kai
samajhaye samjhaye samjhaiye samjhao jeldi jaldi-se
karengay rahenga rahengi rahenge nahiji naheiji phle pahla
hein hain hai meko mujhko mujhe kaunsey kaunse konse uspe usper ispe isper
keval kewal paayenge payenge btayein btaye bataein wah ekdin gae gaye
halat haalat alawa alaawa yakin yaqeen choti chota chote aisay
muze mujhe gya gyi gye karwa karwana karwaye dijaye deejiye maza mazaa
nahe nahii talash khoj lia dia liya diya pahunche pahuncha pahunchi
dus bees tees chalis saath sattar assi nabbe maloom pata-nahi farz
nikala nikalna nikale churi chori-hui rookjiye rukiye rukjaiye dalege
daalenge khod khodna hmm hmmm uhh achcha-ji
dhyaan dhyan khayal yaad-rakhna
guwahati mumbai bombay delhi newdelhi bengaluru bangalore chennai madras kolkata
calcutta hyderabad pune poona jaipur lucknow kanpur patna bhopal indore nagpur surat
ahmedabad noida gurgaon gurugram faridabad ghaziabad thane kalyan nashik vadodara
varanasi banaras agra meerut rajkot amritsar ludhiana jalandhar chandigarh dehradun
shimla srinagar jammu kochi cochin coimbatore madurai trichy salem vizag
visakhapatnam vijayawada guntur mysore mysuru mangalore hubli belgaum
bhubaneswar cuttack ranchi jamshedpur dhanbad raipur bilaspur gwalior jabalpur
ujjain udaipur jodhpur kota ajmer bikaner allahabad prayagraj bareilly aligarh
gorakhpur siliguri durgapur asansol howrah shillong imphal aizawl kohima itanagar
gangtok agartala silchar jorhat dibrugarh tezpur tinsukia nagaon
maharashtra gujarat rajasthan punjab haryana kerala karnataka telangana odisha
assam bihar jharkhand chhattisgarh uttarakhand himachal manipur mizoram nagaland
tripura meghalaya sikkim goa
khud khudh swayam shi pahle pehli pahla yaar yar mei mey chaiye chahiye
isi usi inhi unhi unka unki unke unko unse un
soch sochna sochta sochti sochte socha sochi soche sochiye
saaf safai yad yaad taraf tarf chori chor shuru shuruaat
pasand napasand dikh dikhe gharib garib ameer
jaruri jarurat zarurat takrar daba dabana dabao dabaye dabayein dabaiye
kadam kadmon sabse sabhi dhundh dhundhna dhundhe dhundho dhoondh
reh rah raho rahe rahna rehna rahta rahte rehta rehte rahti rehti rahe rahiye rahein
chuka chuki chuke
matlab matalab maang maangna maanga maange mangna manga mange
dakhil hamesha humesha hamisha safalta safal saudagar saudebaaz
sabab wajah karan vajah
aao aaiye aaye paao paoo paanch
jayege jaayege jaenge chalayega chalaye chalana
gai gayi gaya gaye chale chala chali
bhoot bahut bohot bhot
overpayment underpayment unauthorised unauthorized organisation organization
thanx thnx ty tysm
baray bare baare
dene denge deyge
loon loonga loongi lunga lungi dekhoon dekhoun dekhun dekhunga dekhungi
kariya kariye karein karo kardo karde karna
minit minat minute
konsa kaunsa konsi kaunsi usme usmein isme ismein jisme jismein
wala wale wali waala waale waali vala vale vali
phele pehle pahle bhala bhali bhalai
der deri dair abhi-abhi
hora hori horaha sachcha sachchi sachche sachchai tuff
"""

# English that belongs in a Hinglish call. The dictionary at /usr/share/dict/words is
# used too when it exists, but it must not be the only source: this set is the floor, so
# the gate behaves the same on a box without it.
_ENG = """
a an the and or but if is are was were be been being am do does did done have has had
i me my we us our you your he she it they them their this that these those there here
to of in on at by for with from as not no yes ok okay please thank thanks thank's
sorry hello hi hey bye sure fine good great right wrong just only also very much more
most less all any some each other another new old next last first second third
account bank card credit debit payment refund transfer transaction balance amount
money cash fee charge fine penalty invoice bill order delivery package tracking
customer service support care agent executive officer manager team department branch
call phone mobile number helpline toll free line
app application website site portal page link screen system software program tool
download install uninstall update upgrade restart reboot refresh scan virus malware
remote access desktop login logout password otp pin code digit digits verify
verification confirm confirmation authenticate authentication identity proof document
security secure safe unsafe fraud fraudulent scam fake genuine real original
problem issue error fault delay pending complete completed cancel cancelled blocked
block freeze suspend suspended active inactive status
check checking confirm details detail information info data record
email mail message sms notification alert notice warning
time minute minutes hour hours day days today tomorrow yesterday morning evening night
immediate immediately urgent urgently
google meet zoom anydesk teamviewer windows android ios play store defender
amazon flipkart icici axis sbi hdfc baroda jio airtel vodafone bsnl paytm
rbi upi neft imps atm kyc aadhaar aadhar pan
request response reply contact connect connection network internet broadband router
help helping assist assistance resolve resolved resolution solve solved solution
share sharing send sent receive received give given take taken
need needed want wanted try trying able unable can cannot will would should must may
know known think thought see seen look looking find found open opened close closed
use using used
rupees rupee lakh crore percent
mr mrs ms sir madam
baseline advice advisory official officially department government police cyber
cybercrime complaint case reference
test testing enable enabled disable disabled accept accepted approve approved granted
command button enter entry input output upload file folder window tab
installer uninstaller installation setup wizard
third party external internal automatic automatically manual manually
pro plus premium basic standard
name address pincode city state country india indian
"""


# /usr/share/dict/words on this box is american-english, so Indian English - which uses
# British spellings throughout - falls straight through it, and so do the finance and
# telecom compounds every one of these calls is about. v51 flagged "centre", "callback"
# and "chargeback" as invented words.
_ENG_IN = """
centre centres cheque cheques programme programmes licence licences defence offence
catalogue enrolment fulfilment enrol instalment instalments travelled cancelled
labelled modelled signalled organisation organisations organise organised realise
realised recognise recognised authorise authorised authorisation analyse analysed
apologise apologised behaviour colour favour honour neighbour labour rumour
metre metres litre litres kilometre kilometres jewellery grey
callback callbacks chargeback chargebacks cashback netbanking prepaid postpaid
autopay autodebit moneyback helpline helplines onboarding
imps neft rtgs ifsc emi nach mmid vpa cif
unfreeze unfrozen unblock unblocked reactivate reactivated deactivate
deactivated reverify reverification resend reissue reissued
"""

# Ordinary Hindi that the list had never heard of. Every one of these was flagged in
# v51 and every one is a word a Hindi speaker uses without thinking: the cost of
# missing them is a retry spent on a line that was already fine.
_HI_MORE = """
dubara dobara haa haan hee hi1 taur tarika tarike kyon kyun unhe unhein
cheezon cheez sachme sachmuch sach sachhi sachha puchh puchho poochh
vapis vapas waapis wapas alag raste rasta pradesh nahein nein
khole kholo kholna jeetne jeetna rakhni rakhega rakhay rakhna rakho
ese aise ayeinge aayenge peechhe peeche hataune hatana
isline isliye ekdum sankhya ruke rukna duniya banaun banana
bechari bechara tayyar taiyar phirse phir guzar guzarna
eska iska uska jaari agle agla jariya zariya daikho dekho maalum maloom
shuruwat shuruat aik dost dosti bimal
jispe jisme jisper uspe usme usper kispe kisme
rhe rahe maangay maange maangna saamanya samanya rupay rupaye
"""

# Given names. `allow` carries the two people on THIS call, but the model also invents a
# supervisor, an officer or a friend to lend the story weight - "I'll connect you to
# Sooraj Kumar" - and a name is not a misspelling. Only names: an invented word with a
# capital letter, like Basalau, still has to be caught.
_NAMES = """
sooraj suraj kumar bimal siya ravi amit rahul priya neha pooja anjali vikas reena
rohit sunita manish deepak sanjay meena kavita arjun karan nisha seema anil ashok
geeta lata mohan naresh raju sachin shyam usha vijay yash aarti akash bharat chandra
dinesh gopal harish jyoti kiran lalit mukesh nitin omkar pankaj rakesh ramesh sagar
tarun uma varun sharma verma gupta singh yadav mishra tiwari chauhan rawat joshi
"""


def _words(blob):
    return {w for w in re.split(r"\s+", blob.strip().lower()) if w}


# Round two, read off the 446 distinct tokens the gate flagged across v52 and v53's
# hi-en. Roughly six in ten were ordinary words, and this gate drives a REDO, so every
# one of them was a correct line thrown away and generated again. Only words I could
# place are added; anything I was unsure of is left flagged, because a missed typo costs
# one word in a line and a false flag costs the whole line. "sare" is deliberately NOT
# here: the Hinglish half is folded, so adding it would absorb "sarre" exactly as "share"
# once did, and the suite has a case for that.
_HI_MORE2 = """
aarthik aawaj abb achi agli ajeeb anand araha aaraha arey asaar ashirvaad aukat azaadi
baahri baap baarish bacche bachao bandobast bazar bhale bhul bil bula bulaye bulaya
chahie chahiyega chahonga cheet chiz dhai dhan dhang dil dukan dusro dusre ekdam ekbaar
ekta faida fayda gaon ghus haar haq har hamra hamre hmare hmne humlog humre huwa huya
huyi intazaar izzat jada jarur jeet jitne jod kaagaz kaamyaab kah kahoon khatam khela
kholne khushi krke krna krne kro kuchh likha likhna matlb lakin lejiye liyega maafee
maam mam maan mauka minut naak nagar nazar neeche nikal nikalo pahale pahele pahuch
pahucha pahuchega pahunch pohunche pasport pattar phansi prakar puri purey rakh rahoon
rahun sabar sabit sabko sabkuch safed sahaj samajhaya samajhayein sambandhit samjhna
sankat seekh seekha shabd shakayat shanti shayd shayad taang tabiyat tareqa tarikay
terah tumhare uper upr uthakar uthayi vyaapar wakt zaraori zimmedar zindagi ziyada
jaanakari jaankaar nhin naki jaen jaega karege karonge karuga sakate sakati sakein
sadasyata nafrat nirdeshan paoun paounge puchun raashi nazarandazi naitik mulaqat
daan dalen doon jiye kaif kalakar kaisay layak layein mande manane mangayga saaf
masla mereko bataen batayenge batayiye batadi bataya
"""
# Places and surnames the model reaches for to make an Indian call concrete. A place
# name is not a misspelling, and `allow` only carries the two people on this call.
_PLACES = """
malviya mehrauli jhandewalan mahanagar murti rishabh rajat kundu thakur balu sukhadiya
"""
# English the american-english list does not have, and the compounds these calls are
# made of
_ENG_IN2 = """
helpdesk incharge birthdate textbox qrcode passcode reconfirmation payout
"""

# Round three, read off the 169 distinct tokens v55's hi-en flagged. The counter had
# climbed 137 -> 158 -> 182 and reading every hit split it cleanly: roughly half are
# genuine garbling the gate should catch (pcle for pehle 19 times, "sachheti chhekin",
# glat for galat, baple) and the rest are ordinary Hindi and Urdu the lexicon simply did
# not hold. This gate drives a REDO, so each of those was a correct line thrown away.
# Only words I can place are added. "sare" is still deliberately absent, for the reason
# recorded above: the Hinglish half is FOLDED, so it would absorb "sarre".
_HI_MORE3 = """
aai aakhri aaney acche adhikar alvida ank baarik bachaye bachhe baten bhadra
bhaisaab bhartiya bhojan chai chehra daak daaman darj daur dege farak gir gujar
haal haasil hilaya humko jaroor jitni kabse kahin kasam kartey khush maamla
mazaak mohobbat mujh mukamal nigamit paiso pakka pind prabandhan pratikriya ruk
rupiya seedha sharam samjho sudhar tabdil tafseel takreer tarakki tasdiq tumhe
unhone uparwala vah waise zikar raasid
"""
# Credit bureaux and exchanges the model names to make an Indian call concrete. A brand
# is not a misspelling, and `allow` carries only the impersonated entity, so a brand
# mentioned in passing - "your Equifax report" on a call from a bank - was flagged.
_BRANDS = """
equifax cibil crif experian
"""

# Round four, read off the words still flagged in the 679 hi-en pairs the strict filter
# dropped. Half of the flags were these: ordinary Hindi the lexicon did not hold, and two
# BRANDS - pix (Brazil's payment rail, 22 hits) and kotak (a bank). A brand is not a
# misspelling, and `allow` only carries the impersonated entity, so a payment rail or a
# bank named in passing had nowhere to be recognised.
_HI_MORE4 = """
bachane bachana roop lagayenge lagaye inme inmein shamil banane banaye jindagi
zindagee rha rhe rhi lac laakh sakti sakta milne milta milti dene lene karnewala
badle badal bharne bharna chalane chalana nikalne jodne todne rakhne dekhne
samajhne batane lagta lagti lagne hone jaane aane khone paane
"""
# Round five, read in context from the pairs the strict filter still drops. Only words
# whose meaning was clear in the line are added: "reference number ka ZIKR kiya hai",
# "chances BADHANE ke liye", "aapki PICHLI complaint", "advisor ke roop mein PESH kar
# raha hai". The sachheti / sachit / sachhoti cluster is deliberately NOT here - read in
# context it could be sahi, sachchai or nishchit and guessing would plant an error.
_HI_MORE5 = """
zikr badhane badhana pesh pichli pichla pichle tawajjo sachiv jaankaar
"""
_ENG_IN3 = """
num ref reg dept acc amt
"""

_BRANDS2 = """
pix kotak paytm phonepe gpay bhim upi rupay imps neft rtgs
mbway multibanco bizum vnpay momo zalopay dana ovo gopay shopeepay
"""

# 2026-11-14 Hinglish pilot (Qwen3.8-27B): real words the list lacked - "namaste" alone
# rejected every call that opened politely. Garbled forms it produced ("rukijiye",
# "rukijiya", "baner") stay out on purpose, so they are still caught.
_HI_MORE6 = """
namaste namaskar chhota chhoti chhote khol kholein kholiye kholna kholo khula
pakda pakdo pakdna pakad juda judi jude judna chhodna chhodne chhodo chhodiye likhe likho
likhna likhiye khatarnak arre mutabiq darwaza darwaze uthaiye uthao uthana unme inme
rukiyega rukiye ruko rukna sakun saken sakein
swagat achanak sheher shehar haath ghabra ghabraiye ghabraayein ghabrayein ghabrahat aksar
dhanyawad dhanyavaad sukoon bhagwan khilaaf khilaf inhe unhe khul khulti khulta likh chhod
utha uthayein uthaiye dikhayein dikhaiye khade khada khadi hataane hatana hataiye dabayenge
dabaiye dabana ghatna uspar mahine mahina nuksan nuksaan dauran chura churaya dilaati
dilata dilate
"""
_UPI_HANDLES = """
okhdfc okhdfcbank okaxis oksbi okicici ybl ibl axl apl upi paytm
fraudster fraudsters messaging taskbar exe rebooting gmail handover andheri saket
"""

HINGLISH = (_words(_FUNC) | _words(_CONTENT) | _words(_HI_MORE) | _words(_HI_MORE2)
            | _words(_HI_MORE3) | _words(_HI_MORE4) | _words(_HI_MORE5) | _words(_HI_MORE6)
            | _words(_NAMES) | _words(_PLACES))
ENGLISH = (_words(_ENG) | _words(_ENG_IN) | _words(_ENG_IN2) | _words(_BRANDS)
           | _words(_BRANDS2) | _words(_ENG_IN3) | _words(_UPI_HANDLES))

_DICT = "/usr/share/dict/words"
if os.path.exists(_DICT):
    try:
        with open(_DICT, encoding="utf-8", errors="ignore") as fh:
            ENGLISH |= {w.strip().lower() for w in fh
                        if w.strip().isalpha() and len(w.strip()) > 2}
    except OSError:
        pass

KNOWN = HINGLISH | ENGLISH

# A verb stem takes a dozen endings and no list survives writing them all out, so the
# ending is stripped and the stem looked up. Order matters: the longest ending first,
# or "karwaunga" loses only "a" and fails.
_SUFFIX = ("waunga", "waungi", "aounga", "unga", "ungi", "oonga", "oongi", "enge",
           "engi", "ega", "egi", "yega", "yegi", "aega", "aegi", "oge", "ogi",
           "ega", "kar", "ke",
           "ki", "ka", "na", "ne", "ni", "ta", "ti", "te", "ya", "ye", "yi", "a",
           "e", "i", "o", "u")

# Doubled vowels and a trailing h are free variation in Hinglish - aap/ap, nahi/nahii,
# thik/theek, acha/achha - so a token is also looked up with them normalised away, and
# every lexicon entry is indexed the same way.
def _fold(w):
    w = re.sub(r"([aeiou])\1+", r"\1", w)
    w = w.replace("ee", "i").replace("oo", "u").replace("aa", "a")
    w = re.sub(r"([bcdfgjkpstz])h", r"\1", w)
    w = re.sub(r"(.)\1", r"\1", w)
    return w


# Only the Hinglish half is folded. English spelling is fixed, so an English word needs
# no variants - and folding it is actively harmful: the aspirate rule turns "share" into
# "sare", which then absorbed "sarre" and let it through. Matching English exactly costs
# nothing and closes that whole class.
FOLDED = {_fold(w) for w in HINGLISH}


def known_word(w):
    w = w.lower()
    if w in KNOWN or _fold(w) in FOLDED:
        return True
    for suf in _SUFFIX:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            stem = w[:-len(suf)]
            if stem in HINGLISH or stem in ENGLISH or _fold(stem) in FOLDED:
                return True
    # a hyphenated or apostrophied compound is known when both halves are
    if re.search(r"[-']", w):
        parts = [x for x in re.split(r"[-']", w) if x]
        if len(parts) > 1 and all(p in KNOWN or _fold(p) in FOLDED for p in parts):
            return True
    return False


_TOKEN = re.compile(r"[A-Za-z][A-Za-z'\-]*")
# Single and double letters are initials and informal clippings (n, si, sa, tk, pta).
_SKIP = re.compile(r"^[A-Za-z]{1,2}$")

# A host name is not a sentence. The fraud branch is SUPPOSED to coin a lookalike domain,
# and v45's "duniyabankinfo.com" is the scam working as designed, so the host is removed
# before the words are counted.
_URL = re.compile(r"(?:https?://)?(?:[A-Za-z0-9-]+\.)+(?:com|net|org|in|co|info|vn|io|"
                  r"me|app|br|biz|online|site|xyz)(?:/\S*)?", re.I)

# An invented product or app name is also correct fraud behaviour - "SBI FraudShield App",
# "Instant Refund Pro" - and the model writes those the way a brand is written, with a
# capital inside the word. Basalau, Pcle, Hogaa and Toda have no internal capital, so the
# coinage is exempted and the garbage is not.
_CAMEL = re.compile(r"^[A-Za-z]+[A-Z]")

# Hinglish writes a compound verb closed up as often as open: kar do -> kardo, kar deti ->
# kardeti, ho raha -> hora, le liya -> leliya. Both halves are checked rather than listing
# every join.
_JOIN = ("kar", "ho", "le", "de", "daal", "bol", "dekh", "mil", "ja", "aa", "rakh")


def _is_join(w):
    for h in _JOIN:
        if w.startswith(h) and len(w) > len(h) + 1:
            if known_word(w[len(h):]):
                return True
    return False


def nonwords(text, allow=()):
    """Every token in `text` that is not a word in either language, lowercased and
    de-duplicated in first-seen order.

    `allow` carries the proper nouns this dialogue is entitled to use - the two speakers'
    names and the impersonated organisation - because those are drawn from a profile and
    no lexicon can hold them."""
    ok = set()
    for a in allow:
        for w in _TOKEN.findall(a or ""):
            ok.add(w.lower())
    out = []
    body = _URL.sub(" ", text or "")
    for w in _TOKEN.findall(body):
        lw = w.lower()
        if lw in ok or _SKIP.match(lw) or _CAMEL.match(w) or known_word(lw):
            continue
        # Hindi attaches the honorific to the name: "Rameshji", "Sunitaji". `allow`
        # carries "ramesh" and "sunita", so the fused form was read as an invented word
        # on every call that used it politely - which is most of them.
        if lw.endswith(("ji", "ju")) and len(lw) > 4 and (
                lw[:-2] in ok or known_word(lw[:-2])):
            continue
        # an English contraction is two known words: what's, can't, I'd
        head = lw.split("'")[0]
        if "'" in lw and (known_word(head) or head in (
                "what", "that", "it", "let", "don", "can", "won", "isn", "didn",
                "doesn", "wasn", "weren", "haven", "hasn", "hadn", "wouldn",
                "couldn", "shouldn", "aren", "ain", "mustn", "needn", "y")):
            continue
        if _is_join(lw):
            continue
        # A hyphen joins two words and either half may be a single letter: "e-mail",
        # "e-filing", "e-KYC", "re-verify". Each half is checked, so a compound with an
        # invented half - v53's "ghali-safal" - is still flagged.
        if "-" in lw and all(known_word(p) or _SKIP.match(p)
                             for p in lw.split("-") if p):
            continue
        if lw not in out:
            out.append(lw)
    return out
