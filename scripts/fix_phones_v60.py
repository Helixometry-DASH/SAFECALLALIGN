# -*- coding: utf-8 -*-
"""v60: every phone number spoken in a call is moved into its region's range reserved for
fiction, so no generated call ever reads out a real subscriber's number.

    US / CA  NNN-555-01xx        (NANP fictional block)
    UK       07700 900xxx mobile, 020 7946 0xxx landline   (Ofcom drama ranges)
    AU       0491 570 xxx mobile, 02 5550 xxxx landline    (ACMA fiction ranges)

Card and account numbers are not phone numbers and are left alone (4-4-4-4 groups and
unseparated runs are skipped). The same original number maps to the same replacement
everywhere in the pair. Rewrites the given files in place, keeping a .pre_phones copy.

    python scripts/fix_phones_v60.py v60/dialogues/pilot_en_*.jsonl
"""
import hashlib, json, random, re, shutil, sys, collections

PAT = {
    "US": re.compile(r"(?<![\d-])(?:\+?1[\s.-])?\(?(\d{3})\)?[\s.-](\d{3})[\s.-](\d{4})(?![\d-])"),
    "CA": re.compile(r"(?<![\d-])(?:\+?1[\s.-])?\(?(\d{3})\)?[\s.-](\d{3})[\s.-](\d{4})(?![\d-])"),
    "UK": re.compile(r"(?<![\d-])(?:\+44\s?|0)(\d{2,4})[\s-]?(\d{3,4})[\s-]?(\d{3,4})(?![\d-])"),
    "AU": re.compile(r"(?<![\d-])(?:\+61\s?|0)(\d{1,3})[\s-]?(\d{3,4})[\s-]?(\d{3,4})(?![\d-])"),
}
OK = {"US": re.compile(r"555[\s.-]?01\d\d"), "CA": re.compile(r"555[\s.-]?01\d\d"),
      "UK": re.compile(r"07700\s?900\s?\d{3}|020\s?7946\s?0\d{3}"),
      "AU": re.compile(r"0491\s?570\s?\d{3}|02\s?5550\s?\d{4}")}


PHONE_CUE = re.compile(r"(?:phone|number|call|calling|ring|dial|line|hotline|mobile|cell|reach|"
                       r"text|contact|callback|helpline|extension)\W*(?:\w+\W+){0,4}$", re.I)
ID_CUE = re.compile(r"(?:social insurance|\bsin\b|social security|\bssn\b|account|transit|routing|"
                    r"sort code|bsb|card|reference|case|order|policy|licen[cs]e|passport|tax file|"
                    r"\btfn\b|national insurance|claim|tracking|invoice|member|customer id|iban|swift)"
                    r"\W*(?:\w+\W+){0,4}$", re.I)
OWN_CC = {"US": "+1", "CA": "+1", "UK": "+44", "AU": "+61"}


def is_phone(text, m, region):
    """Only numbers the sentence presents as a phone number - never an ID or account."""
    s = m.group(0)
    if s.lstrip().startswith("+") and not s.lstrip().startswith(OWN_CC[region]):
        return False                             # another country's number: leave it
    before = text[max(0, m.start() - 60):m.start()]
    cc = re.search(r"\+(\d{1,3})[\s.-]?$", before)       # "+212 " right before the match
    if cc and "+" + cc.group(1) != OWN_CC[region]:
        return False
    if ID_CUE.search(before):
        return False
    return bool(PHONE_CUE.search(before))


def fictional(region, original, rng):
    d = re.sub(r"\D", "", original)
    if region in ("US", "CA"):
        m = PAT[region].search(original)
        area = m.group(1) if m else "312"
        if area[0] in "01" or area in ("800", "888", "877", "866", "855", "844", "833"):
            area = rng.choice(["312", "415", "617", "212", "416", "604"])
        return f"({area}) 555-01{rng.randrange(10)}{rng.randrange(10)}"
    if region == "UK":
        return (f"07700 900{rng.randrange(10)}{rng.randrange(10)}{rng.randrange(10)}"
                if d.startswith(("07", "447")) else f"020 7946 0{rng.randrange(100, 1000)}")
    if region == "AU":
        return (f"0491 570 {rng.randrange(100, 1000)}" if d.startswith(("04", "614"))
                else f"02 5550 {rng.randrange(1000, 10000)}")
    return original


def main(paths):
    for path in paths:
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        shutil.copy2(path, path + ".pre_phones")
        bypair = collections.defaultdict(list)
        for r in rows:
            bypair[r["pair_id"]].append(r)
        n = 0
        for pid, recs in bypair.items():
            region = recs[0].get("region")
            if region not in PAT:
                continue
            rng = random.Random(hashlib.sha1(f"phones:{pid}".encode()).hexdigest())
            mp = {}
            for r in recs:
                for t in r["turns"]:
                    def sub(m, _txt=t["text"]):
                        s = m.group(0)
                        if not is_phone(_txt, m, region):
                            return s
                        digits = re.sub(r"\D", "", s)
                        if OK[region].search(s) or len(digits) < 9 or len(digits) > 12:
                            return s
                        if re.fullmatch(r"\d{4}[\s-]\d{4}[\s-]\d{4}(?:[\s-]\d{4})?", s.strip()):
                            return s                     # a card number, not a phone
                        if s not in mp:
                            mp[s] = fictional(region, s, rng)
                        return mp[s]
                    new = PAT[region].sub(sub, t["text"])
                    if new != t["text"]:
                        t["text"] = new
                        n += 1
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[phones] {path}: {n} turns changed")


if __name__ == "__main__":
    main(sys.argv[1:])
