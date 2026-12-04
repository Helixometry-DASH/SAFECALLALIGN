# -*- coding: utf-8 -*-
"""v59.1: remove the number artefacts that let a model tell scam from lawful calls.

Audit 2026-11-12, after the shared opening:
    sequential/repeated digits  en scam 55% / lawful 5%,  ko 86% / 8%,  zh 65% / 12%
These come from the v59 prompts (the example call contained 1234 and 5678), not from
fraud. Here every patterned number is replaced by a natural-looking one:
  * the same original number gets the same replacement everywhere in the PAIR (both
    twins share the opening, and a code read out twice must stay the same code);
  * phone numbers get formats that cannot belong to a real subscriber
    (US 555-01xx, KR 010-0xxx-xxxx, CN 1[12]x-xxxx-xxxx);
  * round amounts (50,000 / 10000) are left alone - only runs like 12,345 or 1111 change;
  * nothing else in the text is touched.

    envs/fraudgen/bin/python scripts/clean_numbers_v59_1.py --lang en
    -> v60/v59_1/dialogues/<lang>.jsonl, v60/v59_1/number_map_<lang>.json (pair -> {old: new})
The original files are only read.
"""
import argparse, hashlib, json, os, random, re, collections

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "v60", "v59_1")
SEQ = re.compile(r"0123|1234|2345|3456|4567|5678|6789|9876|8765|7654|6543|5432|4321|"
                 r"([1-9])\1{3}")
TOKEN = re.compile(r"(?<![\w])\+?\(?\d[\d\s\-().]*\d\)?(?![\w])|\d{4,}")
PHONE = {"en": re.compile(r"^\(?\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}$|^1[\s.-]?\d{3}[\s.-]\d{3}[\s.-]\d{4}$"),
         "ko": re.compile(r"^01[016789][\s-]?\d{3,4}[\s-]?\d{4}$|^0\d{1,2}[\s-]\d{3,4}[\s-]\d{4}$"),
         "zh": re.compile(r"^1[3-9]\d[\s-]?\d{4}[\s-]?\d{4}$")}


def patterned(tok):
    d = re.sub(r"\D", "", tok)
    return len(d) >= 4 and bool(SEQ.search(d))


def natural_digits(n, rng, first_nonzero=True):
    while True:
        s = "".join(str(rng.randrange(10)) for _ in range(n))
        if first_nonzero and s[0] == "0":
            continue
        if not SEQ.search(s) and len(set(s)) > min(2, n - 1):
            return s


def refill(tok, digits):
    it = iter(digits)
    return "".join(next(it) if c.isdigit() else c for c in tok)


def new_number(tok, lang, rng):
    d = re.sub(r"\D", "", tok)
    if PHONE.get(lang) and PHONE[lang].match(tok.strip()):
        if lang == "en":       # NANP fictional block 555-0100..0199
            body = d[-10:]
            nd = (d[:-10] if len(d) > 10 else "") + body[:3] + "55501" + natural_digits(2, rng, False)
            if body[:3] in ("555", "800", "888", "877", "866"):
                nd = (d[:-10] if len(d) > 10 else "") + natural_digits(3, rng) + "55501" + natural_digits(2, rng, False)
            return refill(tok, nd[-len(d):])
        if lang == "ko":       # 010-0xxx-xxxx: middle block starting 0 is never assigned
            nd = d[:3] + "0" + natural_digits(len(d) - 4, rng, False) if d.startswith("01") \
                else d[:2] + natural_digits(len(d) - 2, rng)
            return refill(tok, nd)
        if lang == "zh":       # 11x / 12x is not a mobile prefix
            nd = "1" + rng.choice("12") + natural_digits(len(d) - 2, rng, False)
            return refill(tok, nd)
    return refill(tok, natural_digits(len(d), rng, first_nonzero=d[0] != "0"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    a = ap.parse_args()
    src = os.path.join(ROOT, "out/dialogues_v59", f"{a.lang}.jsonl")
    R = [json.loads(l) for l in open(src, encoding="utf-8")]
    pairs = collections.defaultdict(list)
    for r in R:
        pairs[r["pair_id"]].append(r)
    maps, changed_calls, n_tok = {}, set(), 0
    for pid, recs in pairs.items():
        rng = random.Random(hashlib.sha1(f"v59.1:{pid}".encode()).hexdigest())
        m = {}
        for r in recs:
            for t in r["turns"]:
                for mt in TOKEN.finditer(t["text"]):
                    tok = mt.group(0).strip(" .-")
                    if tok and tok not in m and patterned(tok):
                        m[tok] = new_number(tok, a.lang, rng)
        if not m:
            continue
        maps[pid] = m
        keys = sorted(m, key=len, reverse=True)          # longest first
        rx = re.compile("|".join(re.escape(k) for k in keys))
        for r in recs:
            for t in r["turns"]:
                new = rx.sub(lambda x: m[x.group(0)], t["text"])
                if new != t["text"]:
                    t["text"] = new
                    changed_calls.add(r["id"])
        n_tok += len(m)
    os.makedirs(os.path.join(OUT, "dialogues"), exist_ok=True)
    with open(os.path.join(OUT, "dialogues", f"{a.lang}.jsonl"), "w", encoding="utf-8") as fh:
        for r in R:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(maps, open(os.path.join(OUT, f"number_map_{a.lang}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    # re-measure the imbalance on the cleaned text
    def share(v):
        rs = [r for r in R if r["variant"] == v]
        return 100 * sum(1 for r in rs if any(patterned(mt.group(0)) for t in r["turns"][4:]
                                               for mt in TOKEN.finditer(t["text"]))) / len(rs)
    print(f"[v59.1 {a.lang}] {n_tok} patterned numbers replaced in {len(maps)} pairs, "
          f"{len(changed_calls)} calls changed; patterned now: scam {share('fraud'):.1f}% "
          f"lawful {share('benign'):.1f}%")
    ex = next(iter(maps.items()), None)
    if ex:
        print("   e.g.", ex[0], list(ex[1].items())[:4])


if __name__ == "__main__":
    main()
