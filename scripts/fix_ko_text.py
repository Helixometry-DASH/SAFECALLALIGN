# -*- coding: utf-8 -*-
"""Repair two Korean text defects found in the 2026-11-12 quality audit, in place of
regenerating (which would change the pair set and therefore the splits).

  1. Chinese/Japanese characters inside Korean sentences ("윤专员님", "전화号码") - the
     generator slipping scripts. The Korean TTS voice cannot read them.
  2. Placeholder hotlines (1588-1234, 1588-0000, 1588-1588 ...).
       * lawful calls and the shared prefix: the agent should not recite a made-up
         number, so it is replaced by a reference to the official channel;
       * scam branch after the fork: a scammer giving a made-up number is realistic,
         so only the patterned digits are replaced (deterministically, consistent
         within a call).

Only the listed turns change; every other character of the call is kept. Each
rewrite is machine-checked: no Han/Kana left, no placeholder number left, every other
digit run preserved, and the edit small. Output: out/fix_ko/fixed.json (key -> text).

    envs/fraudgen/bin/python scripts/fix_ko_text.py            # rewrite + verify
"""
import difflib, hashlib, importlib.util, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location("_bv", os.path.join(HERE, "build_v2.py"))
_bv = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, ["build_v2"]
_spec.loader.exec_module(_bv)
sys.argv = _argv

HAN = re.compile(r"[一-鿿぀-ヿ]")
FAKE = re.compile(r"(?<![\d-])(1[5-6]\d\d)-(\d{4})(?![\d-])")
DIG = re.compile(r"\d+")


def is_fake(pre, suf):
    return (len(set(suf)) == 1 or suf.startswith("000") or suf == pre
            or suf in ("1234", "0001", "0002", "0080", "0088", "2345", "5678", "9876"))


def fake_numbers(text):
    return [m.group(0) for m in FAKE.finditer(text) if is_fake(m.group(1), m.group(2))]


PROMPT = """You are fixing Korean phone-call dialogue lines. Each item has a `task` list:

  fix_chinese     The line contains Chinese or Japanese characters by mistake
                  (e.g. "윤专员님", "전화号码", "什么事라도", "김女士"). Replace ONLY those
                  characters with the natural Korean word for them ("담당자님",
                  "전화번호", "무슨 일이라도", "김 고객님"). Do not change anything else.
  official_channel  The line gives a made-up customer-service number (listed in `numbers`).
                  The speaker is a GENUINE employee. Rewrite only that part so it refers to
                  the official channel instead of reciting a number - e.g. "카드 뒷면에 있는
                  공식 고객센터 번호", "공식 앱이나 홈페이지에 나온 고객센터" - whichever fits
                  the organisation. Do NOT write any phone number in its place.

Rules: keep the speaker's meaning, tone and politeness level exactly; keep every other
number, name, amount and URL exactly as written; output natural spoken Korean with no
Chinese or Japanese characters; change nothing that the task does not require.

Return ONE JSON object mapping each `key` to its corrected line, and nothing else.

ITEMS:
{items}
"""


def extract_json(out):
    """The last top-level JSON object in the reply."""
    dec = json.JSONDecoder()
    best = None
    for i, ch in enumerate(out):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(out[i:])
                if isinstance(obj, dict):
                    best = obj
            except ValueError:
                pass
    return best or {}


def check(orig, new, tasks):
    bad = []
    if not new or not new.strip():
        return ["empty"]
    if HAN.search(new):
        bad.append("still_has_han")
    if fake_numbers(new):
        bad.append("still_fake_number")
    # every digit run outside the placeholder numbers must survive unchanged
    strip = lambda s: FAKE.sub(lambda m: "" if is_fake(m.group(1), m.group(2))
                               else m.group(0), s)
    if sorted(DIG.findall(strip(orig))) != sorted(DIG.findall(strip(new))):
        bad.append("digits_changed")
    # similarity only means something when most of the line was already Korean
    han_share = len(HAN.findall(orig)) / max(1, len(re.sub(r"\W", "", orig)))
    if "official_channel" not in tasks and han_share < 0.3:
        r = difflib.SequenceMatcher(None, HAN.sub("", orig), new).ratio()
        if r < 0.75:
            bad.append(f"too_different:{r:.2f}")
    return bad


def main():
    todo = json.load(open(os.path.join(ROOT, "out/fix_ko/todo.json"), encoding="utf-8"))
    out_p = os.path.join(ROOT, "out/fix_ko/fixed.json")
    fixed = json.load(open(out_p, encoding="utf-8")) if os.path.exists(out_p) else {}

    # 1) scam branch, after the fork: deterministic digit replacement
    for t in todo:
        if t["in_prefix"] or t["variant"] != "fraud" or "fake_hotline" not in t["why"]:
            continue
        rng = random.Random(hashlib.sha1(t["pair_id"].encode()).hexdigest())
        txt = t["text"]
        for f in fake_numbers(txt):
            while True:
                suf = f"{rng.randrange(1000, 10000):04d}"
                if not is_fake(f[:4], suf):
                    break
            txt = txt.replace(f, f"{f[:4]}-{suf}")
        if HAN.search(txt):
            t["text_for_llm"] = txt          # still needs the Chinese fix
        else:
            fixed[t["key"]] = txt

    # 2) everything else through the model; prefix texts once, applied to both twins
    items, seen = [], {}
    for t in todo:
        if t["key"] in fixed:
            continue
        txt = t.get("text_for_llm", t["text"])
        tasks = (["fix_chinese"] if HAN.search(txt) else []) + \
                (["official_channel"] if fake_numbers(txt) and
                 (t["in_prefix"] or t["variant"] == "benign") else [])
        k = t["key"]
        if t["in_prefix"]:
            if txt in seen:
                continue
            seen[txt] = k
        items.append({"key": k, "task": tasks, "numbers": fake_numbers(txt), "text": txt})

    for attempt in range(3):
        pend = [it for it in items if it["key"] not in fixed]
        if not pend:
            break
        print(f"[fix] attempt {attempt + 1}: {len(pend)} lines to rewrite", flush=True)
        for b in range(0, len(pend), 35):
            batch = pend[b:b + 35]
            raw = _bv.ask(PROMPT.format(items=json.dumps(batch, ensure_ascii=False, indent=1)),
                          effort="medium", model="gpt-6.1-sol")
            got = extract_json(raw)
            for it in batch:
                new = (got.get(it["key"]) or "").strip()
                bad = check(it["text"], new, it["task"])
                if bad:
                    print(f"  REJECT {it['key']}: {bad}  -> {new[:80]}", flush=True)
                else:
                    fixed[it["key"]] = new
            json.dump(fixed, open(out_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 3) prefix texts: the same fix for every turn (both twins) that had that text
    by_text = {}
    for t in todo:
        if t["in_prefix"] and t["key"] in fixed:
            by_text[t.get("text_for_llm", t["text"])] = fixed[t["key"]]
    for t in todo:
        if t["in_prefix"] and t["key"] not in fixed:
            src = t.get("text_for_llm", t["text"])
            if src in by_text:
                fixed[t["key"]] = by_text[src]
    json.dump(fixed, open(out_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    left = [t["key"] for t in todo if t["key"] not in fixed]
    print(f"[fix] {len(fixed)}/{len(todo)} turns fixed; {len(left)} left: {left[:8]}")


if __name__ == "__main__":
    main()
