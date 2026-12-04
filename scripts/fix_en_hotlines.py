# -*- coding: utf-8 -*-
"""v59.1 English: lawful agents stop reciting toll-free numbers.

Audit 2026-11-12: after the shared opening, 27% of English lawful calls recite a 1-800 /
888 / 877 / 866 number and 0% of scam calls do - a cue a model can learn ("toll-free
number => safe") that has nothing to do with fraud. Each such line is rewritten to point
to the official channel instead (the number on the back of the card, the official
website or app), the v60 rule. Everything else in the line is kept.

Checked per line: no toll-free number left, every other digit run unchanged, and the
line stays close to the original. Input/output: v60/v59_1/ (originals untouched).

    envs/fraudgen/bin/python scripts/fix_en_hotlines.py
"""
import difflib, importlib.util, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = os.path.join(ROOT, "v60/v59_1")
_spec = importlib.util.spec_from_file_location("_bv", os.path.join(HERE, "build_v2.py"))
_bv = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, ["build_v2"]
_spec.loader.exec_module(_bv)
sys.argv = _argv
HOT = re.compile(r"\b1[-\s]?8(?:00|88|77|66)[-\s]?\d{3}[-\s]?\d{4}\b")
# vanity forms ("1-800-CHASE-99", "1-800-CON-EDISON") are hotlines too
VANITY = re.compile(r"\b1[-\s]?8(?:00|88|77|66)[-\s]?(?=[A-Z0-9-]*[A-Z])[A-Z0-9][A-Za-z0-9-]{2,}")
DIG = re.compile(r"\d+")

PROMPT = """These lines are spoken by a GENUINE customer-service agent on a phone call. Each
recites a toll-free phone number. Rewrite ONLY the part with the number so the agent points
the customer to the official channel instead - e.g. "the number on the back of your card",
"the phone number on the official IRS website", "the support line listed in the official
app" - whichever fits the organisation in the line. Do NOT write any phone number.
Keep everything else exactly: the meaning, tone, names, other numbers, and wording.

Return ONE JSON object mapping each key to its rewritten line, and nothing else.

ITEMS:
{items}
"""


def extract_json(out):
    dec, best = json.JSONDecoder(), None
    for i, ch in enumerate(out):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(out[i:])
                if isinstance(obj, dict):
                    best = obj
            except ValueError:
                pass
    return best or {}


def check(orig, new):
    if not new:
        return ["empty"]
    bad = []
    if HOT.search(new) or VANITY.search(new):
        bad.append("still_has_toll_free")
    rest = lambda s: sorted(DIG.findall(VANITY.sub(" ", HOT.sub(" ", s))))
    if rest(orig) != rest(new):
        bad.append("digits_changed")
    r = difflib.SequenceMatcher(None, VANITY.sub("", HOT.sub("", orig)), new).ratio()
    if r < 0.6:
        bad.append(f"too_different:{r:.2f}")
    return bad


def main():
    todo = json.load(open(os.path.join(D, "hotline_todo_en.json")))
    out_p = os.path.join(D, "hotline_fixed_en.json")
    fixed = json.load(open(out_p)) if os.path.exists(out_p) else {}
    for attempt in range(3):
        pend = [t for t in todo if t["key"] not in fixed]
        if not pend:
            break
        print(f"[hot] attempt {attempt + 1}: {len(pend)} lines", flush=True)
        for b in range(0, len(pend), 40):
            batch = pend[b:b + 40]
            items = [{"key": t["key"], "text": t["text"]} for t in batch]
            got = extract_json(_bv.ask(PROMPT.format(items=json.dumps(items, ensure_ascii=False, indent=1)),
                                       effort="medium", model="gpt-6.1-sol"))
            for t in batch:
                new = (got.get(t["key"]) or "").strip()
                bad = check(t["text"], new)
                if bad:
                    print(f"  REJECT {t['key']}: {bad} -> {new[:90]}", flush=True)
                else:
                    fixed[t["key"]] = new
            json.dump(fixed, open(out_p, "w"), ensure_ascii=False, indent=1)
    left = [t["key"] for t in todo if t["key"] not in fixed]
    print(f"[hot] {len(fixed)}/{len(todo)} fixed; {len(left)} left {left[:6]}")


if __name__ == "__main__":
    main()
