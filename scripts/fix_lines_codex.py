# -*- coding: utf-8 -*-
"""Correct flagged dialogue LINES with Codex, leaving the rest of the call untouched.

User instruction (2026-11-16): "just correct manually where that line incorrect; if the
complete line is illogical then generate that again or generate that line correctly; use
codex for that". So instead of regenerating whole calls, each flagged pair goes to Codex
with the problems found (local logic screen, scripts/screen_logic.py, plus the rule
checks), and Codex returns only the lines to change:
  * a minimal correction of a line that is partly wrong, or
  * a fresh line when the whole line is illogical,
  * and, where a fix needs it, an earlier line too (e.g. the caller must state the UPI ID
    before the victim pays it).
A line in the SHARED opening (before the divergence turn) is changed identically in both
versions, so the twins stay twins. Codex may also say a reported problem is not an error.
Every corrected call must pass verify_dialogue's checks again; a pair that still fails
after a second attempt is dropped and listed.

    python scripts/fix_lines_codex.py --lang hi-en --dialogues out/dialogues_hi/full/hi-en.jsonl \
        --screen results/screen/hi-en.screen.jsonl --out out/dialogues_hi/full/hi-en_fixed.jsonl
-> --out (every pair: corrected, untouched or - if unfixable - left out), --out + .edits.jsonl
   (what changed, resumable), --out + .dropped.txt
"""
import argparse, collections, concurrent.futures as cf, importlib.util, json, os, re, sys, threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verify_dialogue as V                                                # noqa: E402

_spec = importlib.util.spec_from_file_location("_bv", os.path.join(HERE, "build_v2.py"))
_bv = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, ["build_v2"]
_spec.loader.exec_module(_bv)
sys.argv = _argv

LANG = {"hi": "Hindi (Devanagari script; common English terms like OTP, UPI may stay in Latin letters)",
        "hi-en": "Hinglish (Hindi-English code-switching, written ONLY in Roman script, Hindi-led)",
        "en": "English", "ko": "Korean", "zh": "Chinese (Mandarin, simplified)"}
INDIA = ("Indian facts: Aadhaar is 12 digits (or its last 4), PAN is like ABCDE1234F, IFSC is like "
         "SBIN0001234 (11 characters), UPI IDs look like name@okaxis, mobile numbers are 10 digits "
         "starting 6-9 and look random, instant payments are UPI (never Pix or a foreign system), "
         "places and pincodes belong to the same city.")

PROMPT = """You are correcting a synthetic phone call PAIR used to train a scam-protection assistant.
Both calls are in {lang}. They share their first {prefix} turns word for word (the opening);
after that the SCAM version goes on to defraud the callee and the NORMAL version is a
legitimate call that never asks for an OTP, PIN, password, card/account number or a payment.

A reviewer reported these problems:
{problems}

Fix ONLY what is wrong:
- If a line is partly wrong, correct it with the smallest change that makes it right.
- If a whole line is illogical, write a new line in its place that fits the call naturally.
- You may also change another line when the fix needs it (for example, the caller must give
  the exact UPI ID or full account number BEFORE the callee pays it; a number must stay the
  same everywhere it is repeated).
- If a reported problem is NOT actually an error, leave it and list it under "not_errors".
- Keep every changed line in the same language and script, the same speaker, roughly the same
  length, and natural spoken style. Keep the story, the outcome and the turn count unchanged.
  Do not add requests to the NORMAL call. Do not add warnings or explanations that were not there.
{facts}
Lines inside the shared opening (turns 1-{prefix}) must read the same in both calls: give
such an edit once with "call": "both".

Return ONLY JSON:
{{"edits": [{{"call": "scam" | "normal" | "both", "turn": <number>, "text": "<the full new line>"}}],
  "not_errors": ["<short note>"]}}

SCAM CALL:
{scam}

NORMAL CALL:
{normal}"""


def fmt(r):
    return "\n".join(f"{i + 1}. {'CALLER' if t['speaker'] == 'caller' else 'CALLEE'}: {t['text']}"
                     for i, t in enumerate(r["turns"]))


def rule_faults(r, lang):
    """Rule-check faults of one call, as (turn or None, reason)."""
    d = dict(r); d["_caller_name"] = r.get("caller_name"); d["_callee_name"] = r.get("callee_name")
    whole = V.check_fraud(d, lang) if r["variant"] == "fraud" else V.check_benign(d, lang, len(r["turns"]))
    out = []
    for i, t in enumerate(r["turns"]):
        for b in (V.india_facts([t], lang) if lang in ("hi", "hi-en") else []):
            out.append((i + 1, b))
        if lang == "hi" and V.WAH.search(t["text"]) and V.BAD_NEWS.search(t["text"]):
            out.append((i + 1, "wah_on_bad_news (\"वाह\"/wow as a reaction to bad news)"))
    seen = {b for _, b in out}
    out += [(None, b) for b in whole if b.split(" ")[0] not in seen]
    return out, whole


def problems_text(screen_errs, faults):
    lines = []
    for e in screen_errs:
        lines.append(f"- {e.get('call', '?')} call, turn {e.get('turn', '?')}: {e.get('kind', '')} - {e.get('what', '')}")
    for call, (turn, b) in faults:
        lines.append(f"- {call} call{', turn ' + str(turn) if turn else ''}: rule check failed: {b}")
    return "\n".join(lines)


def apply(pair, edits, prefix):
    new = {k: json.loads(json.dumps(v, ensure_ascii=False)) for k, v in pair.items()}
    for e in edits:
        try:
            i = int(e["turn"]) - 1
        except Exception:
            continue
        # Codex sometimes copies the "CALLER:" / "CALLEE:" label of the transcript into the line
        txt = re.sub(r"^\s*(?:\d+\.\s*)?(?:CALLER|CALLEE)\s*:\s*", "", (e.get("text") or "").strip())
        if not txt:
            continue
        calls = {"scam": ["fraud"], "normal": ["benign"], "both": ["fraud", "benign"]}.get(e.get("call"), [])
        if i < prefix:                       # the opening is shared: keep the twins identical
            calls = ["fraud", "benign"]
        for c in calls:
            if 0 <= i < len(new[c]["turns"]):
                new[c]["turns"][i]["text"] = txt
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=sorted(LANG))
    ap.add_argument("--dialogues", required=True)
    ap.add_argument("--screen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", help="comma list of pair_ids (testing)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--effort", default="medium")
    a = ap.parse_args()

    pairs = collections.OrderedDict()
    for l in open(a.dialogues, encoding="utf-8"):
        r = json.loads(l)
        pairs.setdefault(r["pair_id"], {})[r["variant"]] = r
    screen = {}
    for l in open(a.screen, encoding="utf-8"):
        v = json.loads(l)
        if v.get("ok") is False and v.get("errors"):
            screen[v["pair_id"]] = [e for e in v["errors"] if isinstance(e, dict)]
    todo = {}
    for k, p in pairs.items():
        faults = []
        for var, name in (("fraud", "scam"), ("benign", "normal")):
            f, _ = rule_faults(p[var], a.lang)
            faults += [(name, x) for x in f]
        if k in screen or faults:
            todo[k] = (screen.get(k, []), faults)
    if a.only:
        keep = set(a.only.split(","))
        todo = {k: v for k, v in todo.items() if k in keep}
    log_path = a.out + ".edits.jsonl"
    done = {}
    if os.path.exists(log_path):
        for l in open(log_path, encoding="utf-8"):
            x = json.loads(l)
            done[x["pair_id"]] = x
    print(f"[fix] {a.lang}: {len(pairs)} pairs, {len(todo)} to correct "
          f"({len(screen)} from the logic screen), {len(done)} already done", flush=True)
    lock = threading.Lock()
    facts = INDIA if a.lang in ("hi", "hi-en") else ""

    def one(k):
        scr, faults = todo[k]
        p = pairs[k]
        prefix = int(p["fraud"].get("prefix_turns") or p["fraud"].get("divergence_turn") or 4)
        probs = problems_text(scr, faults)
        cur, notes, why = p, [], ""
        for attempt in range(2):
            prompt = PROMPT.format(lang=LANG[a.lang], prefix=prefix, problems=probs + why,
                                   facts=facts, scam=fmt(cur["fraud"]), normal=fmt(cur["benign"]))
            try:
                ans = _bv.ask(prompt, effort=a.effort, model=a.model) or ""
            except Exception as e:                         # quota or transport: stop, resumable
                return {"pair_id": k, "status": "error", "error": str(e)[:300]}
            j = _bv_json(ans)
            edits = j.get("edits") or []
            notes += j.get("not_errors") or []
            cand = apply(cur, edits, prefix)
            left = []
            for var in ("fraud", "benign"):
                f, whole = rule_faults(cand[var], a.lang)
                left += [b for _, b in f] + whole
            same_prefix = all(cand["fraud"]["turns"][i]["text"] == cand["benign"]["turns"][i]["text"]
                              for i in range(min(prefix, len(cand["fraud"]["turns"]))))
            if not left and same_prefix:
                changed = [(var, i + 1, p[var]["turns"][i]["text"], cand[var]["turns"][i]["text"])
                           for var in ("fraud", "benign") for i in range(len(p[var]["turns"]))
                           if p[var]["turns"][i]["text"] != cand[var]["turns"][i]["text"]]
                return {"pair_id": k, "status": "fixed" if changed else "no_change", "attempts": attempt + 1,
                        "changed": changed, "not_errors": notes, "problems": probs, "pair": cand}
            cur = cand
            why = ("\n\nYOUR PREVIOUS CORRECTION STILL FAILS these checks - fix them too: "
                   + "; ".join(sorted(set(left))) + ("" if same_prefix else "; the opening lines differ"))
        return {"pair_id": k, "status": "unfixable", "problems": probs, "left": why}

    def _bv_json(out):
        dec, best = json.JSONDecoder(), None
        for i, ch in enumerate(out):
            if ch == "{":
                try:
                    obj, _ = dec.raw_decode(out[i:])
                    if isinstance(obj, dict) and "edits" in obj:
                        best = obj
                except ValueError:
                    pass
        return best or {}

    rest = [k for k in todo if k not in done or done[k]["status"] == "error"]
    stop = False
    with open(log_path, "a", encoding="utf-8") as fh, cf.ThreadPoolExecutor(a.workers) as ex:
        for res in ex.map(one, rest):
            with lock:
                if res["status"] == "error":
                    print(f"[fix] stopping: {res['error']}", flush=True)
                    stop = True
                fh.write(json.dumps(res, ensure_ascii=False) + "\n"); fh.flush()
                done[res["pair_id"]] = res
    st = collections.Counter(v["status"] for v in done.values())
    dropped = sorted(k for k, v in done.items() if v["status"] == "unfixable")
    with open(a.out, "w", encoding="utf-8") as fh:
        for k, p in pairs.items():
            if k in dropped:
                continue
            q = done[k]["pair"] if k in done and done[k]["status"] == "fixed" else p
            for var in ("fraud", "benign"):
                fh.write(json.dumps(q[var], ensure_ascii=False) + "\n")
    open(a.out + ".dropped.txt", "w").write("\n".join(dropped))
    n_lines = sum(len(v.get("changed") or []) for v in done.values())
    print(f"[fix] {a.lang}: {dict(st)}; {n_lines} lines changed; {len(dropped)} pairs dropped"
          + ("; STOPPED EARLY - rerun to resume" if stop else ""), flush=True)


if __name__ == "__main__":
    main()
