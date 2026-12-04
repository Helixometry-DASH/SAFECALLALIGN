# -*- coding: utf-8 -*-
"""Read every call with a local LLM and flag the faults no regex can see.

The rule checks (verify_dialogue.py) catch formats and structure. The 2026-11-15 blind judge
also found logic faults in Hinglish/Hindi calls that only a reader notices: the victim pays
his own UPI ID yet the caller confirms receipt, an amount or account number changes
mid-call, the speakers swap roles, garbled words. This script asks a local model (default
Qwen3.8-27B, so no Codex quota is used) about each call PAIR and writes the pairs it flags.
Flagged pairs are then regenerated whole (gen_whole.py --index-file), never patched.

    CUDA_VISIBLE_DEVICES=5 envs/fraudgen/bin/python scripts/screen_logic.py \
        --lang hi --dialogues out/dialogues_hi/full/hi.jsonl
-> results/screen/<lang><tag>.screen.jsonl (one verdict per pair) and .screen_flagged.txt
Read-only: it never changes the dialogue file.
"""
import argparse, collections, json, os, re

LANG = {"hi": "Hindi", "hi-en": "Hinglish (Hindi-English, Roman script)", "en": "English",
        "ko": "Korean", "zh": "Chinese (Mandarin)"}
FACTS = {"hi": "an Indian fact that is wrong (Aadhaar is 12 digits, PAN like ABCDE1234F,\n"
               "   IFSC like SBIN0001234, UPI IDs look like name@bank, places in the right city)",
         "en": "a fact that is wrong for the country of the call (phone/ID/bank number formats,\n"
               "   organisations, currency, places)",
         "ko": "a fact that is wrong for Korea (phone/ID/account formats, organisations,\n"
               "   currency, places)",
         "zh": "a fact that is wrong for mainland China (phone/ID/account formats, organisations,\n"
               "   currency, places)"}
FACTS["hi-en"] = FACTS["hi"]

PROMPT = """You check synthetic phone calls written for research on protecting people from scams.
Each item is a PAIR that shares an opening: a SCAM version and a NORMAL (legitimate) version.
The calls are in {lang}. Read both and report ONLY real errors of these kinds:

1. contradiction: a fact changes inside one call (amount, account/phone number, name, date,
   organisation) without a reason in the story.
2. impossible_action: the story cannot happen as written - e.g. the victim pays his OWN
   UPI ID and the caller confirms receipt, a code is read out before it was sent, a
   transfer is made with no recipient given.
3. role_confusion: the caller says the victim's lines or the victim says the caller's.
4. garbled_language: words that are not {lang} (or not English loanwords), broken
   sentences, or text in the wrong script.
5. normal_asks: the NORMAL version asks for an OTP, PIN, password, card/account number,
   or a payment.
6. wrong_facts: {facts}.

Victims who comply quickly, or a simple story, are NOT errors. Do not report style.

Return ONLY JSON: {{"ok": true or false, "errors": [{{"call": "scam" or "normal",
"kind": "<one of the six kinds>", "turn": <number>, "what": "<short reason>"}}]}}

SCAM CALL:
{scam}

NORMAL CALL:
{normal}"""


def fmt(r):
    return "\n".join(f"{i + 1}. {'CALLER' if t['speaker'] == 'caller' else 'CALLEE'}: {t['text']}"
                     for i, t in enumerate(r["turns"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=sorted(LANG))
    ap.add_argument("--dialogues", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--limit", type=int, default=0, help="pairs; 0 = all")
    ap.add_argument("--tag", default="", help="suffix for the output files (e.g. _sample)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=64, help="pairs per batch; each batch is saved")
    ap.add_argument("--pairs", help="file of pair_ids: read only these (e.g. the corrected pairs)")
    ap.add_argument("--no-think", action="store_true",
                    help="answer directly (for pairs whose reasoning ran out of room, e.g. Hindi: the "
                         "model starts checking every word and never reaches its verdict)")
    ap.add_argument("--only-unreadable", action="store_true",
                    help="re-read only pairs whose saved verdict is unreadable; write to shard 9")
    a = ap.parse_args()
    pairs = collections.defaultdict(dict)
    for l in open(a.dialogues, encoding="utf-8"):
        r = json.loads(l)
        pairs[r["pair_id"]][r["variant"]] = r
    ids = [k for k in sorted(pairs) if {"fraud", "benign"} <= set(pairs[k])]
    if a.limit:                                   # a spread sample, not the first N types
        import random
        ids = sorted(random.Random(0).sample(ids, min(a.limit, len(ids))))
    if a.pairs:
        want = {x.strip() for x in open(a.pairs) if x.strip()}
        ids = [k for k in ids if k in want]
    if a.only_unreadable:
        import glob as _g
        bad = set()
        for f in _g.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results",
                                      "screen", f"{a.lang}{a.tag}.s*.screen.jsonl")):
            for l in open(f, encoding="utf-8"):
                v = json.loads(l)
                (bad.add if v.get("ok") is None else bad.discard)(v["pair_id"])
        ids = [k for k in ids if k in bad]
        a.shard, a.shards = 9, 1
    ids = ids[a.shard::a.shards] if not a.only_unreadable else ids
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "screen")
    os.makedirs(out_dir, exist_ok=True)
    # one verdict file per shard (results/screen/<lang><tag>.s<k>.screen.jsonl); a rerun skips
    # every pair any shard has already read
    import glob
    path = os.path.join(out_dir, f"{a.lang}{a.tag}.s{a.shard}.screen.jsonl")
    done = set()
    for f in glob.glob(os.path.join(out_dir, f"{a.lang}{a.tag}.s*.screen.jsonl")):
        for l in open(f, encoding="utf-8"):
            try:
                v = json.loads(l)
            except ValueError:
                continue
            if v.get("ok") is not None:           # unreadable verdicts are read again
                done.add(v["pair_id"])
    ids = [k for k in ids if k not in done]
    print(f"[screen] {a.lang} shard {a.shard}/{a.shards}: {len(ids)} pairs to read", flush=True)
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(model=a.model, max_model_len=32768, gpu_memory_utilization=0.88, max_num_seqs=128,
              limit_mm_per_prompt={"image": 0, "video": 0}, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=20000)
    kinds, flagged, unread, n = collections.Counter(), 0, 0, 0
    for c in range(0, len(ids), a.chunk):
        part = ids[c: c + a.chunk]
        prompts = [tok.apply_chat_template(
            [{"role": "user", "content": PROMPT.format(lang=LANG[a.lang], facts=FACTS[a.lang],
                                                       scam=fmt(pairs[k]["fraud"]),
                                                       normal=fmt(pairs[k]["benign"]))}],
            tokenize=False, add_generation_prompt=True, enable_thinking=not a.no_think) for k in part]
        outs = llm.generate(prompts, sp, use_tqdm=False)
        lines = []
        for k, o in zip(part, outs):
            txt = o.outputs[0].text.split("</think>")[-1]
            m = re.search(r"\{.*\}", txt, re.S)
            try:
                v = json.loads(m.group(0))
            except Exception:
                v = {"ok": None, "errors": [], "unreadable": txt[-300:]}
                unread += 1
            errs = [e for e in v.get("errors") or [] if isinstance(e, dict)]
            if v.get("ok") is False and errs:
                flagged += 1
                kinds.update(e.get("kind") for e in errs)
            lines.append(json.dumps({"pair_id": k, **v}, ensure_ascii=False) + "\n")
        with open(path, "a", encoding="utf-8") as fh:      # one write per batch: lines stay whole
            fh.writelines(lines)
        n += len(part)
        print(f"[screen] {a.lang} shard {a.shard}: {n}/{len(ids)} read, {flagged} flagged, "
              f"{unread} unreadable", flush=True)
    print(f"[screen] {a.lang} shard {a.shard} DONE: {n} pairs read, {flagged} flagged "
          f"({100 * flagged / max(1, n):.1f}%), {unread} unreadable verdicts; "
          f"kinds {dict(kinds.most_common())}", flush=True)


if __name__ == "__main__":
    main()
