#!/usr/bin/env python
"""
SAFECALLALIGN Stage 1 — profile validate-and-repair.

TeleAntiFraud 2.0's profiling.py runs validate_profile -> _repair_profile -> re-validate
before a profile is ever used. We had no such step, which is how broken Hindi reached the
dialogues untouched:

    caller_role   : "ICICI बँक का ग्राहक सेवा निर्देशक"   (बँक misspells बैंक;
                                                           निर्देशक means film director)
    initial_event : "...धन परिवर्तन वापसी प्रक्रिया में दिक्‍खत दिक्‍खत है"
                     (धन परिवर्तन = money conversion, not fund transfer;
                      दिक्‍खत misspelt with a stray joiner; and duplicated)

27 Hindi profiles carried बँक alone. No amount of dialogue-prompt work fixes a corrupt
scenario, so profiles are repaired at the source.

Two phases:
  DETECT  (no GPU) cheap deterministic flags - duplicated adjacent words, stray
          zero-width joiners, mixed-script fusion inside a word, empty/stub fields,
          and a per-language misspelling list.
  REPAIR  (GPU)    the flagged profiles' native-language fields are proofread by the
          judge model, which must return the same JSON keys with the text corrected and
          the meaning preserved. The result is re-validated; a profile that still fails
          keeps its original text and is recorded in the report.

Run:
  python scripts/repair_profiles.py --langs hi hi-en              # detect only
  python scripts/repair_profiles.py --langs hi hi-en --repair --apply
"""
import argparse, json, os, re, collections

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("FRAUD_LLM", "Qwen/Qwen2.5-72B-Instruct-AWQ")
LANG_NAME = {"en": "English", "zh": "Chinese", "ko": "Korean", "hi": "Hindi", "id": "Indonesian",
             "es": "Spanish", "vi": "Vietnamese", "pt": "Portuguese (Brazilian)",
             "hi-en": "Hinglish (romanised Hindi mixed with English)",
             "ko-en": "Konglish (Korean mixed with English)"}

# the free-text fields a dialogue is built from
FIELDS = ["caller_role", "receiver_profile", "initial_event", "risk_node",
          "grounding_summary", "safe_verification_channel", "benign_resolution"]

DUP_WORD = re.compile(r"\b(\w{3,})\s+\1\b", re.UNICODE)
JOINER = re.compile(r"[‌‍]")
FUSED = re.compile(r"[ऀ-ॿ가-힯一-鿿][a-z]{2,}"
                   r"|[A-Za-z][ा-ॏँ-ः]")
# per-language spellings seen to be wrong in the generated profiles
MISSPELL = {
    "hi": [("बँक", "बैंक"), ("दिक्‍खत", "दिक्कत"), ("निर्देशक", "प्रतिनिधि")],
    "hi-en": [("बँक", "बैंक")],
}

REPAIR_SYS = (
    "You proofread one fraud-scenario profile for a research dataset. Correct spelling, "
    "grammar, word choice and duplicated words in the given fields, and nothing else. "
    "Rules:\n"
    " - keep the meaning and the level of detail identical; do not invent or drop facts\n"
    " - write each field in {ln}, except real organisation names, which stay as written\n"
    " - a job title must be a plausible customer-service or security role, not an unrelated "
    "profession\n"
    " - remove duplicated words and stray invisible characters\n"
    " - never fuse two scripts inside one word\n"
    "Return JSON only, with exactly the keys you were given and no others.")


def flags(p, lang):
    out = []
    for f in FIELDS:
        v = str(p.get(f) or "")
        if not v.strip():
            out.append(f"{f}:empty"); continue
        if DUP_WORD.search(v):
            out.append(f"{f}:dup_word")
        if JOINER.search(v):
            out.append(f"{f}:zero_width_joiner")
        if FUSED.search(v):
            out.append(f"{f}:fused_script")
        for bad, _good in MISSPELL.get(lang, []):
            if bad in v:
                out.append(f"{f}:misspelt({bad})")
    return out


def deterministic_fix(p, lang):
    """The substitutions we are certain about, applied without a model."""
    n = 0
    for f in FIELDS:
        v = p.get(f)
        if not isinstance(v, str):
            continue
        o = v
        for bad, good in MISSPELL.get(lang, []):
            v = v.replace(bad, good)
        v = JOINER.sub("", v)
        v = DUP_WORD.sub(r"\1", v)
        if v != o:
            p[f] = v; n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", required=True)
    ap.add_argument("--repair", action="store_true", help="run the model proofread (needs a GPU)")
    ap.add_argument("--apply", action="store_true", help="write the repaired profiles back")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--tp", type=int, default=1)
    args = ap.parse_args()

    llm = tok = sp = None
    if args.repair:
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
        llm = LLM(model=MODEL, max_model_len=args.max_model_len, gpu_memory_utilization=0.92,
                  tensor_parallel_size=args.tp,
                  quantization="awq" if "AWQ" in MODEL else None)
        sp = SamplingParams(temperature=0.0, max_tokens=700)

    report = {}
    for lang in args.langs:
        path = os.path.join(HERE, "out", "profiles", f"{lang}.jsonl")
        if not os.path.exists(path):
            print(f"[rep] {lang}: no file"); continue
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        flagged = {i: flags(r, lang) for i, r in enumerate(rows)}
        flagged = {i: f for i, f in flagged.items() if f}
        kinds = collections.Counter(x.split(":")[1].split("(")[0] for f in flagged.values() for x in f)
        print(f"[rep] {lang}: {len(flagged)}/{len(rows)} profiles flagged  {dict(kinds)}", flush=True)

        det = sum(deterministic_fix(rows[i], lang) for i in flagged)
        print(f"[rep] {lang}: deterministic fixes applied to {det} fields", flush=True)

        repaired = 0
        if args.repair and flagged:
            ln = LANG_NAME.get(lang, lang)
            idx = sorted(flagged)
            prompts = []
            for i in idx:
                payload = {f: rows[i].get(f) for f in FIELDS}
                msgs = [{"role": "system", "content": REPAIR_SYS.format(ln=ln)},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
                try:    # Qwen3 / sarvam-m default to thinking mode
                    prompts.append(tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False))
                except TypeError:
                    prompts.append(tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True))
            outs = llm.generate(prompts, sp)
            for i, o in zip(idx, outs):
                txt = re.sub(r"<think>.*?</think>", "", o.outputs[0].text, flags=re.S | re.I)
                m = re.search(r"\{.*\}", txt, re.DOTALL)
                if not m:
                    continue
                try:
                    fixed = json.loads(m.group(0))
                except Exception:
                    try:
                        from json_repair import repair_json
                        fixed = json.loads(repair_json(m.group(0)))
                    except Exception:
                        continue
                cand = dict(rows[i])
                for f in FIELDS:
                    v = fixed.get(f)
                    # only accept a non-empty string of a sane length
                    if isinstance(v, str) and v.strip() and len(v) < 4 * max(1, len(str(rows[i].get(f) or ""))):
                        cand[f] = v.strip()
                if not flags(cand, lang):          # re-validate, as TAF 2.0 does
                    rows[i] = cand; repaired += 1
            print(f"[rep] {lang}: model repaired {repaired}/{len(idx)} flagged profiles", flush=True)

        left = sum(1 for r in rows if flags(r, lang))
        report[lang] = {"n": len(rows), "flagged": len(flagged), "deterministic_fields": det,
                        "model_repaired": repaired, "still_flagged": left}
        print(f"[rep] {lang}: still flagged after repair: {left}", flush=True)
        if args.apply:
            with open(path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[rep] {lang}: written back to {os.path.relpath(path, HERE)}", flush=True)

    outdir = os.path.join(HERE, "out", "profiles", "qc")
    os.makedirs(outdir, exist_ok=True)
    json.dump(report, open(os.path.join(outdir, "repair_report.json"), "w"),
              ensure_ascii=False, indent=1)
    print(f"[rep] report -> out/profiles/qc/repair_report.json")


if __name__ == "__main__":
    main()
