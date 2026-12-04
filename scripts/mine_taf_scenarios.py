# -*- coding: utf-8 -*-
"""Mine scenario cards from TeleAntiFraud-28k (Apache-2.0) to extend our taxonomy.

TeleAntiFraud's public text release has no transcripts, but every fraud call carries a
one-sentence description of what happened (the model rationale of its scene-labelling
step). Each description becomes a structured card, and each card is mapped to our 39
types or flagged NEW - so we learn what TeleAntiFraud adds instead of copying it.
Only scenario-level facts are kept; none of their text goes into our dialogues.

    CUDA_VISIBLE_DEVICES=<gpu> envs/fraudgen/bin/python scripts/mine_taf_scenarios.py
    -> out/taf_mining/cards.jsonl, out/taf_mining/summary.json
"""
import collections, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = "/home/girish/ref/teleantifraud/hf/unzipped/sft/sft"
OUT = os.path.join(ROOT, "out/taf_mining")


def our_types():
    """Our 39 types with their one-line glosses, from the taxonomy tables in docs."""
    out = {}
    for l in open(os.path.join(ROOT, "docs/taxonomy.md"), encoding="utf-8"):
        m = re.match(r"\|\s*(?:\u21b3\s*)?([a-z_]+)\s*\|\s*([^|]+)\|", l)
        if m and m.group(1) not in ("type",):
            out[m.group(1)] = m.group(2).strip()
    return out


def load_cases():
    rows = []
    for f in ("train.jsonl", "test.jsonl"):
        for l in open(os.path.join(SRC, f), encoding="utf-8"):
            r = json.loads(l)
            m = r["messages"]
            if len(m) != 6:                       # only fraud calls reach the type step
                continue
            mm = re.search(r'"reason"\s*:\s*"([^"]+)"', m[2]["content"])
            if mm:
                rows.append({"taf_type": r["answers"], "desc": mm.group(1),
                             "src": (r.get("audios") or [""])[0].split("/")[1]
                             if "/" in (r.get("audios") or [""])[0] else ""})
    return rows


PROMPT = """You analyse descriptions of Chinese telecom-fraud phone calls to build a fraud taxonomy.

Description (from the TeleAntiFraud-28k dataset, labelled "{taf_type}"):
{desc}

Our existing fraud types (name: gloss):
{types}

Return ONE JSON object, in English, with these keys:
  "impersonated": who the caller pretends to be (e.g. "bank loan manager", "e-commerce support", "tax office"),
  "sector": one of bank, payments, e-commerce, telecom, government, police, investment, education, employment, insurance, lottery, family, logistics, healthcare, other,
  "pretext": the story used to open the call, in a few words,
  "asks": list of what the caller wants the victim to do (e.g. "transfer money", "read OTP", "install app", "click link", "scan QR code", "give ID number", "pay deposit"),
  "harm": the main harm: money_transfer | credential_or_otp | personal_data | device_or_remote_access | account_or_loan_opened_in_victim_name | other,
  "tactics": list among authority, urgency, fear, reward, trust, isolation, social_proof, reciprocity,
  "victim_behaviour": compliant | skeptical | refuses | unclear,
  "maps_to": the single best-matching type name from OUR list, or "NEW" if none fits well,
  "new_type_name": if NEW, a short snake_case name for the scenario, else "",
  "subscenario": a short snake_case name for the specific variant (e.g. "loan_fee_upfront", "refund_app_download")
Return only the JSON object."""


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = load_cases()
    types = our_types()
    print(f"[mine] {len(cases)} fraud descriptions, {len(types)} of our types", flush=True)
    tlist = "\n".join(f"  {k}: {v}" for k, v in sorted(types.items()))
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    model = os.environ.get("FRAUD_LLM", "Qwen/Qwen3-32B-AWQ")
    tok = AutoTokenizer.from_pretrained(model)
    llm = LLM(model=model, max_model_len=8192,
              gpu_memory_utilization=float(os.environ.get("GEN_GPU_UTIL", "0.85")),
              quantization="awq" if "AWQ" in model else None, seed=0)
    sp = SamplingParams(temperature=0.2, top_p=0.9, max_tokens=500)
    prompts = [tok.apply_chat_template(
        [{"role": "user", "content": PROMPT.format(taf_type=c["taf_type"], desc=c["desc"],
                                                   types=tlist)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for c in cases]
    outs = llm.generate(prompts, sp)
    bad = 0
    with open(os.path.join(OUT, "cards.jsonl"), "w", encoding="utf-8") as fh:
        for c, o in zip(cases, outs):
            txt = o.outputs[0].text
            m = re.search(r"\{.*\}", txt, re.S)
            try:
                card = json.loads(m.group(0)) if m else None
            except ValueError:
                card = None
            if not card:
                bad += 1
                continue
            fh.write(json.dumps({**c, **card}, ensure_ascii=False) + "\n")
    cards = [json.loads(l) for l in open(os.path.join(OUT, "cards.jsonl"), encoding="utf-8")]
    C = lambda k: collections.Counter(str(x.get(k)) for x in cards).most_common(40)
    summ = {"cards": len(cards), "unparsed": bad, "maps_to": C("maps_to"),
            "harm": C("harm"), "sector": C("sector"), "victim_behaviour": C("victim_behaviour"),
            "new_types": collections.Counter(x.get("new_type_name") for x in cards
                                             if x.get("maps_to") == "NEW").most_common(60),
            "subscenarios": C("subscenario")}
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "subscenarios"},
                     ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
