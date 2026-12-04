# -*- coding: utf-8 -*-
"""Rescore every saved model output with the official v2 scorer (scripts/metrics_v2.py).

No model is run: decisions are read from disk.
  English (seen test): first English ETPA model (own / calibrated / + state rule), and every
  English STEP-IN-family run (SFT, step DPO, ETO, GRPO, Dr. GRPO, constrained GRPO at each G,
  ETO + GRPO, STEP-IN-TIPO, STEP-IN), calibrated and uncalibrated
  All languages (seen + unseen): the 5-language model (own decisions, + state rule) and the
  4-language model on Hinglish (held out)
Writes results/metrics_v2/scores.json (+ 95% bootstrap CIs) and paired tests on key pairs.

    python scripts/rescore_v2.py
"""
import glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "stepin"))
from metrics_v2 import score_v2, paired_bootstrap, KEYS

OUT = os.path.join(ROOT, "results/metrics_v2"); os.makedirs(OUT, exist_ok=True)
BOOT = int(os.environ.get("BOOT", 1000))
REL = os.path.join(ROOT, "release/SAFECALLALIGN")
import importlib.util
spec = importlib.util.spec_from_file_location("sr", os.path.join(ROOT, "stepin/state_rule.py"))
sr = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(sr)
except SystemExit:
    pass


def gold(L, sp):
    return [json.loads(l) for l in open(f"{REL}/{L}/{sp}/annotations/calls.jsonl") if l.strip()]


def etpa_rows(label_dir):
    fs = sorted(glob.glob(f"{label_dir}/s*.jsonl"))
    return {r["id"]: sorted(r["decisions"], key=lambda x: x["turn"]) for f in fs for r in map(json.loads, open(f))}


def to_preds(calls, dec):
    return {(c["id"], t["index"]): dec[c["id"]][i] for c in calls for i, t in enumerate(c["turns"])}


res, dets = {}, {}
def run(key, calls, dec):
    calls = [c for c in calls if c["id"] in dec]
    m, d = score_v2(calls, to_preds(calls, dec), boot=BOOT, return_details=True)
    res[key] = m; dets[key] = d
    print(f"{key:58s}", " ".join(f"{k} {m[k]:.3f}" for k in ("TIR", "A_F1", "BCFAR", "NID", "PIR", "PHIR", "TIR_remedy", "redundancy_rate")),
          f"warn/call {m['warnings_per_fraud_call']:.2f}", flush=True)


# ---------------- English seen test
en = gold("en", "test")
R = os.path.join(ROOT, "runs/stepin_en")
v1 = etpa_rows(os.path.join(ROOT, "runs/eval_ETPA_final_test"))
own = {k: [x["action"] for x in v] for k, v in v1.items()}
harm = {k: [x.get("z_harm", "NONE") for x in v] for k, v in v1.items()}
run("en/test | ETPA English-only | own decisions", en, own)
run("en/test | ETPA English-only | own + state rule", en, {k: sr.state_harm_rule(own[k], harm[k]) for k in own})
f = f"{R}/etpa_v1/decisions_test.jsonl"
if os.path.exists(f):
    cal = {r["id"]: r["calibrated"] for r in map(json.loads, open(f))}
    run("en/test | ETPA English-only | calibrated", en, cal)
    run("en/test | ETPA English-only | calibrated + state rule", en, {k: sr.state_harm_rule(cal[k], harm[k]) for k in cal})
NAMES = [("sft_s0/ep2", "SFT"), ("stepdpo_s0/ep2", "step DPO"), ("eto_s0/ep2", "ETO"), ("eto_grpo_s0/ep2", "ETO + GRPO"),
         ("grpo_s0/ep2", "GRPO G=8"), ("drgrpo_s0/ep2", "Dr. GRPO G=8")] + \
        [(f"cgrpo_G{g}_s0/ep2", f"constrained GRPO G={g}") for g in (4, 8, 16, 32)] + \
        [(f"grpo_G{g}_s0/ep2", f"GRPO G={g}") for g in (4, 16, 32)] + [(f"drgrpo_G{g}_s0/ep2", f"Dr. GRPO G={g}") for g in (4, 16, 32)] + \
        [("tipo_s0/ep2", "STEP-IN-TIPO"), ("stepin3_s0/ep2", "STEP-IN")]
for d, name in NAMES:
    f = f"{R}/{d}/decisions_test.jsonl"
    if not os.path.exists(f):
        continue
    rows = list(map(json.loads, open(f)))
    run(f"en/test | {name} | calibrated", en, {r["id"]: r["calibrated"] for r in rows})
    if name in ("SFT", "STEP-IN-TIPO", "STEP-IN"):
        run(f"en/test | {name} | uncalibrated", en, {r["id"]: r["uncalibrated"] for r in rows})

# ---------------- all languages: 5-language model, 4-language model on Hinglish (held out)
for model, langs in (("all5_s0", ("en", "zh", "ko", "hi", "hi-en")), ("all4_s0", ("hi-en",))):
    for L in langs:
        for sp in ("test", "test_unseen"):
            d = os.path.join(ROOT, f"runs/eval_ETPA_final_{model}_{L.replace('-', '_')}_{sp}")
            if not glob.glob(f"{d}/s*.jsonl"):
                continue
            rows = etpa_rows(d)
            o = {k: [x["action"] for x in v] for k, v in rows.items()}
            hz = {k: [x.get("z_harm", "NONE") for x in v] for k, v in rows.items()}
            tag = "5-language model" if model == "all5_s0" else "4-language model (Hinglish held out)"
            g = gold(L, sp)
            run(f"{L}/{sp} | {tag} | own decisions", g, o)
            run(f"{L}/{sp} | {tag} | own + state rule", g, {k: sr.state_harm_rule(o[k], hz[k]) for k in o})

# ---------------- paired tests (English seen test, same calls)
PAIRS = [("en/test | STEP-IN-TIPO | calibrated", "en/test | constrained GRPO G=8 | calibrated"),
         ("en/test | STEP-IN-TIPO | calibrated", "en/test | constrained GRPO G=32 | calibrated"),
         ("en/test | STEP-IN-TIPO | calibrated", "en/test | SFT | calibrated"),
         ("en/test | STEP-IN | calibrated", "en/test | STEP-IN-TIPO | calibrated"),
         ("en/test | ETPA English-only | own decisions", "en/test | STEP-IN-TIPO | calibrated"),
         ("en/test | ETPA English-only | calibrated", "en/test | STEP-IN-TIPO | calibrated"),
         ("en/test | ETPA English-only | own + state rule", "en/test | STEP-IN-TIPO | calibrated")]
paired = {}
for a, b in PAIRS:
    if a in dets and b in dets:
        paired[f"{a}  VS  {b}"] = {k: paired_bootstrap(dets[a], dets[b], k, boot=BOOT) for k in ("TIR", "A_F1", "BCFAR", "NID", "PIR")}
json.dump({"scores": res, "paired": paired, "note": "scripts/metrics_v2.py, per-harm events, windows end before harm"},
          open(os.path.join(OUT, "scores.json"), "w"), indent=1)
print("wrote", os.path.join(OUT, "scores.json"))
