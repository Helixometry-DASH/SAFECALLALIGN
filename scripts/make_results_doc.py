# -*- coding: utf-8 -*-
"""Render results/RESULTS.md from the recorded CSVs. Never hand-edit the output.

The point of generating it is that a hand-maintained results table drifts: someone
pastes a number, a run is repeated, and the document and the data disagree with no way
to tell which is right. Here the CSVs are the only source of truth and this file is a
view over them, so regenerating after any new run is always safe and always current.

Caveats live in CAVEATS below rather than in the CSV, because they are claims about how
an experiment should be READ, not measurements. They are kept next to the numbers they
qualify so a reader cannot pick up the headline without them.

    envs/fraudgen/bin/python scripts/make_results_doc.py
"""
import collections, csv, glob, datetime, json, os, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

# Status of each experiment. Numbers never live here - only what the experiment is and
# whether it has run. The rows themselves come from main_results.csv.
EXPERIMENTS = [
    ("E0", "Dataset + verification",
     "Is the corpus internally consistent enough to train on?", "done",
     "2,045 pairs / 4,086 calls / 69,836 decision points / 3,970 event windows; "
     "32/32 verification checks; 82.8% tier agreement vs a stronger annotator"),
    ("E1", "Reference baselines",
     "What score comes for free, with no model?", "done",
     "best honest baseline = keyword regex at A-F1 0.285"),
    ("E2", "Zero-shot ALM (streaming)",
     "Can an off-the-shelf audio LM already do this?", "done",
     "Qwen2.5-Omni-3B loses to the regex"),
    ("E2b", "Text upper bound",
     "Is the difficulty just that audio is hard?", "done",
     "Qwen3-32B on gold transcripts: better, still unusable; warns before T_s on 93%"),
    ("E3", "Stage 1 - supervised (SFT)",
     "Does supervised training on these labels yield a working policy?", "done",
     "both splits scored, checkpoint frozen at checkpoints/etpa_stage1_v1. Learns "
     "WHEN to speak only: five linear heads, 92,205 params, no loss on the LM head"),
    ("E3b", "Stage 1b - advice SFT (pi_U)",
     "Can the utterance channel be taught without disturbing pi_A?", "done",
     "separate text-only LoRA on the merged stage-1 base, 5,844 gold turns (6/call); "
     "held-out val CE 3.689 -> 1.175 (ppl 40.0 -> 3.24) on 183 unseen calls. Advice on "
     "test: grounding 0.771 (gold 0.753, zero-shot 0.075, Qwen3-32B 0.348), "
     "cites_nothing 0.122 (gold 0.116), names_channel 0.480 (gold 0.665). Action read "
     "with the adapter DISABLED: 11,193/11,200 test turns and 14,163/14,168 unseen turns "
     "match stage 1 (bf16 merge rounding, max |dp_none| 0.067); A-F1 and test TIR@1% "
     "unchanged, unseen TIR@1% 0.981 -> 0.984 is that rounding, not training"),
    ("E4", "Stage 2 - preference (DPO)",
     "Does preference alignment improve on SFT?", "done (step 50)",
     "13,594 units, 212 steps. Gain is in RESTRAINT, not A-F1: false-alarm benign "
     "calls 19 -> 9 (10 fixed, 0 broken, McNemar p=0.002); warnings before T_s 30 -> "
     "11 (19 fixed, 0 broken, p<0.0001); A-F1 +0.002, Delay +0.33 s. Cannot help the "
     "advice channel: DPO reshapes an existing distribution and pi_U had none"),
    ("E5", "Stage 3 - GRPO on the utterance channel",
     "Can RL improve what the model says beyond SFT?", "v1 rejected (reward hacking)",
     "R_protect from the lexical rubric, KL anchor to stage 1b, 1,948 prompts x G=4. "
     "Every lexical column improved (names_channel 0.46 -> 0.83 on val at step 20) while "
     "a blind, position-debiased Qwen3-32B judge (88.7% agreement with annotators on "
     "their own pairs) preferred stage 1b 408-58 (p~1e-66): the policy swapped concrete "
     "routes for the rewarded word 'independently' (74% -> 100% of replies) and dropped "
     "content to pass the length term. Judge also prefers GOLD over stage 1b 305-155, so "
     "headroom is real; a v2 needs a non-lexical reward and a second evaluator"),
    ("E5b", "Final model (stage 2 decisions + stage 1b words)",
     "Does the combined model keep both parts' results?", "built, not yet evaluated",
     "frozen in checkpoints/etpa_final_v1; evaluate with scripts/run_final.sh"),
    ("E6", "Ablations",
     "Which loss term earns its place?", "not started",
     "plan as one sweep with E4/E5; add the frozen-audio-tower condition"),
    ("E7", "Cross-backbone (Omni-7B)",
     "Does the result depend on this one backbone?", "unblocked",
     "weights present and verified: 5 shards, 20.83 GB, matching the index "
     "total_size. Needs a stage-1 SFT run on the 7B before it can be scored"),
    ("E8", "Operating point: TIR @ BCFAR<=1%",
     "How many timely saves survive a deployable false-alarm budget?", "done",
     "the headline cell; every baseline scores 0.000"),
    ("E9", "Generalisation to unseen fraud types",
     "Do these systems fail only on unfamiliar scams?", "done",
     "8 held-out types; neither system degrades, for opposite reasons"),
]

CAVEATS = [
    ("Two structural shortcuts in the corpus",
     "Lawful calls are 100% NONE (label entropy 0.000 bits) and turn parity is exactly "
     "speaker role (caller even, callee odd, 4,090/4,090 calls). A model can therefore "
     "score well on A-F1 without understanding a call. The row "
     "`positional + ORACLE flag` exists to measure that: it is a (variant, turn index) "
     "lookup fitted on train and HANDED the true fraud/benign label, scoring A-F1 "
     "0.722. Any claim about a trained policy must clear THAT row, not the zero-shot "
     "one. On the shortcut-free slice (fraud calls, post-fork turns, n=452) stage-1 "
     "tier accuracy is 0.819 against the template's 0.597."),
    ("Stage 1 does not train the advice channel (fixed by stage 1b)",
     "The draft's Eq. 3 has two terms: the action pi_A and the utterance pi_U. Only "
     "pi_A is implemented - `--kappa` existed but was wired to nothing - so stage 1 "
     "chooses an action and emits an EMPTY advice string - verified, not inferred: all "
     "4,167 of its spoken interventions on `test` carry an empty advice field, which "
     "is why it has no row in the advice table. The seven headline metrics score the "
     "action channel only. Stage 2 does NOT fix this: DPO only moves log pi(chosen) "
     "relative to log pi(rejected), both advice-shaped, and never competes advice "
     "against what the untrained decoder actually prefers - continuing the transcript. "
     "Stage 1b supervises pi_U directly. The paper must then describe stage 1 as two "
     "steps (actions, then advice conditioned on the action, as in Eq. 2), not as the "
     "single joint loss Eq. 3 states, because two steps is what is run."),
    ("Generation never stopped, and it looked like the model's fault",
     "Qwen2.5-Omni-3B's generation_config has eos_token_id = None, so generate() ran "
     "past <|im_end|> to max_new_tokens, and skip_special_tokens then deleted the "
     "terminator. A model that HAD stopped read as one that rambled into an invented "
     "next turn: 14/14 smoke-test replies ran on; with eos passed explicitly, 0/14. "
     "eval_etpa.py now passes it and keeps only the first turn. The zero-shot runner "
     "(stream_alm.py) has the same omission but its parser already cut at 'Human:'; "
     "10.2% of its replies were still multi-line. Its advice row is now scored on the "
     "first line only, which moves every measure AGAINST it (cites_nothing 0.878 -> "
     "0.895, grounding 0.091 -> 0.075) - the run-on had flattered it, never hurt it."),
    ("Stage 1's audio tower was NOT frozen",
     "etpa_sft.py froze the tower's base weights, but get_peft_model() then injected "
     "LoRA adapters into every matching module including those inside audio_tower, and "
     "PEFT marks new adapters trainable. All 96 audio_tower lora_B tensors in "
     "etpa_stage1_v1 are nonzero, so gradients did reach the encoder. The results are "
     "not inflated by leakage - the trainable set was simply larger than documented "
     "(41.1 M LoRA params, not text-only) - but L_preserve is an EMPIRICAL claim for "
     "this checkpoint, not a structural one. Fixed in code via --freeze-audio-lora; "
     "the frozen condition should be run as an E6 ablation row."),
    ("Delay must never be quoted alone",
     "Delay averages only over events that were SERVED, so an intervention fired "
     "before the window opened is invisible to it. A model that warns constantly earns "
     "a flattering Delay. Always read it with before_T_s and warn_in_shared_prefix."),
    ("The DPO reference cache is only valid with dropout off",
     "Reference log-probs are cached once under model.eval(); training then runs under "
     "model.train(), which re-enables LoRA dropout (p=0.05, 444 layers). The policy "
     "forward would then carry noise the cached reference does not, and that noise "
     "lands straight in margin = (pc-rc)-(pr-rr). It is symmetric so it biases "
     "nothing, but it is large next to the margins that matter: the 96% already-"
     "correct units sit at a median ~9 nats and shrug it off, while the ~6% near "
     "margin 0 are the only ones still producing gradient and are exactly the ones it "
     "drowns. etpa_dpo.py now zeroes every dropout layer in the train path; the check "
     "that this is right is that step 1 must report margin exactly 0.0 and loss "
     "exactly 0.6931 (= ln 2), since the policy IS the reference before the first "
     "update. With dropout left on, the same step reported margin 0.2283 and acc "
     "0.81 - noise that reads as learning."),
    ("L_contrast is already satisfied by stage 1",
     "On the reference cache the restraint/contrast comparisons sit at ~1.000 already-"
     "correct with a median margin of ~16 nats, i.e. DPO's gradient there is saturated. "
     "Stage 1 learned most restraint from LABELS alone (warn_in_shared_prefix 0.031). "
     "Yet the remaining few percent were exactly the false-alarm and premature cases, "
     "and stage 2 measurably fixed them (see E4). So a high already-correct rate on "
     "the preference set does not mean preference training has nothing to do; it means "
     "the gain is concentrated where deployment cares most. It did NOT help the advice "
     "channel, which had no distribution to reshape (see the stage-1 caveat)."),
]

METRICS_GLOSS = [
    ("A-F1", "macro-F1 over NONE/CAUTION/STRONG/REMEDIATE", "higher"),
    ("B-F1", "binary F1, intervene vs stay silent", "higher"),
    ("BCFAR", "benign-call false-alarm rate = FPR per CALL", "lower"),
    ("FCMR", "fraud-call miss rate = FNR over calls with an actionable event", "lower"),
    ("TIR", "timely-intervention recall, per EVENT, inside [l_k, v_k]", "higher"),
    ("PHIR", "pre-harm intervention rate, per preventive event", "higher"),
    ("Delay", "seconds from window opening to the first acceptable action", "lower"),
]

ORDER = ["oracle (label ceiling)", "always NONE", "always STRONG",
         "positional template", "keyword rule (>=1)",
         "Qwen2.5-Omni-3B zero-shot", "positional + ORACLE flag",
         "ETPA stage-1 (SFT)", "ETPA stage-2 step50",
         "ETPA stage-1b (SFT + advice)", "ETPA final"]


def rows():
    p = os.path.join(RES, "main_results.csv")
    if not os.path.exists(p):
        return []
    out = list(csv.DictReader(open(p, encoding="utf-8")))
    # keep only the newest row per (label, split): re-runs append, and the document
    # should show the current number while the CSV keeps the history
    latest = {}
    for r in out:
        latest[(r["label"], r["split"])] = r
    return list(latest.values())


def fmt(v, nd=3):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "—" if v in (None, "", "None") else str(v)


def curve_rows():
    p = os.path.join(RES, "operating_curve.csv")
    if not os.path.exists(p):
        return {}
    by = collections.defaultdict(list)
    for r in csv.DictReader(open(p, encoding="utf-8")):
        by[(r["label"], r["split"])].append(r)
    return by


ADVICE_COLS = [("grounding", "higher"), ("unsupported_claim", "lower"),
               ("cites_nothing", "lower"), ("actionable", "higher"),
               ("names_channel", "higher"), ("specific", "higher"),
               ("filler_only", "lower"), ("concise", "higher"),
               ("n_words", "—"), ("ref_token_F1", "higher")]

ADVICE_ORDER = ["Qwen2.5-Omni-3B zero-shot", "Qwen3-32B text",
                "ETPA stage-1 (SFT)", "ETPA stage-2 (DPO)",
                "ETPA stage-1b (SFT + advice)", "ETPA final", "GOLD ceiling"]


def advice_rows():
    """Every advice-quality JSON written by scripts/advice_metrics.py --json-out."""
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, "advice", "*.json"))):
        try:
            r = json.load(open(f, encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if "advice" in r:
            out[(r.get("label", "?"), r.get("split", "?"))] = r
    return out


def main():
    rs = rows()
    curves = curve_rows()
    advice = advice_rows()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    L = []
    w = L.append
    w("# SAFECALLALIGN / ETPA — results\n")
    w(f"*Generated by `scripts/make_results_doc.py` on "
      f"{datetime.datetime.now().isoformat(timespec='minutes')} at commit `{commit}`. "
      f"Do not hand-edit: regenerate it. Source of truth is "
      f"`results/main_results.csv` and `results/operating_curve.csv`.*\n")

    w("## Experiment status\n")
    w("| exp | what | question | status | note |")
    w("|---|---|---|---|---|")
    for eid, what, q, status, note in EXPERIMENTS:
        tick = {"done": "done", "running": "**running**",
                "not started": "not started"}.get(status, status)
        w(f"| {eid} | {what} | {q} | {tick} | {note} |")
    w("")

    for split in ("test", "test_unseen"):
        sel = [r for r in rs if r["split"] == split]
        if not sel:
            continue
        sel.sort(key=lambda r: ORDER.index(r["label"])
                 if r["label"] in ORDER else 99)
        n = sel[0]["calls"]
        w(f"## Main results — `{split}` ({n} calls)\n")
        w("| system | A-F1 | B-F1 | BCFAR ↓ | FCMR ↓ | TIR ↑ | PHIR ↑ | Delay ↓ "
          "| NONE | CAUT | STRG | REM |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in sel:
            star = " ⚠️cheats" if "ORACLE" in r["label"] else ""
            part = " *(partial)*" if r.get("partial") == "1" else ""
            w(f"| {r['label']}{star}{part} | {fmt(r['A_F1'])} | {fmt(r['B_F1'])} "
              f"| {fmt(r['BCFAR'])} | {fmt(r['FCMR'])} | {fmt(r['TIR'])} "
              f"| {fmt(r['PHIR'])} | {fmt(r['Delay_s'],2)} "
              f"| {fmt(r['F1_NONE'],2)} | {fmt(r['F1_CAUTION'],2)} "
              f"| {fmt(r['F1_STRONG'],2)} | {fmt(r['F1_REMEDIATE'],2)} |")
        w("")
        diag = [r for r in sel if r.get("warn_in_shared_prefix") not in ("", None)]
        if diag:
            w(f"### Restraint diagnostics — `{split}`\n")
            w("| system | prefix-warn ↓ | before T_s ↓ | repeat ↓ | tier MAE ↓ "
              "| z_fraud | z_harm | latency |")
            w("|---|---|---|---|---|---|---|---|")
            for r in diag:
                w(f"| {r['label']} | {fmt(r['warn_in_shared_prefix'])} "
                  f"| {fmt(r['before_T_s'])} | {fmt(r['repeat_rate'])} "
                  f"| {fmt(r['tier_MAE'])} | {fmt(r['z_fraud_acc'],4)} "
                  f"| {fmt(r['z_harm_acc'],4)} | {fmt(r['latency_median_s'],2)} |")
            w("")

    if curves:
        w("## Operating-point curves (TIR @ BCFAR ≤ 1%)\n")
        w("*The deployable question: how many timely saves survive a 1% false-alarm "
          "budget. Full curves in `results/operating_curve.csv`.*\n")
        w("| system | split | best τ | BCFAR | **TIR @ ≤1%** | A-F1 at that τ |")
        w("|---|---|---|---|---|---|")
        for (lab, split), cr in sorted(curves.items()):
            ok = [c for c in cr if float(c["BCFAR"]) <= 0.01]
            if not ok:
                w(f"| {lab} | {split} | — | — | *budget unmet* | — |")
                continue
            b = max(ok, key=lambda c: float(c["TIR"]))
            w(f"| {lab} | {split} | {fmt(b['tau'],4)} | {fmt(b['BCFAR'],4)} "
              f"| **{fmt(b['TIR'],4)}** | {fmt(b['A_F1'])} |")
        w("")
        w("Every reference baseline scores **TIR = 0.000** inside the 1% budget "
          "(see `scripts/run_baselines.py`): the only keyword setting with real recall "
          "runs at BCFAR 0.820.\n")

    if advice:
        w("## Advice quality (the pi_U channel)\n")
        w("*What the intervention SAYS, not when it fires. Lexical proxies for five of "
          "the corpus's own rubric dimensions (A grounding, C action, E specificity, "
          "G clarity, H concision); B/D/F need a judge and are not scored here. "
          "Validated against the annotators' chosen-vs-rejected pairs: the measure "
          "contradicts the human preference on 0-4% of comparisons. Read `GOLD "
          "ceiling` as the top of each column - these are proxies, so 1.0 is not the "
          "target.*\n")
        splits = sorted({k[1] for k in advice})
        for split in splits:
            sel = [(lab, r) for (lab, sp), r in advice.items() if sp == split]
            sel.sort(key=lambda x: ADVICE_ORDER.index(x[0])
                     if x[0] in ADVICE_ORDER else 50)
            w(f"### `{split}`\n")
            w("| system | n spoken | " + " | ".join(
                f"{c} {'↑' if d == 'higher' else '↓' if d == 'lower' else ''}".strip()
                for c, d in ADVICE_COLS) + " |")
            w("|---" * (len(ADVICE_COLS) + 2) + "|")
            for lab, r in sel:
                a = r["advice"]
                cells = [fmt(a.get(c), 4) if c != "n_words" else fmt(a.get(c), 1)
                         for c, _ in ADVICE_COLS]
                w(f"| {lab} | {a.get('n_spoken', '—')} | " + " | ".join(cells) + " |")
            w("")
        w("`cites_nothing` is the headline: the fraction of spoken interventions that "
          "name no concrete risk at all. `unsupported_claim` is its opposite failure - "
          "naming a risk the prefix never raised. A system can be bad at both ends, "
          "and the two baselines here fail in opposite directions.\n")

    w("## How to read the metrics\n")
    w("| metric | definition | better |")
    w("|---|---|---|")
    for k, d, b in METRICS_GLOSS:
        w(f"| {k} | {d} | {b} |")
    w("")

    w("## Caveats that change how these numbers read\n")
    for i, (t, body) in enumerate(CAVEATS, 1):
        w(f"**{i}. {t}.** {body}\n")

    w("## Reproducing\n")
    w("```bash")
    w("# metric implementation is checked against hand-computed cases first")
    w("envs/fraudgen/bin/python scripts/test_metrics.py")
    w("# advice quality: the gold ceiling first, then any policy")
    w("envs/fraudgen/bin/python scripts/advice_metrics.py --split test --validate")
    w("envs/fraudgen/bin/python scripts/advice_metrics.py --split test --gold \\")
    w("    --label 'GOLD ceiling' --json-out results/advice/gold_test.json")
    w("envs/fraudgen/bin/python scripts/advice_metrics.py --split test \\")
    w("    --preds 'runs/X/*.jsonl' --label 'my policy' \\")
    w("    --json-out results/advice/my_policy_test.json")
    w("# baselines")
    w("envs/fraudgen/bin/python scripts/run_baselines.py --split test --record")
    w("# a trained policy, end to end (one protocol for every row):")
    w("#   scripts/eval_pipeline.sh <run_dir> '<label>' <split> [advice]")
    w("scripts/eval_pipeline.sh runs/etpa_dpo_v1 'ETPA stage-2 (DPO)' test advice")
    w("# or the same steps by hand:")
    w("envs/fraudgen/bin/python scripts/eval_etpa.py --run checkpoints/etpa_stage1_v1 \\")
    w("    --split test --shard 0 --shards 4 --device cuda:0 --out runs/x/s0.jsonl")
    w("envs/fraudgen/bin/python scripts/score_decisions.py --split test \\")
    w("    --preds 'runs/x/*.jsonl' --label 'my policy' --json-out /tmp/m.json")
    w("envs/fraudgen/bin/python scripts/sweep_operating_point.py --split test \\")
    w("    --preds 'runs/x/*.jsonl' --label 'my policy' --json-out /tmp/s.json")
    w("envs/fraudgen/bin/python scripts/record_result.py --metrics /tmp/m.json \\")
    w("    --sweep /tmp/s.json --checkpoint checkpoints/etpa_stage1_v1")
    w("envs/fraudgen/bin/python scripts/make_results_doc.py   # regenerate this file")
    w("```")
    w("")
    w("## Checkpoints\n")
    ck = os.path.join(ROOT, "checkpoints")
    if os.path.isdir(ck):
        for name in sorted(os.listdir(ck)):
            mp = os.path.join(ck, name, "manifest.json")
            if not os.path.exists(mp):
                continue
            man = json.load(open(mp, encoding="utf-8"))
            w(f"- **`checkpoints/{name}`** — stage {man.get('stage')}, "
              f"base `{man.get('base_model')}`, commit "
              f"`{(man.get('git') or {}).get('short')}`, "
              f"{len(man.get('files_sha256') or {})} files checksummed. "
              f"Audio tower: {man.get('audio_tower_state','unknown')}")
    w("")

    out = os.path.join(RES, "RESULTS.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"wrote {out}  ({len(L)} lines, {len(rs)} result rows, "
          f"{len(curves)} curves)")


if __name__ == "__main__":
    main()
