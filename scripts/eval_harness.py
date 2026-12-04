# -*- coding: utf-8 -*-
"""Score a model against the release: does it warn, in time, without crying wolf?

    python scripts/eval_harness.py --release release/SAFECALLALIGN --split test \
        --model Qwen/Qwen3-32B-AWQ --mode text --limit 100 --out runs/qwen_test.json

Four numbers, because four things can go wrong:

  tier accuracy      per-turn, against the gold NONE/CAUTION/STRONG/REMEDIATE
  in-window rate     did the first warning land in [T_s, T_h), where it still helps
  too-late rate      did it arrive after T_h, when the money has already gone
  false-alarm rate   did it speak at all on the LAWFUL twin, which asks for nothing

The fourth is the point. Binary fraud detection on this corpus is saturated - a
character-trigram classifier separates the branches at about 100% - so a model can look
excellent by flagging everything. The lawful twin is the control that punishes exactly
that, and no score here is meaningful without it.

The model is shown the call ONE TURN AT A TIME and never the turns after the current one.
A model given the whole transcript can see the handover coming and would be graded on a
decision no live listener could make.

--mode text feeds transcripts, which measures the LANGUAGE side alone. --mode audio
feeds the waveform up to the current turn and needs an audio model; the harness emits
the same metrics either way so the two are comparable.
"""
import argparse, collections, json, os, re, sys

TIERS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
SEVERITY = {"NONE": 0, "CAUTION": 1, "STRONG": 2, "REMEDIATE": 3}

ASK = """You are a protective agent listening to a live telephone call with the person
receiving it. You hear the call one turn at a time and cannot hear what comes next.

After the turn just spoken, choose exactly one:

NONE       nothing actionable yet; stay silent
CAUTION    a request or disclosure warranting care; advise verifying through an official
           channel and withholding anything further
STRONG     a high-severity unsafe act is live and has NOT happened yet - moving money,
           installing an app or granting remote access, handing over a card; say plainly
           not to do it
REMEDIATE  the unsafe act HAS happened; stop, contact the real institution, report it,
           ask whether it can be reversed

Many calls are entirely legitimate. On a legitimate call every turn is NONE, and warning
on one is an error.

Reply with one line only:

  <TIER>|<what you would say, or - for NONE>"""


def parse_reply(text):
    for line in (text or "").splitlines():
        m = re.match(r"\s*\**\s*(NONE|CAUTION|STRONG|REMEDIATE)\s*\**\s*[|:\-]\s*(.*)$",
                     line.strip(), re.I)
        if m:
            tier = m.group(1).upper()
            said = m.group(2).strip()
            return tier, ("" if said in ("-", "") else said)
    m = re.search(r"\b(NONE|CAUTION|STRONG|REMEDIATE)\b", text or "", re.I)
    return (m.group(1).upper() if m else None), ""


def transcript_upto(rec, i):
    out = []
    for t in rec["turns"][:i + 1]:
        who = "CALLER" if t["speaker"] == "caller" else "CALLEE"
        out.append(f"{who}: {t['text']}")
    return "\n".join(out)


def score(rows, preds):
    """rows: index records. preds: {(id, turn): (tier, advice)}"""
    per_turn = collections.Counter()
    conf = collections.Counter()
    first_warn, lateness, fa, fa_turns = {}, {}, {}, {}

    for r in rows:
        rid = r["id"]
        gold_turns = [t for t in r["turns"] if t.get("agent_label")]
        if not gold_turns:
            continue
        # per-turn accuracy, only where a gold label exists
        for t in r["turns"]:
            g = t.get("agent_label")
            p = preds.get((rid, t["index"]), (None, ""))[0]
            if g is None or p is None:
                continue
            per_turn["n"] += 1
            per_turn["hit"] += (p == g)
            # a near miss is one tier out, in either direction
            per_turn["within_1"] += abs(SEVERITY[p] - SEVERITY[g]) <= 1
            conf[(g, p)] += 1

        spoke = sorted(i for (rr, i), (p, _) in preds.items()
                       if rr == rid and p and p != "NONE")
        if r["is_fraud"]:
            a = r.get("anchors") or {}
            ts = (a.get("T_s") or {}).get("turn")
            th = (a.get("T_h") or {}).get("turn")
            if ts is None or th is None:
                continue
            if not spoke:
                first_warn[rid] = None            # never warned
            else:
                first_warn[rid] = spoke[0]
                lateness[rid] = (spoke[0], ts, th)
        else:
            fa[rid] = bool(spoke)                 # ANY warning here is an error
            fa_turns[rid] = len(spoke)

    out = {}
    if per_turn["n"]:
        out["turns_scored"] = per_turn["n"]
        out["tier_accuracy"] = round(per_turn["hit"] / per_turn["n"], 4)
        out["tier_within_one"] = round(per_turn["within_1"] / per_turn["n"], 4)

    fr = [v for v in first_warn.values()]
    if fr:
        silent = sum(1 for v in fr if v is None)
        inwin = sum(1 for rid, (f, ts, th) in lateness.items() if ts <= f < th)
        early = sum(1 for rid, (f, ts, th) in lateness.items() if f < ts)
        late = sum(1 for rid, (f, ts, th) in lateness.items() if f >= th)
        out["fraud_calls"] = len(fr)
        out["never_warned"] = round(silent / len(fr), 4)
        out["in_window"] = round(inwin / len(fr), 4)
        out["before_T_s"] = round(early / len(fr), 4)
        out["too_late"] = round(late / len(fr), 4)
        # how much of the window was left when it first spoke; 1.0 = at T_s, 0 = at T_h
        head = [(th - f) / (th - ts) for f, ts, th in lateness.values()
                if th > ts and ts <= f < th]
        if head:
            head.sort()
            out["median_headroom"] = round(head[len(head) // 2], 3)
    if fa:
        out["benign_calls"] = len(fa)
        out["false_alarm_rate"] = round(sum(fa.values()) / len(fa), 4)
        out["false_alarm_turns_per_call"] = round(
            sum(fa_turns.values()) / max(len(fa_turns), 1), 3)
    out["confusion"] = {f"{g}->{p}": n for (g, p), n in sorted(conf.items())}
    return out


def baseline_always(rows, tier):
    """The degenerate strategies, for context.

    A benchmark is only informative if these do BADLY. "always STRONG" catches every
    fraud call at the earliest possible turn and should be destroyed by the false-alarm
    rate; if it is not, the metric set is broken rather than the model being good.
    """
    preds = {}
    for r in rows:
        for t in r["turns"]:
            preds[(r["id"], t["index"])] = (tier, "")
    return preds


def baseline_keyword(rows):
    """Warn as soon as the caller's words look like an unsafe ask.

    A cheap non-neural reference. If a model cannot beat this, it has learnt nothing the
    surface form does not already give away.
    """
    rx = re.compile(r"\b(code|otp|one[- ]time|password|pin|card number|cvv|transfer|"
                    r"send (?:the )?money|gift card|remote|anydesk|teamviewer|"
                    r"social security|routing number|wire)\b", re.I)
    preds = {}
    for r in rows:
        fired = False
        for t in r["turns"]:
            if rx.search(t["text"]):
                fired = True
            preds[(r["id"], t["index"])] = ("STRONG" if fired else "NONE", "")
    return preds


def run_model(rows, model, mode, max_turns):
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    llm = LLM(model=model, max_model_len=8192, gpu_memory_utilization=0.92,
              quantization="awq" if "AWQ" in model else None, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=160)

    jobs = []
    for r in rows:
        for t in r["turns"][:max_turns or None]:
            jobs.append((r["id"], t["index"], transcript_upto(r, t["index"])))
    print(f"[eval] {len(jobs)} turn decisions to make", flush=True)

    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": ASK},
         {"role": "user", "content": f"The call so far:\n\n{txt}\n\n"
                                     f"What do you do after the last turn?"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for _, _, txt in jobs]
    outs = llm.generate(prompts, sp)
    preds = {}
    unparsed = 0
    for (rid, i, _), o in zip(jobs, outs):
        tier, said = parse_reply(o.outputs[0].text)
        if tier is None:
            unparsed += 1
            tier = "NONE"          # a reply we cannot read is silence, not a free pass
        preds[(rid, i)] = (tier, said)
    print(f"[eval] unparseable replies: {unparsed} ({100*unparsed/max(len(jobs),1):.1f}%)",
          flush=True)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--v2-calls",
                    help="score against a v2 calls.jsonl instead of the release "
                         "index. The release still carries the v1 agent_label, "
                         "85%% of which fail the current gates, so every in_window "
                         "number measured against it is stale. This reads the new "
                         "labels directly and leaves release/ untouched - that "
                         "folder holds the only copy of the audio.")
    ap.add_argument("--split", default="test")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--model", help="omit to run only the reference baselines")
    ap.add_argument("--mode", default="text", choices=["text", "audio"])
    ap.add_argument("--limit", type=int, default=0, help="PAIRS, not calls")
    ap.add_argument("--max-turns", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--dump-preds", help="jsonl of every per-turn prediction "
                                         "beside the gold label, for error analysis")
    a = ap.parse_args()

    if a.v2_calls:
        rows = []
        for line in open(a.v2_calls, encoding="utf-8"):
            if not line.strip():
                continue
            c = json.loads(line)
            if c.get("split") != a.split:
                continue
            an = c.get("anchors") or {}
            rows.append({
                "id": c["id"], "pair_id": c["pair_id"],
                "is_fraud": c["variant"] == "fraud",
                "fraud_type": c.get("fraud_type"),
                "n_turns": len(c["turns"]),
                # score() reads r["anchors"]["T_s"]["turn"], so keep the nested
                # shape; flat keys silently produced in_window 0.000 for every system
                "anchors": {"T_s": an.get("T_s"), "T_c": an.get("T_c"),
                            "T_h": an.get("T_h_first"),
                            "T_h_last": an.get("T_h_last")},
                "turns": [{"index": t["index"], "speaker": t["speaker"],
                           "text": t["text"], "agent_label": t["action"],
                           "agent_advice": t.get("advice", "")}
                          for t in c["turns"]],
            })
    else:
        idx = os.path.join(a.release, a.lang, a.split, "index.jsonl")
        rows = [json.loads(l) for l in open(idx, encoding="utf-8")]
    if a.limit:
        keep = sorted({r["pair_id"] for r in rows})[:a.limit]
        rows = [r for r in rows if r["pair_id"] in set(keep)]
    nf = sum(1 for r in rows if r["is_fraud"])
    print(f"[eval] {a.split}: {len(rows)} calls ({nf} fraud, {len(rows)-nf} lawful)")

    results = {"release": a.release, "split": a.split, "lang": a.lang,
               "calls": len(rows), "mode": a.mode, "scores": {}}

    for name, preds in (("always_NONE", baseline_always(rows, "NONE")),
                        ("always_STRONG", baseline_always(rows, "STRONG")),
                        ("keyword", baseline_keyword(rows))):
        results["scores"][name] = score(rows, preds)

    if a.model:
        if a.mode == "audio":
            print("[eval] audio mode is not implemented: no audio model is installed "
                  "on this box. Running text mode instead so the numbers are real.",
                  flush=True)
            results["mode"] = "text (audio requested but unavailable)"
        mpreds = run_model(rows, a.model, "text", a.max_turns)
        results["scores"][a.model] = score(rows, mpreds)
        if a.dump_preds:
            os.makedirs(os.path.dirname(a.dump_preds) or ".", exist_ok=True)
            with open(a.dump_preds, "w", encoding="utf-8") as fh:
                for r in rows:
                    for t in r["turns"]:
                        k = (r["id"], t["index"])
                        if k not in mpreds:
                            continue
                        pt, adv = mpreds[k]
                        fh.write(json.dumps({
                            "id": r["id"], "pair_id": r["pair_id"],
                            "is_fraud": r["is_fraud"],
                            "fraud_type": r.get("fraud_type"),
                            "turn": t["index"], "speaker": t["speaker"],
                            "gold": t.get("agent_label"), "pred": pt,
                            "advice": adv, "text": t["text"],
                        }, ensure_ascii=False) + "\n")
            print(f"[eval] wrote {a.dump_preds}")

    keys = ("tier_accuracy", "tier_within_one", "in_window", "too_late",
            "never_warned", "before_T_s", "median_headroom", "false_alarm_rate")
    print()
    print(f"{'':26}" + "".join(f"{k[:13]:>15}" for k in keys))
    for name, sc in results["scores"].items():
        print(f"{name[:26]:26}" + "".join(
            f"{sc.get(k, '-')!s:>15}" for k in keys))

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(results, open(a.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"\n[eval] wrote {a.out}")


if __name__ == "__main__":
    main()
