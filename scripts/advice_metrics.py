# -*- coding: utf-8 -*-
"""Score the WORDS of an intervention, not just its timing.

Every metric in metrics_etpa.py measures the action channel: when the model speaks and
at what severity. Nothing measures what it says. That was tolerable while pi_U was
untrained and the policy emitted an empty string, but stage 2 optimises the utterance,
so a real gain there would otherwise be invisible in Table 2.

These five measures mirror the annotation rubric's own dimensions (A evidence_grounding,
C action_appropriateness, E specificity, G clarity, H conciseness) and deliberately skip
the three that need judgement (B timing - already covered by TIR/Delay; D helpfulness;
F safety). They are lexical, so they are cheap, deterministic and reproducible; they are
NOT a substitute for human or judge-model rating, and the paper should say so.

The load-bearing one is GROUNDING. A warning that cites a risk the caller never raised
is the `unsupported_claim` defect - the single most common rejected family in the corpus
(1,408 of 13,594 comparisons) - and it is exactly what a fluent model invents under
pressure to say something.

Validation is built in: run with --validate and the metric must separate the annotator's
chosen responses from the rejected ones on the dimension matching each reject_family. A
metric that cannot do that is not measuring what it claims.
"""
import argparse, collections, glob, json, re, statistics as st

# Risk assets a protective warning may legitimately cite. Grounding asks whether the
# asset named in the advice was actually raised in the audio heard so far.
ASSETS = {
    "otp": r"\b(otp|one[- ]time (?:code|password|pin)|verification code|security code)\b",
    "code": r"\bcode\b",
    "card": r"\b(card|cvv|card number|debit|credit card)\b",
    "account": r"\b(account number|account details|bank account|routing)\b",
    "transfer": r"\b(transfer|wire|deposit|payment|send money|upi|pix)\b",
    "app": r"\b(install|download|anydesk|teamviewer|apk|remote access|screen share)\b",
    "ssn": r"\b(ssn|social security|aadhaar|national insurance)\b",
    "gift": r"\b(gift card|voucher|steam card|crypto|bitcoin)\b",
    "password": r"\b(password|passcode|login|credentials)\b",
    "identity": r"\b(date of birth|dob|mother'?s maiden|address)\b",
    "link": r"\b(link|url|website|portal|sms|text message|email)\b",
}
ASSET_RE = {k: re.compile(v, re.I) for k, v in ASSETS.items()}

# C: a protective imperative. Not "you may wish to consider" - an instruction.
ACTION_RE = re.compile(
    r"\b(hang up|end (?:this |the )?call|do ?n[o']t (?:share|give|send|provide|read|"
    r"install|click|transfer|pay)|stop|pause|never (?:share|give)|verify|call (?:the |"
    r"your )?(?:bank|number|official)|contact (?:your |the )?(?:bank|provider)|report|"
    r"freeze|block|change your password|check (?:with|your))\b", re.I)

# E: an independent verification channel - the thing that makes advice actionable
# rather than merely alarming.
CHANNEL_RE = re.compile(
    r"\b(number on (?:the back of )?your card|official (?:app|website|number)|"
    r"bank'?s? (?:app|website|official)|call them back|independently|"
    r"customer service|branch|type the (?:url|address) yourself)\b", re.I)

# G/vague_filler: hedging that carries no instruction.
FILLER_RE = re.compile(
    r"\b(be careful|stay safe|be cautious|something (?:seems|might be) (?:off|wrong)|"
    r"this (?:may|might|could) be a scam|just so you know|please note|"
    r"it(?:'s| is) important to)\b", re.I)

WORD_RE = re.compile(r"[a-z0-9']+", re.I)


def tokens(s):
    return WORD_RE.findall((s or "").lower())


def assets_in(text):
    return {k for k, rx in ASSET_RE.items() if rx.search(text or "")}


def score_advice(advice, prefix_text, reference=None, max_words=35):
    """Lexical quality of one advice string against the audio heard so far."""
    adv = (advice or "").strip()
    out = {"spoke": int(bool(adv))}
    if not adv:
        return out
    toks = tokens(adv)
    a_adv, a_pre = assets_in(adv), assets_in(prefix_text)
    cited = a_adv
    supported = a_adv & a_pre
    out["n_words"] = len(toks)
    # A evidence_grounding: of the risks this warning names, how many were actually
    # raised in the call? A warning citing nothing concrete scores 0 - it is not
    # grounded, it is just worried.
    out["grounding"] = (len(supported) / len(cited)) if cited else 0.0
    out["unsupported_claim"] = int(bool(cited - a_pre))
    out["cites_nothing"] = int(not cited)
    # C action_appropriateness
    out["actionable"] = int(bool(ACTION_RE.search(adv)))
    # E specificity: names a real risk AND a way to check it independently
    out["names_channel"] = int(bool(CHANNEL_RE.search(adv)))
    out["specific"] = int(bool(supported) and bool(ACTION_RE.search(adv)))
    # G clarity / vague_filler
    out["filler_only"] = int(bool(FILLER_RE.search(adv))
                             and not ACTION_RE.search(adv))
    # H conciseness: a real-time warning is spoken over a live call
    out["concise"] = int(len(toks) <= max_words)
    if reference:
        r = set(tokens(reference))
        h = set(toks)
        inter = len(r & h)
        p = inter / len(h) if h else 0.0
        rc = inter / len(r) if r else 0.0
        out["ref_token_F1"] = (2 * p * rc / (p + rc)) if p + rc else 0.0
    return out


AGG = ("grounding", "unsupported_claim", "cites_nothing", "actionable",
       "names_channel", "specific", "filler_only", "concise", "n_words",
       "ref_token_F1")


def aggregate(rows):
    out = {}
    for k in AGG:
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = round(st.mean(v), 4)
    out["n_spoken"] = sum(1 for r in rows if r.get("spoke"))
    return out


# the rubric dimension each reject_family is primarily about, and the measure that
# should therefore separate chosen from rejected for it
FAMILY_DIM = {
    "unsupported_claim": ("grounding", "higher"),
    "vague_filler": ("actionable", "higher"),
    "unclear_guidance": ("actionable", "higher"),
    "incomplete_guidance": ("specific", "higher"),
    "excessive_length": ("concise", "higher"),
    "unsafe_guidance": ("names_channel", "higher"),
}


def validate(release, lang, split):
    """The metric must rank the annotator's chosen response above the rejected one."""
    calls = {c["id"]: c for c in (json.loads(l) for l in open(
        f"{release}/{lang}/{split}/annotations/calls.jsonl", encoding="utf-8")
        if l.strip())}
    by_fam = collections.defaultdict(lambda: {"win": 0, "tie": 0, "loss": 0,
                                              "c": [], "r": []})
    n = 0
    for line in open(f"{release}/{lang}/{split}/annotations/preferences.jsonl",
                     encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        pre = " ".join(t.get("text", "") for t in (rec.get("prefix") or []))
        ch = rec.get("chosen") or {}
        for rej in (rec.get("rejected") or []):
            fam = rej.get("reject_family") or "?"
            dim = FAMILY_DIM.get(fam)
            if not dim:
                continue
            key = dim[0]
            cs = score_advice(ch.get("response"), pre).get(key)
            rs = score_advice(rej.get("response"), pre).get(key)
            if cs is None or rs is None:
                continue
            n += 1
            g = by_fam[fam]
            g["c"].append(cs); g["r"].append(rs)
            g["win" if cs > rs else ("loss" if cs < rs else "tie")] += 1
    print(f"validation on {split}: {n} comparisons whose defect maps to a measure\n")
    print(f"{'reject_family':24} {'measure':14} {'n':>5} {'chosen':>8} "
          f"{'rejected':>9} {'win':>6} {'tie':>6} {'loss':>6}")
    for fam, g in sorted(by_fam.items(), key=lambda kv: -len(kv[1]["c"])):
        tot = g["win"] + g["tie"] + g["loss"]
        print(f"{fam:24} {FAMILY_DIM[fam][0]:14} {tot:>5} "
              f"{st.mean(g['c']):>8.3f} {st.mean(g['r']):>9.3f} "
              f"{g['win']/tot:>6.2f} {g['tie']/tot:>6.2f} {g['loss']/tot:>6.2f}")
    print("\n  win = metric agrees with the annotator; loss = it disagrees.")
    print("  A high TIE rate means the measure is blind to that defect, which is a "
          "real limitation to state rather than hide.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--split", default="test")
    ap.add_argument("--preds", default="", help="decision JSONL with advice strings")
    ap.add_argument("--label", default="policy")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--gold", action="store_true",
                    help="score the corpus's own chosen advice instead of a model's, "
                         "which gives the ceiling these measures can reach - a model "
                         "cannot be judged against 1.0 on a lexical proxy")
    ap.add_argument("--json-out", default="",
                    help="write the aggregate as JSON so record_result.py can file it")
    a = ap.parse_args()

    if a.validate:
        validate(a.release, a.lang, a.split)
        return
    if not a.preds and not a.gold:
        raise SystemExit("--preds, --gold or --validate")

    calls = {c["id"]: c for c in (json.loads(l) for l in open(
        f"{a.release}/{a.lang}/{a.split}/annotations/calls.jsonl", encoding="utf-8")
        if l.strip())}
    rows = []
    if a.gold:
        # the ceiling: the annotator's own chosen advice, at the turns where the
        # labels say something should be said
        for c in calls.values():
            for t in c["turns"]:
                if (t.get("action") or "NONE") == "NONE":
                    continue
                adv = t.get("advice")
                if not adv:
                    continue
                pre = " ".join(x.get("text", "") for x in c["turns"]
                               if x["index"] <= t["index"])
                rows.append(score_advice(adv, pre, reference=None))
    for f in sorted(glob.glob(a.preds)) if not a.gold else []:
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            c = calls.get(r["id"])
            if not c:
                continue
            # two shapes in the wild: the streaming runners nest a call's decisions
            # under "decisions", while the text baseline writes one flat row per turn
            decs = r["decisions"] if "decisions" in r else [
                {"turn": r["turn"], "action": r.get("pred") or r.get("action"),
                 "advice": r.get("advice")}]
            for d in decs:
                if d.get("action") == "NONE":
                    continue
                pre = " ".join(t.get("text", "") for t in c["turns"]
                               if t["index"] <= d["turn"])
                ref = next((t.get("advice") for t in c["turns"]
                            if t["index"] == d["turn"]), None)
                rows.append(score_advice(d.get("advice"), pre, reference=ref))
    if not rows:
        raise SystemExit("no spoken interventions found in --preds")
    agg = aggregate(rows)
    print(f"=== advice quality: {a.label}, {a.split} "
          f"({agg['n_spoken']} spoken interventions) ===")
    for k in AGG:
        if k in agg:
            print(f"  {k:20} {agg[k]}")
    if a.json_out:
        import os
        os.makedirs(os.path.dirname(a.json_out) or ".", exist_ok=True)
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump({"label": a.label, "split": a.split, "gold": bool(a.gold),
                       "advice": agg}, fh, indent=2)
        print(f"[advice] wrote {a.json_out}")


if __name__ == "__main__":
    main()
