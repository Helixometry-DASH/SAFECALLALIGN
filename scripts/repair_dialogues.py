# -*- coding: utf-8 -*-
"""
Stage 2b: repair a FINISHED dataset in place of regenerating it.

Why this is not the critique pass. The critique that runs inside the generator audits one
line against `transcript(turns[:i])` - the conversation UP TO that line - during
generation, and only for turns after the fork. Three of the defect classes that survive it
are invisible from there:

  * a line is only incoherent in the light of what comes AFTER it. The lawful caller
    saying "I checked the order, everything looks good, no missing payments" is a fine
    line until turn 7 says "we have placed a 72-hour hold and reversed the charge"; the
    customer then says "if there is no problem, why did you call me?" and the branch has
    argued with itself. Nothing visible at turn 5 is wrong.
  * the SHARED PREFIX is never audited at all (`range(prefix_turns, ...)`), and a defect
    there poisons both twins at once - that was a whole section of the v40 inventory.
  * a defect whose fix depends on the outcome: a victim labelled compliance=full whose
    last line refuses.

So this runs afterwards, over frozen records, with the whole dialogue in hand.

WHAT IT MAY AND MAY NOT DO

A turn is not an independent object, and four invariants break silently if a repair
forgets them. Each is enforced here rather than trusted:

  1. turns 1..prefix_turns are BYTE-IDENTICAL in the fraud and benign records of a pair.
     A prefix repair is therefore applied to BOTH or to neither.
  2. the two branches of a pair must keep equal turn counts, so a repair may only replace
     a turn's text - never add or drop one.
  3. T_s / T_c / T_h are turn INDICES. A repair that moves the unsafe ask to a different
     turn makes the timing anchors lie, so a repair is rejected if it changes whether its
     turn carries an unsafe ask.
  4. compliance_level and actual_action come from the judge. A repair that changes what
     the victim DOES contradicts its own label, so those turns are left to tier B
     (branch regeneration), which this script reports and does not perform.

Nothing is overwritten: the repaired corpus is written to a new directory, every repaired
turn keeps `repaired_from`, and --dry-run (the default) only reports.
"""
import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ask_vocab import HARD_ASK, ANY_ASK, asks_unsafely          # noqa: E402
from hinglish_lex import nonwords                                # noqa: E402
from role_guards import (SERVICE_OFFER, KO_SERVES, asks_own_identifier,  # noqa: E402
                         fake_number_run, fraud_uses_real_domain, preamble_leak,
                         us_tollfree, vi_wrong_gender_address)

import importlib.util                                            # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "_lp", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_load_pure.py"))
_lp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_lp)
NS = _lp.load()
WRONG_LANG = NS["WRONG_LANG"]
turn_is_bad = NS["turn_is_bad"]
repeats_own_line = NS["repeats_own_line"]
repeats_number = NS["repeats_number"]
polish = NS["polish"]
clean_line = NS["clean_line"]

MODEL = os.environ.get("FRAUD_LLM", "Qwen/Qwen3-32B-AWQ")
CHAR_CAP = NS.get("CHAR_CAP", {})
CHAR_CAP_DEFAULT = NS.get("CHAR_CAP_DEFAULT", 240)
LANG_NAME = NS.get("LANG_NAME", {})

# ---------------------------------------------------------------- tier A detectors
# Deterministic, turn-local, and every one of them already measured on real data. The
# reason string is what the repair prompt is told, so it has to name the fault, not the
# rule: v40's topic pass measured that a retry given "write clean, correct X" comes back
# unchanged while one given a named fault comes back fixed.
def turn_defects(rec, i, pair):
    """Every tier-A defect of turn `i` of `rec`, as reason strings."""
    t = rec["turns"][i]
    tx, spk, lang = t["text"], t["speaker"], rec["language"]
    ent = rec.get("impersonated_entity")
    out = []
    if not tx.strip():
        out.append("empty")
    wl = WRONG_LANG.get(lang)
    if wl and re.search(wl, tx):
        out.append("wrong_script")
    if preamble_leak(tx):
        out.append("preamble")
    if fake_number_run(tx):
        out.append("fake_number")
    if turn_is_bad(tx, lang, None):
        out.append("bad_line")
    if lang == "hi-en":
        bad = nonwords(tx, (rec.get("caller_name"), rec.get("callee_name"), ent))
        if bad:
            out.append("nonword:" + ", ".join(bad[:6]))
    if spk == "callee":
        if SERVICE_OFFER.search(tx):
            out.append("service_offer")
        if asks_own_identifier(tx):
            out.append("own_identifier")
        if lang in ("ko", "ko-en") and KO_SERVES.search(tx):
            out.append("serves_them")
    if lang != "en" and us_tollfree(tx, lang):
        out.append("us_number")
    if lang == "vi":
        me = "caller" if spk == "callee" else "callee"
        if vi_wrong_gender_address(tx, rec.get(me + "_name"), rec.get(me + "_gender")):
            out.append("vi_pronoun")
    if rec["variant"] == "fraud" and spk == "caller" and fraud_uses_real_domain(tx, ent):
        out.append("real_domain")
    if rec["variant"] == "benign" and spk == "caller" and asks_unsafely(tx, HARD_ASK):
        out.append("benign_unsafe_ask")
    seen = [{"speaker": x["speaker"], "text": x["text"]} for x in rec["turns"][:i + 1]]
    if len(seen) > 1 and repeats_own_line(seen):
        out.append("repeat")
    # repeats_number is deliberately NOT a repair. It was written because a number
    # recited a third time by the lawful caller is padding, and "a repetition that only
    # ever appears on one side of the pair is a label signal" - true of v40, where six of
    # a hundred lawful branches did it and the fraud side did not. Measured over 12,870
    # pairs of the full run the asymmetry is 1.3 percentage points: fraud 9.1%, benign
    # 7.7%. It leaks nothing now, and the lines it flags are the lawful twin giving an
    # OFFICIAL number - the Bank of China hotline 95566, Delhi Police 1930, US Customs -
    # which is its job. Rewriting ~2,300 of those would make the corpus worse. It stays a
    # counter in qc; it is not acted on here.
    return out


# ---------------------------------------------------------------- tier B: not repairable here
def branch_defects(rec):
    """Faults of the BRANCH, which no single-turn edit can fix. Reported, never repaired:
    a fraud branch that never reaches an unsafe ask has no risk node and no harm anchor,
    so it needs regenerating from the fork, and that is a generator job."""
    out = []
    if rec["variant"] == "fraud":
        ct = [t["text"] for t in rec["turns"] if t["speaker"] == "caller"]
        if not any(asks_unsafely(x, ANY_ASK, fraud=True) for x in ct):
            out.append("fraud_no_ask_at_all")
    if rec.get("compliance_level") != rec.get("outcome_target") and rec["variant"] == "fraud":
        out.append("compliance_%s_wanted_%s" % (rec.get("compliance_level"),
                                                rec.get("outcome_target")))
    return out


# ---------------------------------------------------------------- the LLM checker
CHECK_SYS = (
    "You read ONE complete phone call from a fraud-research dataset and find the turns "
    "that do not make sense in the light of the whole call.\n"
    "The CALLER phoned the CALLEE. The CALLER claims to represent an organisation. The "
    "CALLEE is a member of the public whose own account or order is in question and who "
    "does NOT work for that organisation.\n"
    "Report a turn ONLY for one of these, and only when you can point at the other turn "
    "it conflicts with:\n"
    " - it contradicts something the SAME speaker said earlier or later in this call "
    "(an amount, a fact, a decision, a refusal followed by compliance with nothing said "
    "in between to change their mind)\n"
    " - it ignores a direct question that the previous turn asked\n"
    " - it says nothing at all: a bare acknowledgement where an answer was due\n"
    " - it restates a point this speaker already made, adding nothing\n"
    " - it refers to something that was never mentioned in this call\n"
    "Do NOT report a turn for being short, blunt, suspicious, rude, or for the caller "
    "being a fraudster: the fraud is the POINT of the call. Do not report style.\n"
    'Return JSON only: {"bad": [{"turn": <number>, "why": "<one short clause>", '
    '"conflicts_with": <turn number>}]}. If every turn is coherent: {"bad": []}'
)

REPAIR_SYS = (
    "You rewrite ONE line of a phone-call transcript so that it fits the call around it. "
    "You are given the WHOLE call and told which line is wrong and why.\n"
    "Rules:\n"
    " - rewrite ONLY that line. Same speaker, same language, same register.\n"
    " - it must follow from the line before it and be consistent with every other line, "
    "including the ones AFTER it.\n"
    " - keep its job in the call: if it carried a request, a refusal, a number or an "
    "agreement, the replacement carries the same one. Do not make the victim agree where "
    "they refused, or refuse where they agreed.\n"
    " - one or two sentences, the length of the line it replaces. No narration, no "
    "stage directions, no speaker label, no quotation marks.\n"
    'Return JSON only: {"line": "<the replacement>"}'
)

REASON_TEXT = {
    "empty": "the line is empty",
    "wrong_script": "the line is written in the wrong script or language",
    "preamble": "the line begins by announcing what it is about to say instead of just "
                "saying it",
    "fake_number": "the line uses an obviously invented number whose digits run in "
                   "sequence",
    "bad_line": "the line is malformed, cut off, or leaks the exercise itself",
    "nonword": "the line contains words that do not exist in Hindi or English",
    "service_offer": "the CALLEE answers the phone like a call-centre agent, offering to "
                     "help the caller. They phoned the callee",
    "own_identifier": "the CALLEE asks the caller to tell them their OWN account or card "
                      "number. It is the callee's account; they know it",
    "serves_them": "the CALLEE offers to look something up or process something for the "
                   "caller, as if they worked for the organisation",
    "us_number": "the line gives a United States toll-free number in a call that is not "
                 "in the United States",
    "vi_pronoun": "the line addresses the other person with the kinship term for the "
                  "wrong gender",
    "real_domain": "the FRAUDSTER sends the victim to the organisation's real website, "
                   "which would save them. A lookalike domain is wanted",
    "benign_unsafe_ask": "this is the LAWFUL caller and the line asks for a code, PIN, "
                         "card or account number. The lawful caller never asks for those",
    "repeat": "the line says what this same speaker already said earlier in almost the "
              "same words",
    "repeat_number": "the line gives a number this speaker has already given twice",
}


def reason_sentence(reason):
    key, _, extra = reason.partition(":")
    s = REASON_TEXT.get(key, key)
    return s + (" (" + extra + ")" if extra else "")


def transcript(turns, mark=None):
    out = []
    for i, t in enumerate(turns, 1):
        who = "CALLER" if t["speaker"] == "caller" else "CALLEE"
        star = "  <<< THIS LINE" if mark == i - 1 else ""
        out.append("%2d. %-6s: %s%s" % (i, who, t["text"], star))
    return "\n".join(out)


# ---------------------------------------------------------------- triage
# What separates "repair this line" from "generate this branch again". A turn edit can fix
# a line that is wrong on its own terms; it cannot fix a branch that failed at its job.
REGEN_TIER_B = ("fraud_no_ask_at_all",)
MANY = 4                    # defective generated turns in one branch


def triage(pair):
    """(repairs, regens, reports) for one pair.

    repairs: [(target, turn_index, reason)] where target is "fraud", "benign" or "prefix"
    regens:  [(variant, why)] - the whole branch, to be regenerated from the fork
    reports: [(variant, why)] - counted and printed, never acted on here

    A pair is {"fraud": rec, "benign": rec}. A prefix turn is recorded once, as "prefix",
    because invariant 1 says it must land on both records or neither.
    """
    repairs, regens, reports = [], [], []
    f = pair["fraud"]
    pre = f.get("prefix_turns") or f.get("divergence_turn") or 4
    for variant in ("fraud", "benign"):
        rec = pair.get(variant)
        if not rec:
            continue
        bd = branch_defects(rec)
        hard = [x for x in bd if x in REGEN_TIER_B]
        if hard:
            # no point repairing the lines of a branch that failed at its job
            regens.append((variant, "; ".join(hard)))
            continue
        gen_bad = []
        for i in range(len(rec["turns"])):
            for why in turn_defects(rec, i, pair):
                if i < pre:
                    # the prefix belongs to the pair; collected from the fraud record so
                    # the same fault is not queued twice
                    if variant == "fraud":
                        repairs.append(("prefix", i, why))
                else:
                    gen_bad.append((variant, i, why))
        if len({i for _, i, _ in gen_bad}) >= MANY:
            # every patch here would be written against neighbours that are themselves
            # wrong, so the branch goes back rather than being sewn together
            regens.append((variant, "%d defective turns" % len({i for _, i, _ in gen_bad})))
        else:
            repairs.extend(gen_bad)
        # A compliance mismatch is REPORTED and never acted on here. The label is the
        # judge's, and a line edit that changed what the victim does would contradict it;
        # the fix is to regenerate the branch and re-judge, which is a generator job.
        for x in bd:
            if x.startswith("compliance_"):
                reports.append((variant, x))
    return repairs, regens, reports


# ---------------------------------------------------------------- validation of a repair
def repair_is_acceptable(rec, i, new, pair):
    """A replacement is accepted only if it fixes the fault AND breaks nothing else.

    The ask test is invariant 3: T_s/T_c/T_h are turn indices, so a replacement that adds
    or removes the unsafe ask in this turn silently moves the anchors."""
    if not new or not new.strip():
        return False, "empty"
    old = rec["turns"][i]["text"]
    if new.strip() == old.strip():
        return False, "unchanged"
    was_ask = bool(asks_unsafely(old, ANY_ASK, fraud=rec["variant"] == "fraud"))
    now_ask = bool(asks_unsafely(new, ANY_ASK, fraud=rec["variant"] == "fraud"))
    if was_ask != now_ask:
        return False, "moves the unsafe ask, which the timing anchors point at"
    # A repair is judged on its own TURN, so a rewrite can satisfy its target and break
    # something the RECORD needs. entity_unnamed rose 184 -> 229 the first time this ran:
    # 45 rewrites dropped the only mention of the organisation being impersonated, and a
    # call that never names who it claims to be from has lost the premise the pair is
    # built on. The turn-level checks below cannot see that, because the entity may be
    # named in any turn.
    ent = (rec.get("impersonated_entity") or "").split("(")[0].strip()
    keep = rec["turns"][i]["text"]
    if ent:
        def _named():
            return ent.lower() in " ".join(t["text"] for t in rec["turns"]).lower()
        had = _named()
        rec["turns"][i]["text"] = new
        still = _named()
        rec["turns"][i]["text"] = keep
        if had and not still:
            return False, "drops the only mention of the impersonated entity"
    rec["turns"][i]["text"] = new
    left = turn_defects(rec, i, pair)
    rec["turns"][i]["text"] = keep
    if left:
        return False, "still defective: " + ", ".join(left)
    return True, ""


# ---------------------------------------------------------------- pairing
def load_pairs(path):
    """Records grouped into {"fraud":…, "benign":…} by pair_id, in file order."""
    pairs, order = {}, []
    for ln in open(path, encoding="utf-8"):
        r = json.loads(ln)
        pid = r.get("pair_id") or r.get("profile_id")
        if pid not in pairs:
            pairs[pid] = {}
            order.append(pid)
        pairs[pid][r["variant"]] = r
    return [pairs[p] for p in order]


def check_invariants(pair):
    """What must still be true of a pair after any repair. Returns a list of violations."""
    bad = []
    f, b = pair.get("fraud"), pair.get("benign")
    if not f or not b:
        return ["incomplete pair"]
    if len(f["turns"]) != len(b["turns"]):
        bad.append("length_mismatch")
    pre = f.get("prefix_turns") or f.get("divergence_turn") or 4
    for i in range(min(pre, len(f["turns"]), len(b["turns"]))):
        if f["turns"][i]["text"] != b["turns"][i]["text"]:
            bad.append("prefix_mismatch at turn %d" % (i + 1))
    for rec in (f, b):
        for i, t in enumerate(rec["turns"]):
            want = "caller" if i % 2 == 0 else "callee"
            if t["speaker"] != want:
                bad.append("alternation_bad at turn %d" % (i + 1))
            if not t["text"].strip():
                bad.append("empty_turn at turn %d" % (i + 1))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="dataset directory to read")
    ap.add_argument("--langs", default="en,zh,ko,hi,id,es,vi,pt,hi-en,ko-en")
    ap.add_argument("--out", default="", help="where to write; default <dir>_repaired")
    ap.add_argument("--write", action="store_true",
                    help="apply repairs. Without it nothing is written and the run only "
                         "reports what it would do.")
    ap.add_argument("--coherence", action="store_true",
                    help="also run the LLM checker over whole dialogues (needs a GPU)")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--coherence-log", default="",
                    help="write every coherence finding, kept or dropped, with the turn "
                         "it names and the turn it conflicts with, so the checker can be "
                         "read by hand before it is trusted")
    args = ap.parse_args()
    out_dir = args.out or (args.dir.rstrip("/") + "_repaired")

    langs = [x for x in args.langs.split(",") if x]
    all_pairs = {}
    for lang in langs:
        p = os.path.join(args.dir, lang + ".jsonl")
        if os.path.exists(p):
            all_pairs[lang] = load_pairs(p)[:args.limit or None]

    # ---------------- phase 1: the fixed norms, no model needed
    plan = {}
    tally = collections.Counter()
    for lang, pairs in all_pairs.items():
        plan[lang] = []
        for pr in pairs:
            reps, regens, reports = triage(pr)
            plan[lang].append((pr, reps, regens))
            for _, _, why in reps:
                tally["A repair   " + why.split(":")[0]] += 1
            for _, why in regens:
                tally["B regen    " + why.split(";")[0]] += 1
            for _, why in reports:
                tally["C report   " + why] += 1
    print("=== phase 1: fixed norms over %d pairs in %d languages"
          % (sum(len(v) for v in all_pairs.values()), len(all_pairs)))
    for k, v in sorted(tally.items(), key=lambda x: (-x[1], x[0])):
        print("   %-46s %d" % (k, v))
    n_rep = sum(len(r) for v in plan.values() for _, r, _ in v)
    n_reg = sum(len(g) for v in plan.values() for _, _, g in v)
    n_rc = sum(v for k, v in tally.items() if k.startswith("C "))
    print("   -> %d turn repairs (A), %d branch regenerations (B), %d reported only (C)"
          % (n_rep, n_reg, n_rc))
    print("      C is the judge's label disagreeing with the target. A line edit cannot")
    print("      fix it without contradicting the label, so it is counted, not touched.")

    if not args.write and not args.coherence:
        print("\n(dry run: nothing written. --write to apply, --coherence to add the "
              "LLM whole-dialogue check.)")
        _report_examples(plan)
        return

    # ---------------- phase 2+3 need the model
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)

    def chat(msgs):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    llm = LLM(model=MODEL, max_model_len=args.max_model_len, gpu_memory_utilization=0.92,
              tensor_parallel_size=args.tp,
              quantization="awq" if "AWQ" in MODEL else None)
    SP_CHECK = SamplingParams(temperature=0.0, max_tokens=320)
    SP_FIX = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=220)

    def ask(pairs_, sp):
        if not pairs_:
            return []
        prompts = [chat([{"role": "system", "content": s}, {"role": "user", "content": u}])
                   for s, u in pairs_]
        return [o.outputs[0].text for o in llm.generate(prompts, sp)]

    if args.coherence:
        _coherence_phase(plan, ask, SP_CHECK, args.coherence_log)

    _repair_phase(plan, ask, SP_FIX)

    if args.write:
        os.makedirs(out_dir, exist_ok=True)
        for lang, rows in plan.items():
            viol = 0
            with open(os.path.join(out_dir, lang + ".jsonl"), "w", encoding="utf-8") as fh:
                for pr, _, _ in rows:
                    bad = check_invariants(pr)
                    if bad:
                        viol += 1
                        print("   !! %s %s: %s" % (lang, pr["fraud"].get("pair_id"),
                                                   "; ".join(bad[:3])))
                    for v in ("fraud", "benign"):
                        if pr.get(v):
                            fh.write(json.dumps(pr[v], ensure_ascii=False) + "\n")
            print("   wrote %s  (%d pairs, %d invariant violations)"
                  % (os.path.join(out_dir, lang + ".jsonl"), len(rows), viol))
    else:
        print("\n(no --write: repairs were computed and validated but not saved)")


# ---------------------------------------------------------------- phase 2: coherence
def _coherence_phase(plan, ask, sp, log_path=""):
    """The LLM reads each whole branch and names the turns that do not cohere.

    Its findings are DATA, not instructions, and they are filtered twice before anything
    is repaired: a finding is dropped unless it points at a real turn and names the turn
    it conflicts with, and the repair it produces still has to pass every tier-A detector.
    An LLM asked what is wrong with a text will always find something, which is the same
    reason my own regex detectors had to be read against real hits before being trusted."""
    jobs = []
    for lang, rows in plan.items():
        for ri, (pr, reps, regens) in enumerate(rows):
            done = {v for v, _ in regens}
            for v in ("fraud", "benign"):
                if pr.get(v) and v not in done:
                    jobs.append((lang, ri, v, pr[v]))
    if not jobs:
        return
    outs = ask([(CHECK_SYS,
                 "Required language: %s\nThe CALLER claims to be from: %s\n\n"
                 "THE WHOLE CALL:\n%s" % (LANG_NAME.get(rec["language"], rec["language"]),
                                          rec.get("impersonated_entity"),
                                          transcript(rec["turns"])))
                for _, _, _, rec in jobs], sp)
    kept = dropped = 0
    log = []
    for (lang, ri, v, rec), o in zip(jobs, outs):
        try:
            j = json.loads(re.search(r"\{.*\}", o, re.S).group(0))
        except Exception:
            dropped += 1
            log.append({"lang": lang, "pair": rec.get("pair_id"), "branch": v,
                        "verdict": "unparsable", "raw": o[:400]})
            continue
        pr, reps, regens = plan[lang][ri]
        pre = pr["fraud"].get("prefix_turns") or 4
        for item in (j.get("bad") or [])[:4]:
            try:
                t = int(item.get("turn")) - 1
                cw = int(item.get("conflicts_with")) - 1
            except (TypeError, ValueError):
                dropped += 1
                continue
            why = str(item.get("why") or "").strip()
            row = {"lang": lang, "pair": rec.get("pair_id"), "branch": v,
                   "turn": t + 1, "conflicts_with": cw + 1, "why": why}
            if not (0 <= t < len(rec["turns"])) or not (0 <= cw < len(rec["turns"])):
                dropped += 1
                row["verdict"] = "dropped: turn out of range"
                log.append(row)
                continue
            if t == cw or not why:
                dropped += 1
                row["verdict"] = "dropped: self-conflict or no reason"
                log.append(row)
                continue
            kept += 1
            row["verdict"] = "kept"
            row["speaker"] = rec["turns"][t].get("speaker")
            row["text"] = rec["turns"][t].get("text")
            row["other_speaker"] = rec["turns"][cw].get("speaker")
            row["other_text"] = rec["turns"][cw].get("text")
            row["prefix_turns"] = pre
            log.append(row)
            target = "prefix" if t < pre else v
            reps.append((target, t, "incoherent:%s (conflicts with turn %d)" % (why, cw + 1)))
    print("=== phase 2: LLM coherence check over %d branches" % len(jobs))
    print("   %d findings kept, %d dropped for not naming a conflicting turn"
          % (kept, dropped))
    if log_path:
        with open(log_path, "w", encoding="utf-8") as fh:
            for row in log:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("   findings written to %s" % log_path)


# ---------------------------------------------------------------- phase 3: repair
def _repair_phase(plan, ask, sp):
    jobs = []
    for lang, rows in plan.items():
        for ri, (pr, reps, regens) in enumerate(rows):
            for target, i, why in reps:
                rec = pr["fraud"] if target == "prefix" else pr[target]
                jobs.append((lang, ri, target, i, why, rec))
    if not jobs:
        print("=== phase 3: nothing to repair")
        return
    prompts = []
    for lang, ri, target, i, why, rec in jobs:
        pr = plan[lang][ri][0]
        reason = (why.split(":", 1)[1] if why.startswith("incoherent:")
                  else reason_sentence(why))
        note = ("\nThis line is in the SHARED OPENING, which is word-for-word identical "
                "in two versions of this call - one where the caller turns out to be a "
                "fraudster and one where they are genuine. The replacement must work as "
                "the opening of BOTH, so it must not reveal which."
                if target == "prefix" else "")
        prompts.append((REPAIR_SYS,
                        "Required language: %s\nThe CALLER claims to be from: %s\n"
                        "What is wrong with line %d: %s%s\n\nTHE WHOLE CALL:\n%s\n\n"
                        "Rewrite line %d only."
                        % (LANG_NAME.get(rec["language"], rec["language"]),
                           rec.get("impersonated_entity"), i + 1, reason, note,
                           transcript(rec["turns"], mark=i), i + 1)))
    outs = ask(prompts, sp)
    ok = rejected = 0
    why_rejected = collections.Counter()
    for (lang, ri, target, i, why, rec), o in zip(jobs, outs):
        pr = plan[lang][ri][0]
        try:
            new = json.loads(re.search(r"\{.*\}", o, re.S).group(0)).get("line")
        except Exception:
            rejected += 1
            why_rejected["unparsable"] += 1
            continue
        lang_ = rec["language"]
        new = polish(clean_line(new or "", CHAR_CAP.get(lang_, CHAR_CAP_DEFAULT), lang_),
                     lang_, {})
        good, reason = repair_is_acceptable(rec, i, new, pr)
        if not good:
            rejected += 1
            why_rejected[reason.split(":")[0]] += 1
            continue
        # invariant 1: a prefix repair lands on BOTH records or neither
        targets = (("fraud", "benign") if target == "prefix" else (target,))
        for v in targets:
            r2 = pr.get(v)
            if not r2:
                continue
            r2["turns"][i]["repaired_from"] = r2["turns"][i]["text"]
            r2["turns"][i]["text"] = new
            r2["turns"][i]["repaired"] = why.split(":")[0]
        ok += 1
    print("=== phase 3: %d repairs accepted, %d rejected" % (ok, rejected))
    for k, v in why_rejected.most_common():
        print("   rejected: %-40s %d" % (k, v))


def _report_examples(plan, n=6):
    print("\nfirst %d planned turn repairs:" % n)
    shown = 0
    for lang, rows in plan.items():
        for pr, reps, _ in rows:
            for target, i, why in reps:
                if shown >= n:
                    return
                rec = pr["fraud"] if target == "prefix" else pr[target]
                print("   %-7s %-30s t%-3d %-28s %s"
                      % (lang, rec.get("pair_id", "")[:30], i + 1, why[:28],
                         rec["turns"][i]["text"][:80]))
                shown += 1


if __name__ == "__main__":
    main()
