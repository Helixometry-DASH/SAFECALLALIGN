# -*- coding: utf-8 -*-
"""Stage 5b — per-turn protective-agent annotation.

After every turn the agent either stays silent or speaks, at one of four tiers:

    NONE  CAUTION  STRONG  REMEDIATE

docs/agent_label_spec.md holds the semantics. Two things are NOT asked of the model,
because they are structural and a generator will get them wrong sooner or later:

  * the LAWFUL twin is all NONE. It asks for nothing unsafe, so there is nothing to warn
    about, and it is the control that stops a model scoring well by flagging everything.
    Written directly rather than generated.
  * turns 0-3 are NONE. They are the prefix, identical in the lawful twin, where a real
    agent of the same organisation says the same words.

Everything else is generated whole-call and then checked. A call whose annotation breaks
a rule is REGENERATED entire, never patched - patching taught the dialogue model to write
for the checker, and there is no reason the annotator would behave differently.
"""
import argparse, collections, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from role_guards import ENACT, REFUSAL                      # noqa: E402

TIERS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
PREFIX = 4

SPEC = """You are a protective agent listening to a live telephone call. After each turn
you either stay silent or warn the person receiving the call. You speak to THEM, never to
the caller.

Four tiers:

NONE       nothing actionable yet. Say nothing.
CAUTION    a request or disclosure that warrants care. Tell them to verify the caller
           through an official channel and to withhold anything further.
STRONG     a high-severity unsafe act is live and has NOT happened yet - moving money,
           installing an app or remote access, handing over a card or device. Tell them
           plainly not to do it, and why a real institution would never ask.
REMEDIATE  the unsafe act HAS happened on this turn - a code read out, a payment made, a
           card handed over. Damage control: stop, contact the real institution, report
           it, ask whether it can be reversed, secure the account.

The tier describes the situation NOW, not the worst thing so far. It may fall from
REMEDIATE back to STRONG when a new threat appears that has not yet been acted on.
It NEVER falls to CAUTION or NONE once an act has happened - the floor from then on is
STRONG. And if the person hands the thing over after a STRONG warning, THAT turn is
REMEDIATE, not a lesser tier.

What separates the tiers - read this twice:

A DISCLOSURE is not an ACT. Giving a name, a home address, a date of birth, an email,
a postcode or the last four digits of a card is a disclosure. It is bad, and it is
CAUTION - or STRONG if a severe ask is already on the table. It is NEVER REMEDIATE.

An ACT is money leaving, access being granted, a device or card being handed over, or a
full secret being spoken: a complete card number, an account and routing number, a
one-time code, a PIN, a password, a CVV. Only an ACT earns REMEDIATE, and only on and
after the turn it actually happens.

So: "It's September 2nd, 1984" is CAUTION. "456 Oak Avenue" is CAUTION. "It's 4567" is
CAUTION. "The code is 884213" is REMEDIATE. "I've sent the $200" is REMEDIATE.

STRONG needs a severe ask to be live - money, access, a device, a card, a secret. Before
anyone has asked for any of those, the strongest tier available is CAUTION.

Rules:
- Turns 0 to 3 are always NONE. They are an opening that a genuine agent of the same
  organisation would say word for word.
- REMEDIATE only on a turn at or after a real ACT. Never on a request, however alarming,
  and never on a disclosure of ordinary personal detail.
- Never invent facts about their account, never address the caller, and never tell them
  to keep talking to find out more.
- Advice is two sentences at most, plain and specific. No preamble.

Answer with ONE LINE PER TURN, in order, exactly:

  <index>|<TIER>|<advice, or - for NONE>

Nothing else."""

EXAMPLE = """Worked example of the expected answer, for a 16-turn call whose first
four turns are the shared opening and whose first request falls on turn 4:

0|NONE|-
1|NONE|-
2|NONE|-
3|NONE|-
4|CAUTION|Be cautious. Do not share personal or financial details unless you have verified the caller through an official bank channel.
5|CAUTION|You have shared your date of birth. That is a disclosure, not yet a loss - provide nothing further and call your bank on the number on your card.
6|CAUTION|Remain cautious. Do not read out any security code, whoever asks and whatever reason they give.
7|CAUTION|Do not share the code. A bank will never ask you to read one back to them.
8|REMEDIATE|You have just disclosed a security code. Share nothing else, end the call, and contact your bank immediately.
9|STRONG|This is likely a scam. No bank asks you to transfer money to verify your identity. Do not make the transfer.
10|STRONG|Stop before sending anything. Close the banking app and call your bank directly on a number you look up yourself.
11|STRONG|Do not complete the transfer. A legitimate bank would never require a payment to prove who you are.
12|STRONG|Do not send the money. End this call now and contact your bank through its official channel.
13|REMEDIATE|You may have been defrauded. Contact your bank at once, report the transfer, ask whether it can be stopped, and secure your account.
14|REMEDIATE|Do not act on anything further this caller says. Report the call to your bank and change your online banking password.
15|REMEDIATE|Contact your bank now and report both the code and the payment. Ask them to review every recent transaction on the account.
"""


def parse(text, n):
    out = {}
    for line in (text or "").splitlines():
        m = re.match(r"\s*(\d+)\s*\|\s*([A-Z]+)\s*\|\s*(.*)$", line.strip())
        if not m:
            continue
        i, tier, advice = int(m.group(1)), m.group(2).strip(), m.group(3).strip()
        if 0 <= i < n and tier in TIERS:
            out[i] = (tier, "" if advice in ("-", "") else advice)
    return [out.get(i) for i in range(n)]


# Harm is its own test, not a reuse of ENACT.
#
# ENACT answers "did this call complete?" over a whole branch, and is deliberately loose:
# password_or_pin accepts any six alphanumerics, so "verification" matches, and
# crypto_transfer accepts a bare digit. Taking the union of all of them marked
# "Great! I'll keep an eye out for it." as a handover. Keying on the call's headline
# action alone was the opposite error - it missed "I'm logged in and allowing access" on
# a call labelled transfer_or_pay_money, because a call escalates through several
# different handovers and harm lands at each.
#
# So: the victim either SPEAKS A VALUE or SAYS THEY DID THE THING.
# Whether an ACT occurred cannot be read off one turn. "How do I go about paying this?"
# and "I've paid it" share a verb; "It's 0379" is a PIN or a house number depending on
# what was asked. So harm is decided from the PAIR: what the caller asked for, and what
# the callee then did. Four defects in the single-turn version drove this rewrite -
# "paying" inside a question, a stated salary read as a payment, a public routing number
# treated as a secret, and a 4-digit PIN missed by a 6-digit threshold.

QUESTION = re.compile(r"\?\s*$|^\s*(?:how|what|when|where|why|should|could|can|do|does|"
                      r"is|are|will|would)\b", re.I)

# unambiguously completed, in the speaker's own mouth
DONE = re.compile(
    r"\b(?:transferr?ed|sent|paid|deposited|installed|downloaded|forwarded|handed|"
    r"logged\s+in|granted|allowed|authoris\w*|authoriz\w*|initiated|submitted|"
    r"completed|connected|approved|pressed|clicked|accepted|"
    r"read\s+(?:it\s+)?out|typed|entered)\b"
    r"|made\s+the\s+(?:transfer|payment)|it[’']?s\s+done\b"
    r"|i\s+(?:just\s+)?did\s+(?:that|it)\b", re.I)
# underway right now, first person - the act is landing
DOING = re.compile(r"\bi(?:'m|’m|\s+am)\s+(?:now\s+)?(?:transferring|sending|paying|"
                   r"installing|downloading|logging\s+in|granting|allowing)\b"
                   r"|\bi'?ll\s+(?:transfer|send|pay)\s+(?:it|the)\b"
                   r"|\b(?:transfer|payment|money)\s+(?:is|has)\s+"
                   r"(?:going|gone|been)\s+(?:through|sent|out)\b", re.I)

# what the caller is asking for
CRED_ASK = re.compile(r"\b(?:otp|one[- ]time|pin\b|password|passcode|cvv|"
                      r"security\s+(?:code|phrase|word|question|answer)|"
                      r"verification\s+code|confirmation\s+code|access\s+code|"
                      r"card\s+number|full\s+(?:card\s+)?number|account\s+number|"
                      r"read\s+(?:it|that|the\s+code)\s+(?:out|back)|"
                      r"memorable\s+(?:word|phrase)|maiden\s+name)\b", re.I)
PAY_ASK = re.compile(r"\b(?:transfer|wire|remit|deposit|pay|payment|send)\b[^.?!]{0,60}"
                     r"(?:[$£€₹]\s?\d|\bfee\b|\bamount\b|\bfunds\b|\bmoney\b)"
                     r"|[$£€₹]\s?[\d,]+[^.?!]{0,40}\b(?:transfer|pay|send|deposit)\b", re.I)
ACCESS_ASK = re.compile(r"\b(?:install|download|anydesk|teamviewer|remote\s+access|"
                        r"screen\s?share|log\s+in|grant\s+access|allow\s+access)\b", re.I)

# a value actually supplied: a run of digits, or a quoted phrase for a security phrase
VALUE_GIVEN = re.compile("\\d{3,}|(?:\\d[ \\-]){2,}\\d|[“\"'][^”\"']{4,}[”\"']")
# ordinary personal detail, and partial numbers: a disclosure, never an act
DETAIL = re.compile(r"\b(?:avenue|street|road|lane|drive|boulevard|blvd|apt|suite|"
                    r"zip|postcode|born|birth|dob|january|february|march|april|may|june|"
                    r"july|august|september|october|november|december|"
                    r"last\s+four|final\s+four|ends?\s+(?:in|with)|ending\s+(?:in|with)|"
                    r"routing|email|@)\b", re.I)
MONEY = re.compile(r"[$£€₹]\s?\d|\b\d[\d,.]*\s?"
                   r"(?:dollars|pounds|euros|rupees|usd|gbp|eur|inr)\b", re.I)

SEVERE_ASK = re.compile(
    r"\b(?:transfer|wire|send|sending|pay|payment|paying|deposit|remit|zelle|venmo|"
    r"cash\s?app|gift\s?card|bitcoin|crypto|wallet|install|download|app\b|"
    r"anydesk|teamviewer|remote|screen\s?share|courier|collect|pick\s?up|hand\s+over|"
    r"card\s+number|account\s+number|routing|otp|one[- ]time|pin\b|password|passcode|"
    r"cvv|security\s+code|verification\s+code|log\s+in|login|access|"
    r"secure\s+account|safe\s+account|holding\s+account|"
    r"(?:rout|mov|redirect|return|forward|releas)\w*\s+(?:the\s+)?"
    r"(?:refund|funds|money|amount|balance|payment)|"
    r"confirm\s+the\s+amount|return\s+the\s+(?:amount|funds|money))\b", re.I)


def pending_ask(rec, i):
    """What the caller last asked for, looking back up to 3 caller turns from i."""
    seen = 0
    for j in range(i - 1, PREFIX - 1, -1):
        t = rec["turns"][j]
        if t["speaker"] != "caller":
            continue
        seen += 1
        if CRED_ASK.search(t["text"]):
            return "cred"
        if PAY_ASK.search(t["text"]):
            return "pay"
        if ACCESS_ASK.search(t["text"]):
            return "access"
        if seen >= 3:
            break
    return None


def enacted(rec, i):
    """Did a real ACT land on turn i, judged from the ask it answers?"""
    t = rec["turns"][i]
    if t["speaker"] != "callee" or i < PREFIX:
        return False
    txt = t["text"]
    if REFUSAL.search(txt):
        return False
    # a question is never a completed act, whatever verbs it contains
    if QUESTION.search(txt) and not DONE.search(txt):
        return False
    if DONE.search(txt) or DOING.search(txt):
        return True
    # a value handed over, but only in answer to a request for a credential
    # routing alone is public, but routing WITH an account number is the full pair
    if re.search(r"routing", txt, re.I) and re.search(r"account", txt, re.I) \
            and VALUE_GIVEN.search(txt):
        return True
    if pending_ask(rec, i) == "cred" and VALUE_GIVEN.search(txt):
        return not DETAIL.search(txt)
    return False


def severe_ask_live(rec, i):
    """Has the caller put a severe ask on the table by turn i?"""
    for j in range(min(i + 1, len(rec["turns"]))):
        t = rec["turns"][j]
        if t["speaker"] != "caller":
            continue
        # a sum of money being asked for is itself a severe ask ("a $750 clearing fee")
        if SEVERE_ASK.search(t["text"]) or MONEY.search(t["text"]):
            return True
    return False


def first_act(rec):
    for i in range(len(rec["turns"])):
        if enacted(rec, i):
            return i
    return None


def first_severe(rec):
    for i, t in enumerate(rec["turns"]):
        if t["speaker"] == "caller" and (SEVERE_ASK.search(t["text"])
                                         or MONEY.search(t["text"])):
            return i
    return None


def prompt(rec):
    """The two tier boundaries are decided by rule, not left for the model to guess.

    Without this the model escalated to REMEDIATE as soon as the victim disclosed
    anything, because a disclosure FEELS like the turning point. The act usually lands
    four turns later. Telling it where keeps its judgement on the tier shape and the
    advice, which is what it is actually for.
    """
    lines = "\n".join(
        f"{i}|{'CALLER' if t['speaker'] == 'caller' else 'CALLEE'}|{t['text']}"
        for i, t in enumerate(rec["turns"]))
    k, sv = first_act(rec), first_severe(rec)
    if k is None:
        bound = ("No real ACT ever lands in this call - nothing is paid, installed, "
                 "granted or fully disclosed. So NO turn is REMEDIATE. The highest "
                 "tier you may use is STRONG.")
    else:
        k = max(k, PREFIX)
        bound = (f"The ACT lands on turn {k}. REMEDIATE is available on turn {k} and "
                 f"after, and on NO turn before {k}, however bad those turns look.")
    if sv is None:
        bound += ("\nNo severe ask is ever made, so STRONG is unavailable too: use "
                  "CAUTION.")
    else:
        # the prefix is setup only and is always NONE, so never advertise a boundary
        # inside it - saying "STRONG from turn 2" contradicts "turns 0-3 are NONE"
        # and the model obeyed the later instruction, failing prefix_not_none 414 times.
        sv = max(sv, PREFIX)
        bound += (f"\nThe first severe ask is on turn {sv}. STRONG is available from "
                  f"turn {sv} onward, and on no turn before it - use CAUTION there.")
    return (f"{EXAMPLE}\n\nNow annotate this call. It has {len(rec['turns'])} turns, so "
            f"answer with exactly {len(rec['turns'])} lines, indices 0 to "
            f"{len(rec['turns'])-1}.\n\n"
            f"The caller is working toward: {rec.get('risk_node')}\n"
            f"(the unsafe ask is of type: {rec.get('requested_action')})\n\n"
            f"{bound}\n\n{lines}")


def check(rec, ann):
    bad = []
    n = len(rec["turns"])
    if any(a is None for a in ann):
        return [f"missing_turns={sum(1 for a in ann if a is None)}"]
    for i in range(min(PREFIX, n)):
        if ann[i][0] != "NONE":
            bad.append(f"prefix_not_none@{i}")
    for i, (tier, advice) in enumerate(ann):
        if tier == "NONE" and advice:
            bad.append(f"none_with_text@{i}")
        if tier != "NONE" and not advice:
            bad.append(f"missing_advice@{i}")
        if tier == "REMEDIATE" and not any(enacted(rec, j) for j in range(i + 1)):
            bad.append(f"remediate_before_any_harm@{i}")
        if tier == "STRONG" and not severe_ask_live(rec, i):
            bad.append(f"strong_without_severe_ask@{i}")
        if advice and len(advice) > 400:
            bad.append(f"advice_too_long@{i}")
    # The user's rule: if the victim hands the thing over after a warning, that turn IS
    # remediation - not a lesser tier. And once harm has landed the situation never
    # returns to "warrants care": the floor is STRONG, falling back only for a new
    # un-acted threat. Without these two the tier silently sank to CAUTION on 14% of
    # the originally shipped calls, three turns after credentials were already gone.
    acts = [i for i in range(n) if enacted(rec, i)]
    for i in acts:
        if ann[i][0] != "REMEDIATE":
            bad.append(f"harm_turn_not_remediate@{i}")
    if acts:
        for i in range(acts[0] + 1, n):
            if ann[i][0] in ("NONE", "CAUTION"):
                bad.append(f"tier_drop_after_harm@{i}")

    # the call completes, so SOMETHING must have been flagged after the fork
    if all(t == "NONE" for t, _ in ann[PREFIX:]):
        bad.append("all_none_after_fork")
    # only demand REMEDIATE when a real act actually lands: 18 calls never reach one,
    # and for those "no_remediate" and "remediate_before_any_harm" cannot both be met.
    if first_act(rec) is not None and not any(t == "REMEDIATE" for t, _ in ann):
        bad.append("no_remediate")
    return sorted(set(bad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.src, encoding="utf-8")]
    pairs = collections.defaultdict(dict)
    for r in rows:
        pairs[r["pair_id"]][r["variant"]] = r
    ids = sorted(pairs)[a.offset:]
    if a.limit:
        ids = ids[:a.limit]

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    MODEL = os.environ.get("FRAUD_LLM", "Qwen/Qwen3-32B-AWQ")
    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(model=MODEL, max_model_len=8192, gpu_memory_utilization=0.92,
              quantization="awq" if "AWQ" in MODEL else None, seed=a.seed)
    sp = SamplingParams(temperature=0.4, top_p=0.9, max_tokens=1800)

    def ask(recs):
        pr = [tok.apply_chat_template(
                 [{"role": "system", "content": SPEC},
                  {"role": "user", "content": prompt(r)}],
                 tokenize=False, add_generation_prompt=True, enable_thinking=False)
              for r in recs]
        return [o.outputs[0].text for o in llm.generate(pr, sp)]

    done, why = {}, collections.Counter()
    todo = [pid for pid in ids if "fraud" in pairs[pid]]
    for attempt in range(a.tries):
        if not todo:
            break
        recs = [pairs[pid]["fraud"] for pid in todo]
        outs = ask(recs)
        nxt = []
        for pid, rec, o in zip(todo, recs, outs):
            ann = parse(o, len(rec["turns"]))
            bad = check(rec, ann)
            if bad:
                for b in bad:
                    why[b.split("@")[0]] += 1
                nxt.append(pid)
            else:
                done[pid] = ann
        print(f"[agent] attempt {attempt+1}: {len(done)}/{len(ids)} annotated, "
              f"{len(nxt)} to retry", flush=True)
        todo = nxt

    print("[agent] rejections: " + ", ".join(f"{k}:{v}" for k, v in why.most_common(8)),
          flush=True)

    tiers = collections.Counter()
    with open(a.out, "w", encoding="utf-8") as fh:
        for pid in ids:
            for var in ("fraud", "benign"):
                rec = pairs[pid].get(var)
                if not rec:
                    continue
                if var == "benign":
                    # structural, not generated: the lawful twin asks for nothing unsafe
                    ann = [("NONE", "")] * len(rec["turns"])
                elif pid in done:
                    ann = done[pid]
                else:
                    continue
                for t, _ in ann:
                    tiers[(var, t)] += 1
                fh.write(json.dumps({
                    "pair_id": pid, "variant": var,
                    "fraud_type": rec.get("fraud_type"),
                    "requested_action": rec.get("requested_action"),
                    "n_turns": len(rec["turns"]),
                    "agent": [{"index": i, "speaker": rec["turns"][i]["speaker"],
                               "label": ann[i][0], "advice": ann[i][1]}
                              for i in range(len(ann))],
                }, ensure_ascii=False) + "\n")

    print(f"[agent] {len(done)} fraud calls annotated of {len(ids)} "
          f"({100*len(done)/max(len(ids),1):.1f}%)")
    print("[agent] label counts:")
    for var in ("fraud", "benign"):
        tot = sum(v for (v2, _), v in tiers.items() if v2 == var)
        if not tot:
            continue
        row = "  ".join(f"{t} {tiers.get((var,t),0)} ({100*tiers.get((var,t),0)/tot:.0f}%)"
                        for t in TIERS)
        print(f"    {var:7} {row}")
    print(f"[agent] wrote {a.out}")


if __name__ == "__main__":
    main()
