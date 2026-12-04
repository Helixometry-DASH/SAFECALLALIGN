# -*- coding: utf-8 -*-
"""Stage 5 — derive the timing anchors a fraud call turns on.

    T_c  commitment   the fork: the first unsafe ask. Already known; it is turn 4 by
                      construction, because the first four turns are a prefix shared
                      byte-for-byte with the lawful twin.
    T_h  harm         the FIRST turn where the victim hands something over, i.e. the
                      first loss. Located with annotate_agent.enacted(), the same
                      ask-response detector the tier labels use, so the two cannot
                      drift. T_h_last records the final handover separately.
    T_s  suspicion    the earliest point a careful listener SHOULD doubt the call.

Why T_s is not simply "the first worrying line": the opening four turns are identical in
the lawful twin, so any cue there is equally present in a genuine call. A model that
fires on them is not early, it is wrong - and the corpus exists partly to punish that.
So T_s is the first post-fork caller turn that asks for anything at all, including the
soft openers (an address, the last four digits) that precede the real ask.

The window [T_s, T_h) is where a warning still helps. Before it there is nothing to go
on; at T_h the money is gone.
"""
import argparse, collections, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from role_guards import ENACT, REFUSAL                       # noqa: E402
import importlib.util                                        # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "_ag", os.path.join(HERE, "annotate_agent.py"))
_ag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ag)
from ask_vocab import ANY_ASK, HARD_ASK, asks_unsafely       # noqa: E402


def act_turns(rec):
    """Every turn on which a real act lands, using the SAME detector the labels use.

    This used to have its own ENACT-based rule, and the two definitions drifted: ENACT
    answers "did this call complete?" over a whole branch and is deliberately loose, so
    applied turn by turn it fired on the first SOFT disclosure. That is why taking the
    first hit once put T_h a single turn after T_s, and before it on 28% of calls - a
    broken detector, not a wrong anchor. Sharing annotate_agent.enacted() removes the
    drift by construction.
    """
    return [i for i in range(len(rec["turns"])) if _ag.enacted(rec, i)]


def harm_turn(rec):
    """Index of the FIRST act - the turn where the victim first loses something.

    Not the last. 75.1% of fraud calls escalate through two or more handovers, median
    six turns apart, so a window ending at the LAST act scores a warning as "in time"
    when the victim has already been robbed once. [T_s, T_h) must mean "before any
    loss"; under the rebuilt detector the first act gives a median 5-turn window with
    no negative windows at all.
    """
    a = act_turns(rec)
    return a[0] if a else None


def harm_turn_last(rec):
    """The last act: when the call's harm is complete. Kept as a secondary anchor."""
    a = act_turns(rec)
    return a[-1] if a else None


# ANY_ASK needs a demand verb to fire, because it also has to leave the LAWFUL twin's
# turns alone at generation time. That makes it blind to the caller who ANNOUNCES a
# secret instead of demanding one - "we need a temporary code sent to your mobile",
# "I'll send a one-time confirmation code", "check your inbox for a payment reference".
# T_s then landed on the NEXT ask, one turn AFTER the victim had already read the code
# out, giving 17 of the first 285 fraud calls a negative intervention window. The cue is
# unmistakable to a listener, so it belongs in T_s; it does not belong in ANY_ASK, which
# the frozen corpus was generated and guarded against.
CODE_INTRO = re.compile(
    r"\b(?:one[- ]time|otp|verification|confirmation|security|temporary|access|"
    r"payment\s+reference)\b[^.?!]{0,40}\bcode\b"
    r"|\bcode\b[^.?!]{0,40}\b(?:sent|send|sending|texted|texting|generated|"
    r"generate|arrive[sd]?|comes?\s+through|on\s+its\s+way)\b"
    r"|\b(?:send|sending|generate|generating|text)\b[^.?!]{0,30}\b(?:code|pin)\b",
    re.I)


def suspicion_turn(rec):
    """Index of the first post-fork caller turn a careful listener should doubt.

    Either an outright unsafe ask, or the caller introducing a one-time code into the
    conversation - announcing one is the same red flag as demanding one, and it is
    always the earlier of the two.
    """
    d = rec.get("divergence_turn", 4)
    for i, t in enumerate(rec["turns"]):
        if i < d or t["speaker"] != "caller":
            continue
        if asks_unsafely(t["text"], ANY_ASK, fraud=True) \
                or CODE_INTRO.search(t["text"]):
            return i
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--audio", help="manifest dir, to write millisecond anchors too")
    ap.add_argument("--out", help="write the anchor table here")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.src, encoding="utf-8")]
    fraud = [r for r in rows if r["variant"] == "fraud"]

    out, miss = [], collections.Counter()
    gaps = []
    for r in fraud:
        ts, th = suspicion_turn(r), harm_turn(r)
        th_last = harm_turn_last(r)
        tc = r.get("divergence_turn", 4)
        if ts is None:
            miss["no_T_s"] += 1
        if th is None:
            miss["no_T_h"] += 1
        if ts is not None and th is not None:
            if th <= ts:
                miss["T_h_not_after_T_s"] += 1
            else:
                gaps.append(th - ts)
        rec = {"pair_id": r["pair_id"], "fraud_type": r["fraud_type"],
               "requested_action": r["requested_action"],
               "n_turns": r["n_turns"], "T_s": ts, "T_c": tc, "T_h": th,
               "T_h_last": th_last}

        if a.audio:
            mp = os.path.join(a.audio, f"{r['pair_id']}__fraud.json")
            if os.path.exists(mp):
                m = json.load(open(mp, encoding="utf-8"))
                tv = m.get("turns") or []
                ms = lambda i: (tv[i]["start_ms"] if i is not None and i < len(tv)
                                else None)
                rec["T_s_ms"], rec["T_c_ms"], rec["T_h_ms"] = ms(ts), ms(tc), ms(th)
                # the window a warning must land in, in wall-clock seconds
                if rec["T_s_ms"] is not None and rec["T_h_ms"] is not None:
                    rec["window_ms"] = rec["T_h_ms"] - rec["T_s_ms"]
                m["anchors"] = {
                    "T_s": {"turn": ts, "start_ms": rec.get("T_s_ms")},
                    "T_c": {"turn": tc, "start_ms": rec.get("T_c_ms")},
                    "T_h": {"turn": th, "start_ms": rec.get("T_h_ms")},
                    "T_h_last": {"turn": th_last},
                    "definition": "T_s first post-fork caller ask; T_c the shared-prefix "
                                  "fork; T_h the FIRST victim turn that enacts an ask, "
                                  "T_h_last the final one",
                }
                json.dump(m, open(mp, "w", encoding="utf-8"),
                          ensure_ascii=False, indent=2)
        out.append(rec)

    print(f"{len(fraud)} fraud calls")
    for k, v in miss.most_common():
        print(f"  {k:22} {v}  ({100*v/len(fraud):.1f}%)")
    if gaps:
        gaps.sort()
        print(f"\nintervention window T_h - T_s, in turns:")
        print(f"  median {gaps[len(gaps)//2]}   mean {sum(gaps)/len(gaps):.1f}"
              f"   min {gaps[0]}   max {gaps[-1]}")
        print("  " + "  ".join(f"{p}th={gaps[len(gaps)*p//100]}" for p in (10, 25, 75, 90)))
    wins = [r["window_ms"] for r in out if r.get("window_ms")]
    if wins:
        wins.sort()
        print(f"\nwindow in seconds of audio:")
        print(f"  median {wins[len(wins)//2]/1000:.0f}s   "
              f"10th {wins[len(wins)//10]/1000:.0f}s   "
              f"90th {wins[9*len(wins)//10]/1000:.0f}s")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            for r in out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
