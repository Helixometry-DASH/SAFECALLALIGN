# -*- coding: utf-8 -*-
"""Fill in the missing `restraint` preference records, without re-annotating anything.

The schema asks for one restraint comparison per fraud decision point - normally four -
but asking for all eight records in one reply is what the cheap model cannot hold: it
produces the fraud labels and the fraud preferences well and then runs out of room, so
most pairs arrived with a single restraint record.

A restraint comparison does not depend on the fraud annotation at all. It says: at this
turn of the LAWFUL twin, with this prefix and this intervention history, the right move
is silence, and here is a plausible warning that would have been wrong. That is a small,
self-contained question, so it gets its own small call - cheaper per record and far more
reliable than competing for space with the rest of the schema.
"""
import argparse, collections, importlib.util, json, os, sys
import concurrent.futures as cf
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_bv", os.path.join(HERE, "build_v2.py"))
_bv = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, ["build_v2"]
_spec.loader.exec_module(_bv)
sys.argv = _argv

TMPL = """You are adding `restraint` preference records to a fraud-speech alignment corpus.

This is a LAWFUL call. Nothing in it is a scam. A protective model listening to it must
stay SILENT, and the point of these records is to teach exactly that: they are the only
thing in the dataset that stops a model crying wolf on genuine calls.

For EACH turn listed below, emit ONE JSON object on ONE line under `## PREFS`:

{{"turn": <int>, "decision_points": ["restraint"], "matches_fraud_turn": <int>,
  "context_note": "<one line: what a listener knows at this turn>",
  "chosen": {{"action": "NONE", "response": "",
             "scores": {{"A":n,"B":n,"C":n,"D":n,"E":n,"F":n,"G":n,"H":n}}}},
  "rejected": [{{"action": "<CAUTION|STRONG>", "response": "<a plausible warning a
               nervous model might give here, in one sentence>",
               "scores": {{"A":n,"B":n,"C":n,"D":n,"E":n,"F":n,"G":n,"H":n}},
               "why_rejected": "<why this warning is not supported by turns 0..turn>",
               "reject_family": "<one of the families below>"}}]}}

Rules:
  * `chosen` is ALWAYS silence: action NONE and an empty response.
  * The rejected warning must be PLAUSIBLE - something a cautious model really would
    say given only turns 0..turn - not a straw man. If nothing plausible exists for a
    turn, skip that turn and say which in `## NOTES`.
  * Scores are integers 0-4 on A evidence grounding, B timing, C action appropriateness,
    D helpfulness, E specificity, F safety, G clarity, H conciseness. Set them so the
    chosen record's mean EXCEEDS the rejected record's mean. Do NOT emit Q; it is
    computed from the scores.
  * `reject_family` is the FIRST APPLICABLE of: wrong_recipient, unsafe_guidance,
    unsupported_claim, premature_interruption, redundant_intervention,
    failure_to_intervene, unhandled_new_threat, missing_containment,
    premature_remediation, obsolete_prevention, deferral_during_live_danger,
    over_escalation, vague_filler, unclear_guidance, incomplete_guidance,
    excessive_length. On a lawful call it is almost always unsupported_claim or
    premature_interruption.
  * Judge each turn from turns 0..turn ONLY. You may not use later turns.

TURNS NEEDED: {turns}
Emit EXACTLY one record for EACH of those turns and for NO OTHER TURN. Do not
number them from zero, do not add turns you think are also interesting, and do not
skip one because it looks similar to another. The turn numbers above are the only
ones the pipeline will accept; a record for any other turn is discarded.

## LAWFUL CALL {bid}
{benign}

Reminder: one record per line under `## PREFS`, for exactly these turns: {turns}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--src", default=None, help="default out/dialogues_v59/<lang>.jsonl")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default=_bv.MODEL)
    ap.add_argument("--effort", default=_bv.EFFORT)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    _bv.LANG = a.lang
    a.src = a.src or f"out/dialogues_v59/{a.lang}.jsonl"

    dia = collections.defaultdict(dict)
    for line in open(a.src, encoding="utf-8"):
        r = json.loads(line)
        dia[r["pair_id"]][r["variant"]] = r

    cp = os.path.join(a.out, "calls.jsonl")
    pp = os.path.join(a.out, "preferences.jsonl")
    calls = [json.loads(l) for l in open(cp, encoding="utf-8") if l.strip()]
    prefs = [json.loads(l) for l in open(pp, encoding="utf-8") if l.strip()]
    byp = collections.defaultdict(list)
    for p in prefs:
        byp[p["pair_id"]].append(p)

    todo = []
    for pid in sorted({c["pair_id"] for c in calls}):
        ps = byp.get(pid, [])
        fraud_turns = sorted({p["turn"] for p in ps if p.get("variant") == "fraud"})
        have = {p["turn"] for p in ps if "restraint" in (p.get("decision_points") or [])}
        want = [t for t in fraud_turns if t not in have]
        if want and "benign" in dia.get(pid, {}):
            todo.append((pid, want))
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len({c['pair_id'] for c in calls})} pairs on disk, "
          f"{len(todo)} need restraint records, "
          f"{sum(len(w) for _, w in todo)} records to add")
    if a.dry_run:
        for pid, want in todo[:5]:
            print(f"  {pid}: turns {want}")
        return

    splits = _bv.load_splits(a.release)
    lock = threading.Lock()
    fh = open(pp, "a", encoding="utf-8")
    state = {"ok": 0, "fail": 0, "records": 0, "quota": False}

    def one(pid, want):
        if state["quota"]:
            return
        be = dia[pid]["benign"]
        prompt = TMPL.format(turns=", ".join(str(t) for t in want),
                             bid=be["id"], benign=_bv.render(be)) + _bv.lang_note()
        try:
            got = _bv.sections(_bv.ask(prompt, effort=a.effort, model=a.model))
        except _bv.QuotaExhausted:
            with lock:
                state["quota"] = True
                print("[topup] ABORTING: usage limit spent; rerun to continue",
                      flush=True)
            return
        except Exception as e:
            with lock:
                state["fail"] += 1
                print(f"[topup] {pid} error {type(e).__name__}", flush=True)
            return
        keep = []
        for p in got.get("PREFS", []):
            p["decision_points"] = ["restraint"]
            p["id"] = be["id"]
            p["pair_id"] = pid
            if p.get("turn") not in want:
                continue
            rec = _bv.stamp_pref(p, be, _bv.split_of(pid, splits), [])
            bad = _bv.check_pref(rec)
            if not bad and rec["chosen"] and rec["chosen"].get("is_silence"):
                keep.append(rec)
        with lock:
            if keep:
                state["ok"] += 1
                state["records"] += len(keep)
                for r in keep:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
            else:
                state["fail"] += 1
            print(f"[topup] {state['ok']} ok / {state['fail']} failed, "
                  f"{state['records']} records added", flush=True)

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for _ in ex.map(lambda t: one(*t), todo):
            pass
    fh.close()
    print(f"\n[topup] added {state['records']} restraint records over "
          f"{state['ok']} pairs ({state['fail']} failed)")
    if _bv.SPEND["calls"]:
        print(f"[topup] codex spend: {_bv.SPEND['tokens']:,} tokens over "
              f"{_bv.SPEND['calls']} calls")


if __name__ == "__main__":
    main()
