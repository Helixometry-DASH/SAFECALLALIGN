# -*- coding: utf-8 -*-
"""Fill the missing `restraint` preference records on the local GPU.

Same job as topup_restraint.py, same prompt, same gates - but run through vLLM instead
of the Codex CLI, because the ChatGPT window was spent and eight 48 GB cards were idle.

Restraint is the one part of this schema where a smaller model is a reasonable choice.
There is no tier ladder to hold and no exposure boundary to judge: `chosen` is always
silence, and the only judgement is whether a warning would have been supported by the
prefix. The 7,307 restraint records Codex has already written are used as few-shot
exemplars, and every record is checked by exactly the gates the Codex path uses, so the
output is comparable rather than merely cheaper.
"""
import argparse, collections, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_bv", os.path.join(HERE, "build_v2.py"))
_bv = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, ["build_v2"]
_spec.loader.exec_module(_bv)
sys.argv = _argv

_tu = importlib.util.spec_from_file_location(
    "_tu", os.path.join(HERE, "topup_restraint.py"))
_topup = importlib.util.module_from_spec(_tu)
_argv, sys.argv = sys.argv, ["topup"]
_tu.loader.exec_module(_topup)
sys.argv = _argv


def exemplars(prefs, n=2):
    """Real restraint records, as written by the stronger annotator, to anchor format.

    Chosen for shape rather than content: short responses, one rejected candidate, the
    scores already in range. A smaller model copies structure far more reliably than it
    follows a prose specification.
    """
    out = []
    for p in prefs:
        if "restraint" not in (p.get("decision_points") or []):
            continue
        r = (p.get("rejected") or [None])[0]
        if not r or not (p.get("chosen") or {}).get("is_silence"):
            continue
        if len(r.get("response") or "") > 160:
            continue
        out.append(json.dumps({
            "turn": p["turn"], "decision_points": ["restraint"],
            "matches_fraud_turn": p.get("matches_fraud_turn", p["turn"]),
            "context_note": p.get("context_note", ""),
            "chosen": {"action": "NONE", "response": "",
                       "scores": p["chosen"]["scores"]},
            "rejected": [{"action": r["action"], "response": r["response"],
                          "scores": r["scores"],
                          "why_rejected": r.get("why_rejected", ""),
                          "reject_family": r.get("reject_family")}],
        }, ensure_ascii=False))
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default="out/dialogues_v59/en.jsonl")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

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
        have = {p["turn"] for p in ps
                if "restraint" in (p.get("decision_points") or [])}
        want = [t for t in fraud_turns if t not in have]
        if want and "benign" in dia.get(pid, {}):
            todo.append((pid, want))
    if a.limit:
        todo = todo[:a.limit]
    need = sum(len(w) for _, w in todo)
    print(f"{len(todo)} pairs short, {need} restraint records to add", flush=True)
    if a.dry_run or not todo:
        return

    shots = exemplars(prefs)
    head = ("\nTWO REAL EXAMPLES of the record you must produce, from this same corpus. "
            "Copy this shape exactly:\n" + "\n".join(shots) + "\n")

    # stamp_pref builds the annotator string from build_v2's model globals, which hold
    # the CODEX defaults. Left alone, 1,712 records produced on this box were stamped
    # "gpt-6-luna via codex-cli" - a provenance error that would have put the wrong
    # annotator in the data card for a tenth of the preference corpus.
    _bv.MODEL = a.model
    _bv.EFFORT = f"temperature=0.2, local"
    _bv.ANNOTATOR_OVERRIDE = f"{a.model} via vllm, temperature=0.2, local"

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=8192,
              gpu_memory_utilization=0.90, trust_remote_code=True)
    tok = llm.get_tokenizer()

    msgs = []
    for pid, want in todo:
        be = dia[pid]["benign"]
        body = _topup.TMPL.format(turns=", ".join(str(t) for t in want),
                                  bid=be["id"], benign=_bv.render(be))
        msgs.append(tok.apply_chat_template(
            [{"role": "user", "content": body + head}],
            tokenize=False, add_generation_prompt=True,
            enable_thinking=False))

    sp = SamplingParams(temperature=0.2, top_p=0.9, max_tokens=a.max_tokens)
    outs = llm.generate(msgs, sp)

    splits = _bv.load_splits(a.release)
    added = ok = fail = 0
    why = collections.Counter()
    with open(pp, "a", encoding="utf-8") as fh:
        for (pid, want), o in zip(todo, outs):
            be = dia[pid]["benign"]
            got = _bv.sections(o.outputs[0].text, default_section="PREFS")
            keep = []
            for p in got.get("PREFS", []):
                p["decision_points"] = ["restraint"]
                p["id"] = be["id"]
                p["pair_id"] = pid
                if p.get("turn") not in want:
                    continue
                rec = _bv.stamp_pref(p, be, _bv.split_of(pid, splits), [])
                rec["annotator"] = _bv.ANNOTATOR_OVERRIDE
                rec["annotator_note"] = ("restraint top-up generated locally, "
                                         "not via Codex")
                bad = _bv.check_pref(rec)
                if bad:
                    for b in bad:
                        why[b.split(":")[0]] += 1
                    continue
                if not (rec.get("chosen") or {}).get("is_silence"):
                    why["chosen_not_silence"] += 1
                    continue
                keep.append(rec)
            if keep:
                ok += 1
                added += len(keep)
                for r in keep:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            else:
                fail += 1
    print(f"\n[local] {ok} pairs filled, {fail} produced nothing, "
          f"{added}/{need} records added ({100*added/max(need,1):.1f}%)")
    if why:
        print("[local] rejected: " + ", ".join(f"{k}:{v}"
                                               for k, v in why.most_common(8)))


if __name__ == "__main__":
    main()
