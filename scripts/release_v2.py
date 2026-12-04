# -*- coding: utf-8 -*-
"""Option A: put the v2 annotation into the release and retire the v1 labels in place.

Audio is never read, written, moved or deleted by this script. The 176 hours under
release/ are the only copy that exists, so the transfer touches JSON only - that
constraint is the whole reason this is a surgical edit rather than a rebuild.

What it does, per split:
  * writes annotations/calls.jsonl and annotations/preferences.jsonl
  * strips agent_label / agent_advice from index.jsonl and from every audio_meta file,
    because 85% of those v1 labels fail the current gates and leaving them in place
    invites somebody to train on them by accident
  * moves the superseded v1 annotation files aside into annotations/v1_deprecated/
  * leaves a DEPRECATED.md saying what went and why
Every original is backed up next to itself before being rewritten.
"""
import argparse, collections, json, os, shutil

V1_TURN_KEYS = ("agent_label", "agent_advice")


def strip_turns(obj):
    n = 0
    for t in obj.get("turns") or []:
        for k in V1_TURN_KEYS:
            if k in t:
                del t[k]
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="out/v2_full")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--apply", action="store_true", help="without this, dry run")
    a = ap.parse_args()

    calls = [json.loads(l) for l in open(os.path.join(a.src, "calls.jsonl"),
                                         encoding="utf-8") if l.strip()]
    prefs = [json.loads(l) for l in open(os.path.join(a.src, "preferences.jsonl"),
                                         encoding="utf-8") if l.strip()]
    bysplit_c = collections.defaultdict(list)
    bysplit_p = collections.defaultdict(list)
    for c in calls:
        bysplit_c[c["split"]].append(c)
    for p in prefs:
        bysplit_p[p["split"]].append(p)

    flac_before = sum(1 for _, _, fs in os.walk(a.release)
                      for f in fs if f.endswith(".flac"))
    stripped = 0

    for sp in ("train", "val", "test", "test_unseen"):
        root = os.path.join(a.release, a.lang, sp)
        if not os.path.isdir(root):
            continue
        ann = os.path.join(root, "annotations")
        print(f"\n[{sp}] {len(bysplit_c[sp])} call records, "
              f"{len(bysplit_p[sp])} preference records")
        if a.apply:
            os.makedirs(ann, exist_ok=True)
            old = os.path.join(ann, "v1_deprecated")
            os.makedirs(old, exist_ok=True)
            for f in ("agent_fraud.jsonl", "agent_benign.jsonl", "preferences.jsonl"):
                src = os.path.join(ann, f)
                if os.path.exists(src):
                    shutil.move(src, os.path.join(old, f))
            for name, rows in (("calls.jsonl", bysplit_c[sp]),
                               ("preferences.jsonl", bysplit_p[sp])):
                with open(os.path.join(ann, name), "w", encoding="utf-8") as fh:
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        idx = os.path.join(root, "index.jsonl")
        rows = [json.loads(l) for l in open(idx, encoding="utf-8") if l.strip()]
        n = sum(strip_turns(r) for r in rows)
        stripped += n
        print(f"[{sp}] index.jsonl: {n} v1 label fields to remove")
        if a.apply:
            if not os.path.exists(idx + ".v1"):
                shutil.copy2(idx, idx + ".v1")
            with open(idx, "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        for var in ("fraud", "benign"):
            md = os.path.join(root, var, "audio_meta")
            if not os.path.isdir(md):
                continue
            cnt = 0
            for f in sorted(os.listdir(md)):
                if not f.endswith(".json"):
                    continue
                p = os.path.join(md, f)
                d = json.load(open(p, encoding="utf-8"))
                k = strip_turns(d)
                if k and a.apply:
                    if not os.path.exists(p + ".v1"):
                        shutil.copy2(p, p + ".v1")
                    json.dump(d, open(p, "w", encoding="utf-8"),
                              ensure_ascii=False, indent=2)
                cnt += k
            stripped += cnt
            print(f"[{sp}/{var}] audio_meta: {cnt} v1 label fields to remove")

    if a.apply:
        with open(os.path.join(a.release, "DEPRECATED.md"), "w",
                  encoding="utf-8") as fh:
            fh.write(
                "# v1 agent labels removed\n\n"
                "The per-turn `agent_label` and `agent_advice` fields that used to sit\n"
                "in `index.jsonl` and in every `audio_meta/*.json` have been removed.\n"
                "They were produced before the harm detector was rebuilt, and 85% of\n"
                "them fail the validation gates the dataset now enforces - most often\n"
                "by marking an ordinary disclosure (a billing address, the last four\n"
                "digits of a card) as a completed harm, which put the intervention\n"
                "deadline many turns earlier than the call supports.\n\n"
                "They are superseded by `annotations/calls.jsonl`, which carries the\n"
                "per-turn action, the advice, the event ledger and the timing anchors,\n"
                "and by `annotations/preferences.jsonl`.\n\n"
                "Nothing was deleted: every rewritten file has a `.v1` copy beside it,\n"
                "and the previous annotation files are in\n"
                "`annotations/v1_deprecated/`. No audio was touched.\n")

    flac_after = sum(1 for _, _, fs in os.walk(a.release)
                     for f in fs if f.endswith(".flac"))
    print(f"\ntotal v1 label fields {'removed' if a.apply else 'to remove'}: {stripped}")
    print(f"audio files before {flac_before}, after {flac_after}  "
          f"{'OK' if flac_before == flac_after else 'MISMATCH'}")
    if not a.apply:
        print("\ndry run - pass --apply to write")


if __name__ == "__main__":
    main()
