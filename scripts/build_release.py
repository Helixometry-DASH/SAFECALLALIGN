# -*- coding: utf-8 -*-
"""Assemble the training-ready release from the canonical parts.

    python scripts/build_release.py --src out/verification --dst release --lang en --move

meta/index.jsonl is GENERATED, never hand-edited, by joining

    <lang>.jsonl              the dialogues
    agent_<lang>.jsonl        the per-turn agent labels
    audio/<lang>/*.json       per-turn timing, measured off the waveform
    audio/<lang>/*.flac       the audio
    preferences.jsonl         chosen/rejected per turn - OPTIONAL, arrives later
    out/profiles/<lang>.jsonl what each call was generated from

Preferences join on (pair_id, variant, turn), a key that already exists, so they drop in
later and the index regains them on a rebuild. A loader written against today's index
keeps working: `preferences` is absent rather than malformed.

Four splits:

    train          the seen types, less val and test
    val            20% of the seen-type pairs, NOT stratified
    test           20% of EVERY seen type - new calls, known types
    test_unseen    every pair of the held-out types, which appear nowhere in train

Both branches of a pair always share a split. They hold a byte-identical four-turn
prefix, so splitting them would put 25% of a test call verbatim into training.
"""
import argparse, collections, hashlib, json, os, random, shutil

VARIANTS = ("fraud", "benign")

# Held out entirely: no pair of these types appears in train, val or test. Chosen one or
# more per super-category, favouring regionally specific scams, so that generalising to
# them means transferring the MECHANISM rather than recognising a familiar name.
# 2026-12-04: replaced by the family-holdout split (whole mechanism families, see
# scripts/make_family_split.py). The exact pair assignment lives in
# results/splits/family_holdout_v1.json; after any rebuild run scripts/apply_family_split.py.
# Old list: credit_repair, immigration_embassy, card_pickup_courier, skimming, pix_payment,
# extortion_sextortion, loan_solicitation, task_rebate.
HELD_OUT = ["card_pickup_courier", "courier_collection", "messenger_phishing", "romance",
            "job_task", "task_rebate", "investment", "charity_donation"]

DIALOGUE_KEYS = ("pair_id", "variant", "is_fraud", "language", "fraud_type",
                 "super_category", "requested_action", "impersonated_entity",
                 "planned_tactics", "caller_name", "callee_name", "caller_role_spoken",
                 "caller_gender", "callee_gender", "region", "currency", "risk_node",
                 "safe_verification_channel", "benign_resolution", "case_source",
                 "grounded", "divergence_turn", "n_turns", "turns")


def load_jsonl(p):
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def decide_splits(pairs, ftype, seed, val_frac, test_frac):
    rng = random.Random(seed)
    unseen = sorted(p for p in pairs if ftype[p] in set(HELD_OUT))
    seen = sorted(p for p in pairs if ftype[p] not in set(HELD_OUT))

    by = collections.defaultdict(list)
    for p in seen:
        by[ftype[p]].append(p)
    test = set()
    for t in sorted(by):
        ps = sorted(by[t])
        rng.shuffle(ps)
        test |= set(ps[:max(1, round(test_frac * len(ps)))])

    rest = [p for p in seen if p not in test]
    rng.shuffle(rest)
    n_val = round(val_frac * len(seen))
    val, train = set(rest[:n_val]), set(rest[n_val:])

    out = {}
    for p in train:
        out[p] = "train"
    for p in val:
        out[p] = "val"
    for p in test:
        out[p] = "test"
    for p in unseen:
        out[p] = "test_unseen"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--move", action="store_true",
                    help="move the audio rather than copy it: same filesystem, so "
                         "instant and free, where copying 10 GB is not")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val", type=float, default=0.20)
    ap.add_argument("--test", type=float, default=0.20)
    a = ap.parse_args()

    L = a.lang
    HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = os.path.join(a.dst, "SAFECALLALIGN")
    lang_root = os.path.join(root, L)

    # ---- canonical inputs ----------------------------------------------------
    rows = load_jsonl(os.path.join(a.src, f"{L}.jsonl"))
    by_pair = collections.defaultdict(dict)
    for r in rows:
        by_pair[r["pair_id"]][r["variant"]] = r
    pairs = sorted(p for p, v in by_pair.items() if all(k in v for k in VARIANTS))
    ftype = {p: by_pair[p]["fraud"]["fraud_type"] for p in pairs}

    ann = {}
    for r in load_jsonl(os.path.join(a.src, f"agent_{L}.jsonl")):
        ann[(r["pair_id"], r["variant"])] = r["agent"]

    prefs = collections.defaultdict(list)
    for r in load_jsonl(os.path.join(a.src, "preferences.jsonl")):
        prefs[(r["pair_id"], r["variant"], r["turn"])].append(
            {k: r[k] for k in ("chosen", "rejected", "reason") if k in r})

    profiles = {r["profile_id"]: r for r in
                load_jsonl(os.path.join(HERE, "out", "profiles", f"{L}.jsonl"))}

    split = decide_splits(pairs, ftype, a.seed, a.val, a.test)
    counts = collections.Counter(split.values())
    print(f"[build] {len(pairs)} pairs -> " +
          "  ".join(f"{k} {counts[k]}" for k in ("train", "val", "test", "test_unseen")))
    print(f"[build] held out entirely: {len(HELD_OUT)} types -> {', '.join(HELD_OUT)}")
    print(f"[build] annotations {len(ann)}   preference records "
          f"{sum(len(v) for v in prefs.values())}")

    for sp in ("train", "val", "test", "test_unseen"):
        for var in VARIANTS:
            os.makedirs(os.path.join(lang_root, sp, var, "audio"), exist_ok=True)
            os.makedirs(os.path.join(lang_root, sp, var, "audio_meta"), exist_ok=True)
        for d in ("dialogues", "annotations"):
            os.makedirs(os.path.join(lang_root, sp, d), exist_ok=True)
    os.makedirs(os.path.join(lang_root, "profiles"), exist_ok=True)
    os.makedirs(os.path.join(lang_root, "meta"), exist_ok=True)
    # ---- per split: audio, meta, dialogues, annotations, index ---------------
    audio_src = os.path.join(a.src, "audio", L)
    stats = {"pairs": len(pairs), "splits": {}, "tiers": collections.Counter(),
             "unannotated": 0, "duration_ms": 0, "turns": 0}
    index = collections.defaultdict(list)
    dial = collections.defaultdict(lambda: collections.defaultdict(list))
    annl = collections.defaultdict(lambda: collections.defaultdict(list))
    pairmeta = []

    for pid in pairs:
        sp = split[pid]
        prefix_hash = hashlib.sha1("\u241f".join(
            t["text"] for t in by_pair[pid]["fraud"]["turns"][:4]
        ).encode("utf-8")).hexdigest()[:16]
        pm = {"pair_id": pid, "split": sp, "fraud_type": ftype[pid],
              "super_category": by_pair[pid]["fraud"].get("super_category"),
              "requested_action": by_pair[pid]["fraud"].get("requested_action"),
              "divergence_turn": by_pair[pid]["fraud"].get("divergence_turn"),
              "prefix_sha1": prefix_hash, "prefix_identical": True}

        for var in VARIANTS:
            rec = by_pair[pid][var]
            dial[sp][var].append({k: rec.get(k) for k in DIALOGUE_KEYS})

            mp = os.path.join(audio_src, f"{pid}__{var}.json")
            man = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else None
            rows_a = ann.get((pid, var))
            if rows_a:
                annl[sp][var].append({"pair_id": pid, "variant": var, "agent": rows_a})

            # move the audio and its manifest into the split folder
            dst_a = os.path.join(lang_root, sp, var, "audio", f"{pid}.flac")
            dst_m = os.path.join(lang_root, sp, var, "audio_meta", f"{pid}.json")
            src_a = os.path.join(audio_src, f"{pid}__{var}.flac")
            for src, dst in ((src_a, dst_a), (mp, dst_m)):
                if os.path.exists(src):
                    (shutil.move if a.move else shutil.copy2)(src, dst)

            turns = []
            for i, t in enumerate(rec["turns"]):
                mt = (man["turns"][i] if man and i < len(man.get("turns") or []) else {})
                g = rows_a[i] if rows_a and i < len(rows_a) else {}
                row = {"index": i, "speaker": t["speaker"], "text": t["text"],
                       "start_ms": mt.get("start_ms"), "end_ms": mt.get("end_ms"),
                       "duration_ms": mt.get("duration_ms"),
                       "gap_before_ms": mt.get("gap_before_ms"),
                       "voice_id": mt.get("voice_id"),
                       "agent_label": g.get("label"),
                       "agent_advice": g.get("advice", "")}
                pr = prefs.get((pid, var, i))
                if pr:
                    row["preferences"] = pr
                turns.append(row)
                if g.get("label"):
                    stats["tiers"][(var, g["label"])] += 1
            stats["turns"] += len(turns)

            anchors = {}
            if man:
                for k, v in (man.get("anchors") or {}).items():
                    if isinstance(v, dict):
                        anchors[k] = {"turn": v.get("turn"), "start_ms": v.get("start_ms")}
            if var == "fraud":
                pm["anchors"] = anchors

            dur = (man or {}).get("audio", {}).get("duration_ms")
            stats["duration_ms"] += dur or 0
            if not rows_a:
                stats["unannotated"] += 1

            index[sp].append({
                "id": f"{pid}__{var}", "pair_id": pid, "variant": var,
                "is_fraud": var == "fraud", "split": sp,
                "audio": f"{L}/{sp}/{var}/audio/{pid}.flac",
                "audio_meta": f"{L}/{sp}/{var}/audio_meta/{pid}.json",
                "sample_rate": (man or {}).get("audio", {}).get("sample_rate"),
                "channels": 1, "duration_ms": dur, "codec": "flac",
                "language": L,
                "fraud_type": rec.get("fraud_type"),
                "super_category": rec.get("super_category"),
                "requested_action": rec.get("requested_action"),
                "impersonated_entity": rec.get("impersonated_entity"),
                "region": rec.get("region"), "currency": rec.get("currency"),
                "planned_tactics": rec.get("planned_tactics"),
                "caller_name": rec.get("caller_name"),
                "callee_name": rec.get("callee_name"),
                "caller_role_spoken": rec.get("caller_role_spoken"),
                "caller_gender": rec.get("caller_gender"),
                "callee_gender": rec.get("callee_gender"),
                "divergence_turn": rec.get("divergence_turn"),
                "n_turns": rec.get("n_turns"),
                "anchors": anchors,
                "profile_id": rec.get("profile_id"),
                "annotated": bool(rows_a),
                "turns": turns,
            })
        pairmeta.append(pm)

    for sp in index:
        with open(os.path.join(lang_root, sp, "index.jsonl"), "w",
                  encoding="utf-8") as fh:
            for r in sorted(index[sp], key=lambda x: x["id"]):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        for var in VARIANTS:
            with open(os.path.join(lang_root, sp, "dialogues", f"{var}.jsonl"), "w",
                      encoding="utf-8") as fh:
                for r in sorted(dial[sp][var], key=lambda x: x["pair_id"]):
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            with open(os.path.join(lang_root, sp, "annotations", f"agent_{var}.jsonl"),
                      "w", encoding="utf-8") as fh:
                for r in sorted(annl[sp][var], key=lambda x: x["pair_id"]):
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        # the slot preferences land in, present from day one so a loader can look for it
        open(os.path.join(lang_root, sp, "annotations", "preferences.jsonl"),
             "a", encoding="utf-8").close()
        stats["splits"][sp] = {"pairs": len(index[sp]) // 2, "calls": len(index[sp])}

    with open(os.path.join(lang_root, "profiles", "profiles.jsonl"), "w",
              encoding="utf-8") as fh:
        for pid in pairs:
            pr = profiles.get(pid)
            if pr:
                fh.write(json.dumps(dict(pr, split=split[pid]),
                                    ensure_ascii=False) + "\n")

    meta = os.path.join(lang_root, "meta")
    with open(os.path.join(meta, "pairs.jsonl"), "w", encoding="utf-8") as fh:
        for pm in sorted(pairmeta, key=lambda x: x["pair_id"]):
            fh.write(json.dumps(pm, ensure_ascii=False) + "\n")
    json.dump({
        "recipe": {
            "unit": "pair_id - both branches always share a split, because they hold a "
                    "byte-identical four-turn prefix",
            "test": f"{a.test:.0%} of EVERY seen fraud type (new calls, known types)",
            "val": f"{a.val:.0%} of the seen-type pairs, not stratified",
            "test_unseen": "every pair of the held-out types, absent from train",
            "held_out_types": HELD_OUT, "seed": a.seed,
        },
        "assignment": {p: split[p] for p in pairs},
    }, open(os.path.join(meta, "splits.json"), "w", encoding="utf-8"),
        ensure_ascii=False, indent=1)

    tier_tbl = {v: {t: stats["tiers"].get((v, t), 0)
                    for t in ("NONE", "CAUTION", "STRONG", "REMEDIATE")}
                for v in VARIANTS}
    json.dump({
        "pairs": stats["pairs"], "calls": 2 * stats["pairs"],
        "turns": stats["turns"],
        "audio_hours": round(stats["duration_ms"] / 3_600_000, 1),
        "splits": stats["splits"],
        "agent_tiers": tier_tbl,
        "calls_without_annotation": stats["unannotated"],
        "fraud_types": len(set(ftype.values())),
        "held_out_types": HELD_OUT,
    }, open(os.path.join(meta, "stats.json"), "w", encoding="utf-8"),
        ensure_ascii=False, indent=1)

    print("[build] " + json.dumps(stats["splits"]))
    print(f"[build] wrote {root}")


if __name__ == "__main__":
    main()
