# -*- coding: utf-8 -*-
"""Give the two speakers of a call different voices, where the render gave them the same one.

The edge-tts bank had one voice per gender for ko/hi/hi-en (two for zh), so a same-gender
call often got the same voice on both sides (37.8% of the release). For each such call:

  * the speaker who keeps the voice keeps their ORIGINAL audio: their turns are cut out of
    the existing waveform sample-exactly (the inter-turn gaps are runs of exact zeros);
  * the other speaker (the callee) is re-synthesised, turn by turn, with a different voice of
    the same gender, at the turn's original rate/pitch (so the emotion styling is kept);
  * the call is reassembled with the same gaps, and every timing that derives from the
    waveform is re-measured.

Nothing is deleted: the original flac + audio_meta go to <release>/_backup_same_voice/ first.
Per call it is idempotent (a fixed audio_meta carries "voice_fix"). `--records` then rewrites
index.jsonl and annotations/calls.jsonl of each split from the fixed audio_metas (originals
backed up), and updates meta/stats.json audio_hours.

    python scripts/fix_same_voice.py --lang ko --limit 4            # trial
    python scripts/fix_same_voice.py --lang ko                      # all affected calls
    python scripts/fix_same_voice.py --lang ko --records            # then the jsonl files
"""
import argparse, json, os, random, shutil, sys, tempfile, time, traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import synth_audio as S

REL = "/media/mainNAS/DATASET/SAFECallAlign"
BAK = os.path.join(REL, "_backup_same_voice")
SPLITS = ("train", "val", "test", "test_unseen")
SR = S.SR

# Voices the callee may be moved to, per language and gender (never the caller's voice).
# Filled from the intelligibility test; see ALT_NOTE in the run log.
ALT = {
 "en": {"male": ["en-US-GuyNeural", "en-GB-RyanNeural", "en-AU-WilliamNeural"],
        "female": ["en-US-JennyNeural", "en-GB-SoniaNeural", "en-AU-NatashaNeural"]},
 "zh": {"male": ["zh-CN-YunxiNeural", "zh-CN-YunjianNeural", "zh-CN-YunyangNeural"],
        "female": ["zh-CN-XiaoxiaoNeural", "zh-CN-XiaoyiNeural"]},
 "ko": {"male": ["ko-KR-InJoonNeural", "ko-KR-HyunsuMultilingualNeural"],
        "female": ["en-US-EmmaMultilingualNeural", "en-US-AvaMultilingualNeural",
                   "pt-BR-ThalitaMultilingualNeural"]},
 "hi": {"male": ["en-US-BrianMultilingualNeural", "en-AU-WilliamMultilingualNeural"],
        "female": ["pt-BR-ThalitaMultilingualNeural", "en-US-EmmaMultilingualNeural"]},
 "hi-en": {"male": ["en-IN-PrabhatNeural"], "female": ["en-IN-NeerjaNeural"]},
}
# Used only when every ALT voice is refused for a call (en-IN-Prabhat is unreliable on
# some Hinglish turns). hi-en M: Brian/William word error 69.5/- vs native Madhur 57.
FALLBACK = {"hi-en": {"male": ["en-US-BrianMultilingualNeural", "en-AU-WilliamMultilingualNeural"],
                      "female": ["en-US-EmmaMultilingualNeural"]}}
# 2026-12-16 Whisper-large-v3 character error, 8 real turns each (native voice in brackets):
# ko F Emma 1.8 Ava 2.1 Thalita 2.0 [SunHi 2.0]; ko M Hyunsu 0.8 [InJoon 0.8];
# hi F Thalita 4.3 Emma 5.8 [Swara 5.1] (Ava 10.5, Neerja 86 rejected);
# hi M Brian 1.4 William 1.6 [Madhur 3.3] (Prabhat 92 rejected);
# hi-en (Roman script, word error, high for every voice): F Neerja 74 [Swara 74],
# M Prabhat 45 [Madhur 57]; the multilingual voices 66-76.


def same_voice(meta):
    return meta["speakers"]["caller"]["voice_id"] == meta["speakers"]["callee"]["voice_id"]


def pick(lang, gender, avoid, pair_id):
    pool = [v for v in (ALT[lang].get(gender) or []) if v != avoid]
    if not pool:
        raise RuntimeError(f"no alternative voice for {lang}/{gender}")
    return pool[random.Random(pair_id).randrange(len(pool))]     # twins get the same voice


def cut_turns(x, turns):
    """Sample-exact clips of each turn of an assembled call, or raise."""
    clips, s = [], 0
    for i, t in enumerate(turns):
        d = t["duration_ms"]
        nxt = turns[i + 1] if i + 1 < len(turns) else None
        if nxt is None:
            e = len(x)
            if not (16 * d <= e - s <= 16 * d + 15):
                raise ValueError(f"last turn length {e - s} vs {d} ms")
        else:
            G = int(SR * nxt["gap_before_ms"] / 1000)
            e = None
            for L in range(16 * d, 16 * d + 16):
                seg = x[s + L: s + L + G]
                if len(seg) == G and not seg.any():
                    e = s + L
                    break
            if e is None:
                raise ValueError(f"turn {i}: no gap of {G} zeros after {d} ms")
        clips.append(x[s:e])
        if nxt is not None:
            s = e + int(SR * nxt["gap_before_ms"] / 1000)
    return clips


def fix_call(lang, split, var, stem, dry=False):
    adir = os.path.join(REL, lang, split, var)
    mpath = os.path.join(adir, "audio_meta", stem + ".json")
    apath = os.path.join(adir, "audio", stem + ".flac")
    meta = json.load(open(mpath, encoding="utf-8"))
    if meta.get("voice_fix"):
        return "already"
    if not same_voice(meta):
        return "not_same"
    who = "callee"
    other = "caller"
    g = meta["speakers"][who]["gender"] or "male"
    old_v = meta["speakers"][who]["voice_id"]
    avoid = meta["speakers"][other]["voice_id"]
    first = pick(lang, g, avoid, meta["pair_id"])
    # a voice the service keeps refusing for this call's text: the WHOLE side moves on to
    # the next voice (one call never mixes two voices for one speaker)
    cands = [first] + [v for v in (ALT[lang].get(g) or []) + (FALLBACK.get(lang, {}).get(g) or [])
                       if v not in (first, avoid)]
    new_v = cands[0]
    x, sr = sf.read(apath, dtype="float32")
    assert sr == SR and x.ndim == 1
    turns = meta["turns"]
    clips = cut_turns(x, turns)                          # validates the layout first
    scaled = meta["audio"]["peak_dbfs"] > -0.2           # was normalised on assembly
    if dry:
        return f"ok {who} {old_v} -> {new_v} scaled={scaled}"

    jobs = [(i, t) for i, t in enumerate(turns) if t["speaker"] == who]
    for k, new_v in enumerate(cands):
        try:
            with tempfile.TemporaryDirectory() as td:
                with ThreadPoolExecutor(max_workers=8) as ex:
                    futs = {i: ex.submit(S.synth_turn, t["text"], new_v, int(t["rate_pct"]),
                                         int(t["pitch_hz"]), os.path.join(td, f"{i}.mp3"))
                            for i, t in jobs}
                new = {i: f.result() for i, f in futs.items()}
            break
        except Exception:
            if k == len(cands) - 1:
                raise                                    # call left untouched

    pieces, out_turns, cur = [], [], 0
    for i, t in enumerate(turns):
        gb = t["gap_before_ms"]
        if i:
            pieces.append(np.zeros(int(SR * gb / 1000), dtype="float32"))
            cur += gb
        if i in new:
            c, tries = new[i]
        else:
            c, tries = clips[i], t.get("retries", 0)
        dur = int(1000 * len(c) / SR)
        nt = dict(t)
        nt.update({"voice_id": new_v if i in new else t["voice_id"], "start_ms": cur,
                   "end_ms": cur + dur, "duration_ms": dur,
                   "drift_ms": dur - t["est_ms"] if t.get("est_ms") is not None else None})
        if i in new:
            nt["retries"] = tries
        out_turns.append(nt)
        pieces.append(c)
        cur += dur
    full = np.concatenate(pieces)
    peak = float(np.max(np.abs(full))) or 1.0
    if peak > 0.99:
        full = full * (0.99 / peak)
        peak = 0.99

    # back up the originals (never overwritten if a backup already exists)
    for src, sub in ((apath, "audio"), (mpath, "audio_meta")):
        dst = os.path.join(BAK, lang, split, var, sub, os.path.basename(src))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
            assert os.path.getsize(dst) == os.path.getsize(src)

    tmp_a = apath + ".tmp.flac"
    sf.write(tmp_a, full, SR, format="FLAC")
    chk, _ = sf.read(tmp_a, dtype="float32")
    assert len(chk) == len(full)
    meta["speakers"][who]["voice_id"] = new_v
    meta["turns"] = out_turns
    meta["audio"]["duration_ms"] = int(1000 * len(full) / SR)
    meta["audio"]["peak_dbfs"] = round(20 * np.log10(max(peak, 1e-9)), 2)
    fork = meta["anchors"]["T_c"]["turn"] if meta.get("anchors", {}).get("T_c") else None
    if fork is not None and fork < len(out_turns):
        meta["anchors"]["T_c"]["start_ms"] = out_turns[fork]["start_ms"]
    meta["checks"]["no_clipping"] = True
    meta["checks"]["all_turns_rendered"] = len(out_turns) == len(turns)
    meta["voice_fix"] = {"date": time.strftime("%Y-%m-%d"), "speaker": who,
                         "old_voice": old_v, "new_voice": new_v,
                         "kept_speaker_audio": "original samples, cut from the old waveform",
                         "old_scaled_on_assembly": scaled,
                         "fallback_voice": new_v != first}
    tmp_m = mpath + ".tmp"
    with open(tmp_m, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    os.replace(tmp_a, apath)                 # audio first, meta (the done-marker) last
    os.replace(tmp_m, mpath)
    return f"fixed {who} {old_v} -> {new_v}"


def stem_of(rec):
    return os.path.splitext(os.path.basename(rec["audio"]))[0]


def run_calls(a):
    todo = []
    for sp in SPLITS:
        for line in open(os.path.join(REL, a.lang, sp, "index.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            todo.append((sp, r["variant"], stem_of(r)))
    log = open(os.path.join(BAK, f"fix_{a.lang}.log"), "a", encoding="utf-8")
    n, stats = 0, {}

    def one(job):
        sp, var, stem = job
        try:
            return job, fix_call(a.lang, sp, var, stem, dry=a.dry)
        except Exception as e:
            return job, f"FAIL {type(e).__name__}: {e}"

    picked = []
    for job in todo:
        sp, var, stem = job
        m = json.load(open(os.path.join(REL, a.lang, sp, var, "audio_meta", stem + ".json"),
                           encoding="utf-8"))
        if same_voice(m) and not m.get("voice_fix"):
            picked.append(job)
    if a.reverse:                 # a helper beside a forward run: from the end, and it
        picked = picked[::-1]     # stops where it meets calls the forward run has done
    if a.limit:
        picked = picked[: a.limit]
    print(f"[fix] {a.lang}: {len(picked)} calls to fix (of {len(todo)})", flush=True)
    met = [False]

    def one_r(job):
        if met[0]:
            return job, "skipped (met the forward run)"
        r = one(job)
        if r[1] == "already":
            met[0] = True
        return r

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for job, res in ex.map(one_r if a.reverse else one, picked):
            n += 1
            k = res.split()[0]
            stats[k] = stats.get(k, 0) + 1
            line = f"{time.strftime('%H:%M:%S')} {job[0]}/{job[1]}/{job[2]}: {res}"
            log.write(line + "\n"); log.flush()
            if k != "fixed" or n % 100 == 0 or a.limit:
                print(line, f"[{n}/{len(picked)}]", flush=True)
    print(f"[fix] {a.lang} done: {stats}", flush=True)


def run_records(a):
    """Bring index.jsonl and annotations/calls.jsonl in line with audio_meta (= the audio).
    calls.jsonl: re-voiced calls only (its text always equals the audio's; asserted).
    index.jsonl: EVERY call. In en/ko/zh the 2026-12-04 build left index.jsonl with stale turn text and
    timings for ~4,300 calls whose turns were repaired and re-rendered (audio, audio_meta, dialogues and
    calls.jsonl were updated, index.jsonl was not); its turn text is re-synced from audio_meta, which the
    dialogues file must equal (asserted)."""
    dlg_text = {}
    for sp_ in SPLITS:
        for var in ("fraud", "benign"):
            for l in open(os.path.join(REL, a.lang, sp_, "dialogues", f"{var}.jsonl"), encoding="utf-8"):
                d = json.loads(l); dlg_text[(d["pair_id"], d.get("variant", var))] = [t["text"] for t in d["turns"]]
    tot_ms = 0
    for sp in SPLITS:
        base = os.path.join(REL, a.lang, sp)
        metas = {}
        for var in ("fraud", "benign"):
            md = os.path.join(base, var, "audio_meta")
            for f in os.listdir(md):
                if f.endswith(".json"):
                    m = json.load(open(os.path.join(md, f), encoding="utf-8"))
                    tot_ms += m["audio"]["duration_ms"]
                    metas[(m["pair_id"], m["variant"])] = m
        for rel in ("index.jsonl", "annotations/calls.jsonl"):
            p = os.path.join(base, rel)
            rows = [json.loads(l) for l in open(p, encoding="utf-8")]
            ch = 0; text_synced = 0
            for r in rows:
                m = metas[(r["pair_id"], r["variant"])]
                if rel != "index.jsonl" and not (m.get("voice_fix") or m.get("turn_repair")):
                    continue
                mt = m["turns"]
                assert len(mt) == len(r["turns"]) == r.get("n_turns", len(mt))
                before = json.dumps(r, sort_keys=True)
                if rel == "index.jsonl":
                    assert dlg_text[(r["pair_id"], r["variant"])] == [u["text"] for u in mt], (r["pair_id"], "dialogues != audio")
                for t, u in zip(r["turns"], mt):
                    assert t["index"] == u["index"] and t["speaker"] == u["speaker"]
                    if t["text"] != u["text"]:
                        assert rel == "index.jsonl", (r["pair_id"], "calls.jsonl text != audio")
                        t["text"] = u["text"]; text_synced += 1
                    for k in ("voice_id", "start_ms", "end_ms", "duration_ms", "gap_before_ms"):
                        if k in t:
                            t[k] = u[k]
                if rel == "index.jsonl":
                    r["duration_ms"] = m["audio"]["duration_ms"]
                else:
                    r["audio"]["duration_ms"] = m["audio"]["duration_ms"]
                    r["audio"]["peak_dbfs"] = m["audio"]["peak_dbfs"]
                for an in (r.get("anchors") or {}).values():
                    if isinstance(an, dict) and an.get("start_ms") is not None and an.get("turn") is not None:
                        an["start_ms"] = mt[an["turn"]]["start_ms"]
                ch += json.dumps(r, sort_keys=True) != before
            if ch:
                dst = os.path.join(BAK, a.lang, sp, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if not os.path.exists(dst):
                    shutil.copy2(p, dst)
                tmp = p + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                os.replace(tmp, p)
            print(f"[records] {a.lang}/{sp}/{rel}: {ch} rows updated, {text_synced} turn texts re-synced", flush=True)
    sp = os.path.join(REL, a.lang, "meta", "stats.json")
    st = json.load(open(sp, encoding="utf-8"))
    new_h = round(tot_ms / 3.6e6, 1)
    if st.get("audio_hours") != new_h:
        dst = os.path.join(BAK, a.lang, "meta", "stats.json")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            shutil.copy2(sp, dst)
        print(f"[records] {a.lang} audio_hours {st.get('audio_hours')} -> {new_h}", flush=True)
        st["audio_hours"] = new_h
        with open(sp + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(st, fh, ensure_ascii=False, indent=2)
        os.replace(sp + ".tmp", sp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3, help="calls in parallel (8 turns each)")
    ap.add_argument("--dry", action="store_true", help="only check the waveform can be cut")
    ap.add_argument("--records", action="store_true")
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    os.makedirs(BAK, exist_ok=True)
    if a.records:
        run_records(a)
    else:
        run_calls(a)


if __name__ == "__main__":
    main()
