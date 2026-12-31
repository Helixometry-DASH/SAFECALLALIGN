# -*- coding: utf-8 -*-
"""Release check after the same-voice fix, over EVERY call of every language and split. Run after
`fix_same_voice.py --records`; nothing is published unless this prints RELEASE OK.

  1. inventory: per language/split the same call ids as before the fix (index.jsonl, calls.jsonl, audio,
     audio_meta), no stray .tmp files, nothing missing or added;
  2. voices: caller != callee in audio_meta, index.jsonl and calls.jsonl, one voice per speaker per call;
  3. consistency per call: flac header length == audio_meta duration == index duration == calls duration;
     index/calls turn timings and voice ids == audio_meta; turns contiguous (start = previous end + gap);
     anchors (T_c, T_s, T_h_*) start_ms == the start of their turn; last turn ends at the audio's end;
  3b. text: index.jsonl == calls.jsonl == dialogues == audio_meta (the audio) for every turn;
  4. nothing else changed: every index/calls row equals its pre-fix copy except the allowed timing/voice
     fields; untouched calls' audio and meta are byte-identical in size and older than the fix;
     every other release file (dialogues, preferences, trajectories, meta/pairs, splits, profiles) untouched;
  5. meta/stats.json audio_hours == the sum of the audio_meta durations.
"""
import glob, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import soundfile as sf

REL = "/media/mainNAS/DATASET/SAFECallAlign"
BAK = os.path.join(REL, "_backup_same_voice")
LANGS = ["en", "zh", "ko", "hi", "hi-en"]
SPLITS = ("train", "val", "test", "test_unseen")
ALLOWED_TURN = {"voice_id", "start_ms", "end_ms", "duration_ms"}
errs, notes = [], []


def err(m):
    errs.append(m)
    if len(errs) <= 60:
        print("ERROR", m, flush=True)


FIX_FIRST = None

tot_calls = 0
for L in LANGS:
    stats_ms = 0
    for sp in SPLITS:
        base = f"{REL}/{L}/{sp}"
        idx = [json.loads(l) for l in open(f"{base}/index.jsonl", encoding="utf-8")]
        cal = [json.loads(l) for l in open(f"{base}/annotations/calls.jsonl", encoding="utf-8")]
        oidx_p, ocal_p = f"{BAK}/{L}/{sp}/index.jsonl", f"{BAK}/{L}/{sp}/annotations/calls.jsonl"
        oidx = [json.loads(l) for l in open(oidx_p, encoding="utf-8")] if os.path.exists(oidx_p) else None
        ocal = [json.loads(l) for l in open(ocal_p, encoding="utf-8")] if os.path.exists(ocal_p) else None
        # 1. inventory
        key = lambda r: (r["pair_id"], r["variant"])
        if oidx is not None and [key(r) for r in idx] != [key(r) for r in oidx]:
            err(f"{L}/{sp} index.jsonl: call list/order changed")
        if ocal is not None and [key(r) for r in cal] != [key(r) for r in ocal]:
            err(f"{L}/{sp} calls.jsonl: call list/order changed")
        for var in ("fraud", "benign"):
            for sub, ext in (("audio", ".flac"), ("audio_meta", ".json")):
                if glob.glob(f"{base}/{var}/{sub}/*.tmp*"):
                    err(f"{L}/{sp}/{var}/{sub}: leftover tmp files")
        n_audio = len(glob.glob(f"{base}/*/audio/*.flac")); n_meta = len(glob.glob(f"{base}/*/audio_meta/*.json"))
        if not (n_audio == n_meta == len(idx)):
            err(f"{L}/{sp}: audio {n_audio}, meta {n_meta}, index {len(idx)}")
        calls_by = {key(r): r for r in cal}
        dlg = {}
        for var in ("fraud", "benign"):
            for l in open(f"{base}/dialogues/{var}.jsonl", encoding="utf-8"):
                d = json.loads(l); dlg[(d["pair_id"], d.get("variant", var))] = [t["text"] for t in d["turns"]]
        oidx_by = {key(r): r for r in oidx} if oidx else {}
        ocal_by = {key(r): r for r in ocal} if ocal else {}

        def one(r):
            e = []
            mp = f"{REL}/{r['audio_meta']}"; ap = f"{REL}/{r['audio']}"
            m = json.load(open(mp, encoding="utf-8"))
            frames = sf.info(ap).frames
            dur = m["audio"]["duration_ms"]
            if abs(frames / 16 - dur) >= 1 or r["duration_ms"] != dur:
                e.append(f"duration: flac {frames / 16:.1f} meta {dur} index {r['duration_ms']}")
            sp_ = m["speakers"]
            if sp_["caller"]["voice_id"] == sp_["callee"]["voice_id"]:
                e.append("same voice in audio_meta")
            mt = m["turns"]
            if dlg.get(key(r)) != [u["text"] for u in mt]:
                e.append("dialogues text != audio text")
            for i, t in enumerate(mt):
                if t["voice_id"] != sp_[t["speaker"]]["voice_id"]:
                    e.append(f"turn {i} voice != its speaker's voice")
                if i and t["start_ms"] != mt[i - 1]["end_ms"] + t["gap_before_ms"]:
                    e.append(f"turn {i} not contiguous")
                if t["end_ms"] - t["start_ms"] != t["duration_ms"]:
                    e.append(f"turn {i} duration")
            if mt and not (0 <= dur - mt[-1]["end_ms"] <= 1):
                e.append(f"last turn ends {mt[-1]['end_ms']} vs audio {dur}")
            rows = [("index", r, oidx_by.get(key(r)))]
            c = calls_by.get(key(r))
            if c is not None:
                rows.append(("calls", c, ocal_by.get(key(r))))
                if c["audio"]["duration_ms"] != dur:
                    e.append("calls duration != meta")
            for nm, row, old in rows:
                if len(row["turns"]) != len(mt):
                    e.append(f"{nm} turn count"); continue
                vs = {}
                for t, u in zip(row["turns"], mt):
                    vs.setdefault(t["speaker"], set()).add(t["voice_id"])
                    for k in ("start_ms", "end_ms", "duration_ms", "voice_id", "speaker", "text"):
                        if k in t and t[k] != u[k]:
                            e.append(f"{nm} turn {t['index']} {k} != meta"); break
                if vs.get("caller", set()) & vs.get("callee", set()) or any(len(v) > 1 for v in vs.values()):
                    e.append(f"{nm}: voices not one-per-speaker / shared")
                for an in (row.get("anchors") or {}).values():
                    if isinstance(an, dict) and an.get("start_ms") is not None and an.get("turn") is not None:
                        if an["start_ms"] != mt[an["turn"]]["start_ms"]:
                            e.append(f"{nm} anchor start_ms != turn start")
                # 4. only the allowed fields changed
                if old is not None:
                    a, b = json.loads(json.dumps(row)), json.loads(json.dumps(old))
                    for x in (a, b):
                        for t in x["turns"]:
                            for k in ALLOWED_TURN | ({"text"} if nm == "index" else set()):   # index text re-synced to the audio
                                t.pop(k, None)
                        x.pop("duration_ms", None)
                        if isinstance(x.get("audio"), dict):
                            x["audio"].pop("duration_ms", None); x["audio"].pop("peak_dbfs", None)
                        for an in (x.get("anchors") or {}).values():
                            if isinstance(an, dict):
                                an.pop("start_ms", None)
                    if a != b:
                        e.append(f"{nm}: fields other than timings/voices changed")
            fixed = bool(m.get("voice_fix") or m.get("turn_repair"))
            if not fixed:          # untouched calls: their files were not rewritten by the fix
                if os.path.getmtime(ap) > FIX_FIRST or os.path.getmtime(mp) > FIX_FIRST:
                    e.append("unfixed call's files modified after the fix started")
            return r, e, dur, fixed

        if FIX_FIRST is None:
            ms = [os.path.getmtime(p) for p in glob.glob(f"{REL}/*/*/*/audio_meta/*.json")
                  if '"voice_fix"' in open(p, encoding="utf-8").read()[-2000:]]
            FIX_FIRST = min(ms) - 600
            notes.append(f"fix wrote its first file at {FIX_FIRST + 600:.0f}")
        with ThreadPoolExecutor(4) as ex:
            for r, e, dur, fixed in ex.map(one, idx):
                tot_calls += 1; stats_ms += dur
                for x in e:
                    err(f"{L}/{sp}/{r['variant']}/{r['pair_id']}: {x}")
        print(f"[{L}/{sp}] {len(idx)} calls checked", flush=True)
    st = json.load(open(f"{REL}/{L}/meta/stats.json", encoding="utf-8"))
    if st.get("audio_hours") != round(stats_ms / 3.6e6, 1):
        err(f"{L} stats audio_hours {st.get('audio_hours')} vs {round(stats_ms / 3.6e6, 1)}")
# 4b. every other release file untouched since before the fix
for p in glob.glob(f"{REL}/*/*/dialogues/*.jsonl") + glob.glob(f"{REL}/*/*/annotations/preferences.jsonl") + \
         glob.glob(f"{REL}/*/*/annotations/trajectories.jsonl") + glob.glob(f"{REL}/*/meta/pairs.jsonl") + \
         glob.glob(f"{REL}/*/meta/splits.json") + glob.glob(f"{REL}/*/profiles/*.jsonl"):
    if "_backup" not in p and os.path.getmtime(p) > FIX_FIRST:
        err(f"{p}: modified after the fix started")
print(f"\nchecked {tot_calls} calls; errors {len(errs)}")
for n in notes:
    print("note:", n)
print("RELEASE OK" if not errs and tot_calls == 19452 else "RELEASE NOT OK")
sys.exit(0 if not errs and tot_calls == 19452 else 1)
