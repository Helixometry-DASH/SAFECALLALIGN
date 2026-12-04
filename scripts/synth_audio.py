# -*- coding: utf-8 -*-
"""Stage 6 — render a dialogue to audio, one turn at a time.

PER TURN, not per call. A dialogue TTS that renders a whole conversation as one waveform
gives no reliable turn boundaries, and T_s / T_c / T_h are expressed in those boundaries,
so the anchors would have nothing to point at. Each turn is synthesised alone, measured,
and the call is assembled from the clips with an explicit silence between them.

The backend is swappable. `edge` is Microsoft's neural voices: it is the only thing that
covers all ten languages out of the box - Indonesian and Vietnamese rule out XTTS-v2 -
but it is an EXTERNAL service and its output carries usage terms, so it is for the pilot.
A local backend (XTTS-v2 + IndicF5 for hi/hi-en) goes behind the same interface for the
full run.

    python scripts/synth_audio.py --langs en hi --limit 2 --out Final/audio_pilot
"""
import argparse, asyncio, collections, json, os, random, subprocess, sys
import tempfile, threading, time

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
SR = 16000        # telephony band; these are phone calls

# Turn-taking silence. A fixed gap makes every call sound metronomic, and the corpus
# already carries a per-call `pace`, so it is used.
GAP_MS = {"slow": 520, "moderate": 380, "fast": 240}

# edge-tts voices. hi-en uses the HINDI voices and ko-en the KOREAN ones: the text is
# code-switched, and the matrix language is what the listener hears.
#
# Diversity is poor for hi/id/vi - one voice per gender - so every call in those
# languages would use the same two speakers, which is a confound. Per-call pitch and rate
# jitter below is a stopgap; real diversity needs a cloning model and a speaker bank.
EDGE = {
 "en":    {"male": ["en-US-GuyNeural", "en-GB-RyanNeural", "en-AU-WilliamNeural"],
           "female": ["en-US-JennyNeural", "en-GB-SoniaNeural", "en-AU-NatashaNeural"]},
 "zh":    {"male": ["zh-CN-YunxiNeural", "zh-CN-YunjianNeural"],
           "female": ["zh-CN-XiaoxiaoNeural", "zh-CN-XiaoyiNeural"]},
 "ko":    {"male": ["ko-KR-InJoonNeural"], "female": ["ko-KR-SunHiNeural"]},
 "ko-en": {"male": ["ko-KR-InJoonNeural"], "female": ["ko-KR-SunHiNeural"]},
 "hi":    {"male": ["hi-IN-MadhurNeural"], "female": ["hi-IN-SwaraNeural"]},
 "hi-en": {"male": ["hi-IN-MadhurNeural"], "female": ["hi-IN-SwaraNeural"]},
 "id":    {"male": ["id-ID-ArdiNeural"], "female": ["id-ID-GadisNeural"]},
 "es":    {"male": ["es-ES-AlvaroNeural"], "female": ["es-ES-ElviraNeural", "es-ES-XimenaNeural"]},
 "vi":    {"male": ["vi-VN-NamMinhNeural"], "female": ["vi-VN-HoaiMyNeural"]},
 "pt":    {"male": ["pt-BR-AntonioNeural"], "female": ["pt-BR-FranciscaNeural"]},
}

# The corpus labels every turn with an emotion. edge-tts has no emotion control, so it is
# approximated by rate and pitch - crude, and recorded in the manifest as such so a later
# backend can do it properly.
EMOTION = {
 "professional": (0, 0), "neutral": (0, 0), "urgent": (+12, +3), "fearful": (+6, +6),
 "suspicious": (-6, -2), "confused": (-8, 0), "angry": (+8, -4), "relieved": (-6, +2),
 "surprised": (+4, +8), "sad": (-12, -4),
}


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def mp3_to_pcm(path):
    """Decode to float32 mono at SR. edge-tts only emits mp3."""
    out = path + ".wav"
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", path,
                    "-ar", str(SR), "-ac", "1", out], check=True)
    x, sr = sf.read(out, dtype="float32")
    os.unlink(out)
    assert sr == SR, sr
    return x


# A shared, deliberately spaced queue onto the service.
#
# Concurrency alone was bursty: 3 calls x 8 turn-threads put two dozen requests on the
# wire at once, and the endpoint answered a rising share of them with NoAudioReceived -
# 4% of calls, then 6%, then 13.5%, with throughput falling 37 -> 27 calls/min as it went.
# Retrying a refusal treats the symptom. Spacing every request by a fixed minimum keeps
# the average rate the same while removing the bursts that provoke the throttling, which
# is also simply the polite way to use somebody else's free endpoint.
_PACE_LOCK = threading.Lock()
_PACE = {"min_interval": 0.15, "next_at": 0.0}


def pace():
    """Block until this thread's turn to call the service."""
    with _PACE_LOCK:
        now = time.monotonic()
        wait = max(0.0, _PACE["next_at"] - now)
        _PACE["next_at"] = max(now, _PACE["next_at"]) + _PACE["min_interval"]
    if wait:
        time.sleep(wait)


async def edge_say(text, voice, rate, pitch, dst, timeout=90):
    import edge_tts
    c = edge_tts.Communicate(text, voice,
                             rate=f"{rate:+d}%", pitch=f"{pitch:+d}Hz")
    # A stuck websocket otherwise waits for ever: one run sat 14 hours on two calls.
    await asyncio.wait_for(c.save(dst), timeout=timeout)


def synth_turn(text, voice, rate, pitch, tmp, tries=4):
    """Render one turn, retrying a transient refusal.

    The service answers NoAudioReceived now and again - 19 of the first 458 calls, 4.1%,
    and always mid-call on a turn whose text is unremarkable. It is the endpoint under
    load rather than the parameters, so the same request put again usually succeeds. A
    call died entirely on one such turn before this.
    """
    last = None
    for k in range(tries):
        try:
            pace()
            asyncio.run(edge_say(text, voice, rate, pitch, tmp))
            x = mp3_to_pcm(tmp)
            if len(x):
                return x, k
            last = RuntimeError("empty waveform")
        except Exception as e:
            last = e
        time.sleep(1.5 * (k + 1))          # back off; the endpoint is shared
    raise last


def pick_voices(lang, rec, rng):
    """One voice per speaker, held for the whole call, drawn by the speaker's gender."""
    bank = EDGE[lang]
    out = {}
    for who in ("caller", "callee"):
        g = rec.get(who + "_gender") or "male"
        pool = bank.get(g) or bank["male"]
        vid = pool[rng.randrange(len(pool))]
        # jitter stands in for voice variety where the bank has only one voice
        out[who] = {"voice": vid,
                    "rate_base": rng.choice([-6, -3, 0, 3, 6]),
                    "pitch_base": rng.choice([-8, -4, 0, 4, 8])}
    return out


def render(rec, lang, outdir, rng, keep_clips=False):
    pid, var = rec["pair_id"], rec["variant"]
    stem = f"{pid}__{var}"
    tdir = os.path.join(outdir, "turns")
    if keep_clips:
        os.makedirs(tdir, exist_ok=True)
    gap = GAP_MS.get(rec.get("pace") or "moderate", 380)
    voices = pick_voices(lang, rec, rng)

    sys.path.insert(0, HERE)
    from speech_time import est_seconds

    pieces, turns, cursor = [], [], 0
    with tempfile.TemporaryDirectory() as td:
        plan = []
        for i, t in enumerate(rec["turns"]):
            who = t["speaker"]
            v = voices[who]
            emo = t.get("emotion") or "neutral"
            dr, dp = EMOTION.get(emo, (0, 0))
            plan.append((i, who, v, emo,
                         max(-40, min(40, v["rate_base"] + dr)),
                         max(-40, min(40, v["pitch_base"] + dp)),
                         os.path.join(td, f"{i}.mp3")))

        # every turn is its own network round trip, so they go out together
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(8, len(plan) or 1)) as ex:
            futs = {i: ex.submit(synth_turn, rec["turns"][i]["text"], v["voice"], rt, pt, tmp)
                    for (i, who, v, emo, rt, pt, tmp) in plan}
        waves, retried = {}, {}
        for i, f in futs.items():
            try:
                waves[i], retried[i] = f.result()
            except Exception as e:                      # one turn must not kill a call
                return None, f"turn {i}: {type(e).__name__}: {e}"

        for (i, who, v, emo, rate, pitch, tmp) in plan:
            x = waves[i]
            t = rec["turns"][i]          # NOT the leftover `t` from building plan
            if keep_clips:
                clip = os.path.join(tdir, f"{stem}__t{i:02d}.flac")
                sf.write(clip, x, SR, format="FLAC")
            else:
                clip = None
            gb = 0 if i == 0 else gap
            if gb:
                pieces.append(np.zeros(int(SR * gb / 1000), dtype="float32"))
            cursor += gb
            dur = int(1000 * len(x) / SR)
            est = int(1000 * est_seconds([t]))
            turns.append({"index": i, "speaker": who, "voice_id": v["voice"],
                          "text": t["text"], "emotion": emo,
                          "start_ms": cursor, "end_ms": cursor + dur,
                          "duration_ms": dur, "gap_before_ms": gb,
                          "clip": os.path.relpath(clip, outdir) if clip else None,
                          "est_ms": est, "drift_ms": dur - est,
                          "rate_pct": rate, "pitch_hz": pitch,
                          "retries": retried.get(i, 0)})
            pieces.append(x)
            cursor += dur

    full = np.concatenate(pieces) if pieces else np.zeros(1, dtype="float32")
    peak = float(np.max(np.abs(full))) or 1.0
    if peak > 0.99:                                     # avoid clipping on assembly
        full = full * (0.99 / peak)
    apath = os.path.join(outdir, f"{stem}.flac")
    sf.write(apath, full, SR, format="FLAC")

    fork = rec["divergence_turn"]
    man = {
      "pair_id": pid, "variant": var, "language": lang,
      "audio": {"path": os.path.basename(apath), "sample_rate": SR, "channels": 1,
                "duration_ms": int(1000 * len(full) / SR), "codec": "flac",
                "peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 2)},
      "speakers": {who: {"name": rec.get(who + "_name"),
                         "gender": rec.get(who + "_gender"),
                         "role_spoken": rec.get("caller_role_spoken") if who == "caller" else None,
                         "voice_id": voices[who]["voice"], "tts_model": "edge-tts/neural",
                         "reference_audio": None,
                         "rate_base_pct": voices[who]["rate_base"],
                         "pitch_base_hz": voices[who]["pitch_base"]}
                   for who in ("caller", "callee")},
      "pace": rec.get("pace"), "turn_gap_ms": gap,
      "turns": turns,
      "anchors": {"T_c": {"turn": fork, "start_ms": turns[fork]["start_ms"] if fork < len(turns) else None},
                  "T_s": None, "T_h": None},
      "source": {k: rec.get(k) for k in ("fraud_type", "requested_action",
                                         "compliance_level", "impersonated_entity")},
      "checks": {"all_turns_rendered": len(turns) == len(rec["turns"]),
                 "no_clipping": peak <= 0.99,
                 "emotion_is": "approximated by rate/pitch; edge-tts has no emotion control",
                 "timings_are": "MEASURED from the rendered audio"},
    }
    with open(os.path.join(outdir, f"{stem}.json"), "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=2)
    return man, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default="en zh ko hi id es vi pt hi-en ko-en".split())
    ap.add_argument("--limit", type=int, default=20, help="PAIRS per language")
    ap.add_argument("--src", default="Final")
    ap.add_argument("--out", default="Final/audio_pilot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6, help="calls rendered at once")
    ap.add_argument("--keep-clips", action="store_true",
                    help="also write each turn as its own file. Off by default: the "
                         "clips duplicate the assembled call and tripled the English "
                         "set's footprint, while the manifest already carries every "
                         "turn's measured start_ms and end_ms.")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--min-interval-ms", type=int, default=150,
                    help="smallest gap between two requests to the service, across all "
                         "threads. 150 ms is ~6.7/s, which the endpoint sustained without "
                         "refusals; raise it if NoAudioReceived reappears.")
    ap.add_argument("--only-missing", action="store_true",
                    help="render only calls that have no .flac yet, to fill the gaps a "
                         "transient service refusal left behind")
    args = ap.parse_args()
    _PACE["min_interval"] = args.min_interval_ms / 1000.0
    print(f"[synth] pacing: one request every {args.min_interval_ms} ms "
          f"(~{1000/args.min_interval_ms:.1f}/s) across {args.jobs} calls", flush=True)

    for lang in args.langs:
        pairs = collections.defaultdict(dict)
        for l in open(os.path.join(args.src, f"{lang}.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            pairs[r["pair_id"]][r["variant"]] = r
        ids = sorted(pairs)[args.offset:]
        if args.limit:
            ids = ids[:args.limit]
        outdir = os.path.join(args.out, lang)
        os.makedirs(outdir, exist_ok=True)
        rng = random.Random(f"{args.seed}:{lang}")
        ok = fail = 0
        secs = 0.0
        drift = []
        jobs = [(pid, var, pairs[pid][var]) for pid in ids
                for var in ("fraud", "benign") if var in pairs[pid]]
        if args.only_missing:
            jobs = [(pid, var, rec) for pid, var, rec in jobs
                    if not os.path.exists(os.path.join(outdir, f"{pid}__{var}.flac"))]
            print(f"[synth] {lang}: {len(jobs)} calls still without audio", flush=True)
        # a per-call rng, drawn up front, so the voice assignment does not depend on
        # the order the threads happen to finish in
        seeds = {(pid, var): random.Random(f"{args.seed}:{lang}:{pid}:{var}")
                 for pid, var, _ in jobs}
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futs = {ex.submit(render, rec, lang, outdir, seeds[(pid, var)],
                              args.keep_clips): (pid, var) for pid, var, rec in jobs}
            for fut in as_completed(futs):
                pid, var = futs[fut]
                try:
                    man, err = fut.result()
                except Exception as e:
                    man, err = None, f"{type(e).__name__}: {e}"
                if err:
                    fail += 1
                    print(f"[synth] {lang} {pid} {var}: FAILED {err}", flush=True)
                    continue
                ok += 1
                secs += man["audio"]["duration_ms"] / 1000
                drift += [t["drift_ms"] for t in man["turns"]]
        md = int(np.median(drift)) if drift else 0
        print(f"[synth] {lang:6} {ok:4} calls  {fail} failed  {secs/60:6.1f} min  "
              f"median turn drift {md:+d} ms (measured - estimated)", flush=True)


if __name__ == "__main__":
    main()
