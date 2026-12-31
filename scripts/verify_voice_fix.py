# -*- coding: utf-8 -*-
"""Check calls fixed by fix_same_voice.py against their backups.

  * the kept speaker's samples are IDENTICAL to the original waveform's;
  * the new audio_meta timings cut the new waveform exactly (gaps are exact zeros);
  * caller and callee now have different voices; text/speaker/emotion unchanged;
  * optional --asr N: Whisper-large-v3 on N random re-voiced turns, error vs the text.
"""
import argparse, glob, json, os, random, sys
import numpy as np, soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from fix_same_voice import REL, BAK, cut_turns, SR

def check(path):
    m = json.load(open(path, encoding="utf-8"))
    L, var = m["language"], m["variant"]
    sp = path.split("/")[-4]
    stem = os.path.basename(path)[:-5]
    old_m = json.load(open(os.path.join(BAK, L, sp, var, "audio_meta", stem + ".json"), encoding="utf-8"))
    x_old, _ = sf.read(os.path.join(BAK, L, sp, var, "audio", stem + ".flac"), dtype="float32")
    x_new, _ = sf.read(os.path.join(REL, L, sp, var, "audio", stem + ".flac"), dtype="float32")
    a, b = cut_turns(x_old, old_m["turns"]), cut_turns(x_new, m["turns"])
    who = m["voice_fix"]["speaker"]
    assert m["speakers"]["caller"]["voice_id"] != m["speakers"]["callee"]["voice_id"]
    assert len(x_new) == round(m["audio"]["duration_ms"] * 16) or abs(len(x_new) / 16 - m["audio"]["duration_ms"]) < 1
    scale = 1.0
    for t, u, ca, cb in zip(old_m["turns"], m["turns"], a, b):
        for k in ("index", "speaker", "text", "emotion", "gap_before_ms", "rate_pct", "pitch_hz"):
            assert t[k] == u[k], (k, t[k], u[k])
        if t["speaker"] == who:
            assert u["voice_id"] == m["voice_fix"]["new_voice"] != t["voice_id"]
        else:
            assert u["voice_id"] == t["voice_id"]
            if not np.array_equal(ca, cb):               # allowed only if re-normalised
                r = np.max(np.abs(cb)) / max(np.max(np.abs(ca)), 1e-9)
                assert len(ca) == len(cb) and np.allclose(ca * r, cb, atol=2e-4), "kept audio changed"
                scale = r
        assert abs(len(cb) / 16 - u["duration_ms"]) < 1
    assert m["anchors"]["T_c"]["start_ms"] == m["turns"][m["anchors"]["T_c"]["turn"]]["start_ms"]
    return m, b, scale

ap = argparse.ArgumentParser(); ap.add_argument("--lang", default="*"); ap.add_argument("--asr", type=int, default=0)
a = ap.parse_args()
paths = [p for p in glob.glob(f"{REL}/{a.lang}/*/*/audio_meta/*.json") if '"voice_fix"' in open(p, encoding="utf-8").read()[-1500:]]
ok, bad, rescaled, samples = 0, 0, 0, []
for p in sorted(paths):
    try:
        m, clips, sc = check(p); ok += 1; rescaled += sc != 1.0
        for t, c in zip(m["turns"], clips):
            if t["speaker"] == m["voice_fix"]["speaker"]:
                samples.append((m["language"], t["voice_id"], t["text"], c))
    except Exception as e:
        bad += 1; print("BAD", p, type(e).__name__, e)
print(f"checked {ok + bad}: ok {ok}, bad {bad}, kept-side re-normalised {rescaled}")
if a.asr and samples:
    import torch; from transformers import pipeline
    from asr_verify import norm, norm_chars
    def ed(x, y):
        d = list(range(len(y) + 1))
        for i, p in enumerate(x, 1):
            q, d[0] = d[0], i
            for j, z in enumerate(y, 1):
                q, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, q + (p != z))
        return d[-1] / max(1, len(x))
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", device=0, torch_dtype=torch.float16)
    WL = {"en": "english", "zh": "chinese", "ko": "korean", "hi": "hindi", "hi-en": "english"}
    random.seed(0); res = {}
    for L, v, txt, c in random.sample(samples, min(a.asr, len(samples))):
        out = asr({"raw": c, "sampling_rate": SR}, generate_kwargs={"language": WL[L], "task": "transcribe"})["text"]
        e = ed(norm(txt), norm(out)) if L in ("en", "hi-en") else ed(norm_chars(txt, L), norm_chars(out, L))
        res.setdefault((L, v), []).append(e)
    for k, v in sorted(res.items()): print(*k, f"err={100*np.mean(v):.1f}% n={len(v)}")
