# -*- coding: utf-8 -*-
"""Hinglish audio check: does each rendered turn belong to ITS line?

Whisper cannot transcribe Roman-script Hinglish faithfully (with the English hint it
translates, with the Hindi hint it writes Devanagari), so absolute word overlap is not
meaningful. What the check exists for - catching audio that says a DIFFERENT line - is
tested directly: the transcript of a turn must overlap its own text more than the text of
any other turn in the same call (names, numbers, English words and shared Hindi words carry
it). Reported: share of sampled turns matched to their own line.
"""
import argparse, glob, json, os, random, sys
import soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asr_verify import overlap

ap = argparse.ArgumentParser()
ap.add_argument("--audio", default="out/verification/audio/hi-en")
ap.add_argument("--calls", type=int, default=60)
ap.add_argument("--turns", type=int, default=4)
ap.add_argument("--model", default="openai/whisper-large-v3-turbo")
a = ap.parse_args()
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model=a.model, device=0)
rng = random.Random(0)
mans = sorted(glob.glob(os.path.join(a.audio, "*.json")))
ok = n = 0; bad = []
for mp in rng.sample(mans, min(a.calls, len(mans))):
    m = json.load(open(mp, encoding="utf-8"))
    x, sr = sf.read(os.path.join(a.audio, m["audio"]["path"]), dtype="float32")
    for i in sorted(rng.sample(range(len(m["turns"])), min(a.turns, len(m["turns"])))):
        t = m["turns"][i]
        seg = x[int(t["start_ms"] * sr / 1000):int(t["end_ms"] * sr / 1000)]
        if len(seg) < sr // 4:
            continue
        kw = {"generate_kwargs": {"language": "english", "task": "transcribe"}}
        if len(seg) > 30 * sr:
            kw["return_timestamps"] = True
        got = asr({"array": seg, "sampling_rate": sr}, **kw)["text"]
        sc = [overlap(u["text"], got, "en") for u in m["turns"]]
        best = max(range(len(sc)), key=lambda j: sc[j])
        n += 1; ok += best == i or sc[best] == sc[i]
        if not (best == i or sc[best] == sc[i]):
            bad.append((m["pair_id"], m["variant"], i, best, round(sc[i], 2), round(sc[best], 2), got[:90]))
print(f"turns checked {n}; matched to their own line {ok} ({100 * ok / max(1, n):.1f}%)")
for b in bad[:10]:
    print("  MISMATCH", b)
