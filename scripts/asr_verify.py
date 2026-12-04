# -*- coding: utf-8 -*-
"""Transcribe rendered turns and check each one says what its manifest claims.

The only check that can catch a render which silently went wrong. No field inside a
manifest can: when every row carried the last turn's text, every internal check still
passed - all_turns_rendered was true, the durations were real, nothing was clipped - and
only reading the waveform back exposed it.

Scored per turn as the word-overlap between the transcript and the expected text, which
tolerates what ASR legitimately changes ("U.S. Bank" -> "US Bank", digits as words) while
still falling to near zero if the audio belongs to a different line.
"""
import argparse, glob, json, os, random, re, sys

import soundfile as sf

NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
       "six": "6", "seven": "7", "eight": "8", "nine": "9", "oh": "0"}


def norm(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    out = []
    for w in s.split():
        out.append(NUM.get(w, w))
    return out


# Chinese and Korean: whitespace does not delimit comparable units (zh has none; ASR
# re-spaces Korean freely), so both sides are compared as CHARACTERS - Hanzi, Hangul
# syllables, Latin letters and digits - with punctuation and spaces removed.
# Hindi too: Devanagari words are re-segmented and re-spelled freely by ASR, characters are
# stable. Hinglish is Roman-script text spoken by a Hindi voice: transcribed with the English
# hint so the transcript comes back in Latin letters, and scored as words.
CHAR_LANGS = {"zh", "ko", "hi"}
WHISPER_LANG = {"en": "english", "zh": "chinese", "ko": "korean", "hi": "hindi", "hi-en": "english"}


def norm_chars(s, lang=None):
    if lang == "zh":       # Whisper often writes Traditional for Mandarin; the text is Simplified
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import zhconv
        s = zhconv.convert(s, "zh-cn")
    return [c for c in s.lower() if c.isalnum()]


def overlap(a, b, lang="en"):
    """Share of the expected words (characters, for zh/ko) found in the transcript."""
    A, B = (norm_chars(a, lang), norm_chars(b, lang)) if lang in CHAR_LANGS else (norm(a), norm(b))
    if not A:
        return 1.0
    from collections import Counter
    ca, cb = Counter(A), Counter(B)
    hit = sum(min(n, cb.get(w, 0)) for w, n in ca.items())
    return hit / len(A)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--calls", type=int, default=30, help="calls to sample")
    ap.add_argument("--turns", type=int, default=4, help="turns per call")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--fail-below", type=float, default=0.5)
    ap.add_argument("--lang", default="en", help="en (word overlap) or zh/ko (characters)")
    a = ap.parse_args()

    import warnings
    warnings.filterwarnings("ignore")
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model=a.model, device=0)

    mans = sorted(glob.glob(os.path.join(a.audio, "*.json")))
    rng = random.Random(a.seed)
    rng.shuffle(mans)
    mans = mans[:a.calls]

    scores, bad = [], []
    for mp in mans:
        m = json.load(open(mp, encoding="utf-8"))
        wav = os.path.join(a.audio, m["audio"]["path"])
        if not os.path.exists(wav):
            continue
        x, sr = sf.read(wav, dtype="float32")
        idx = rng.sample(range(len(m["turns"])), min(a.turns, len(m["turns"])))
        for i in sorted(idx):
            t = m["turns"][i]
            seg = x[int(t["start_ms"] * sr / 1000):int(t["end_ms"] * sr / 1000)]
            if len(seg) < sr // 4:
                continue
            kw = ({"generate_kwargs": {"language": WHISPER_LANG[a.lang], "task": "transcribe"}}
                  if a.lang in WHISPER_LANG and a.lang != "en" else {})
            # a turn longer than 30 s needs Whisper's long-form mode (Hinglish turns run long)
            if len(seg) > 30 * sr:
                kw["return_timestamps"] = True
            got = asr({"array": seg, "sampling_rate": sr}, **kw)["text"]
            sc = overlap(t["text"], got, a.lang)
            scores.append(sc)
            if sc < a.fail_below:
                bad.append((m["pair_id"], m["variant"], i, round(sc, 2),
                            t["text"][:60], got.strip()[:60]))

    scores.sort()
    n = len(scores)
    print(f"\n{n} turns from {len(mans)} calls transcribed")
    if n:
        print(f"  mean overlap   {sum(scores)/n:.3f}")
        print(f"  median         {scores[n//2]:.3f}")
        print(f"  10th pct       {scores[n//10]:.3f}")
        print(f"  below {a.fail_below}      {len(bad)}  ({100*len(bad)/n:.1f}%)")
    for r in bad[:8]:
        print(f"  MISMATCH {r[0]} {r[1]} turn {r[2]} score {r[3]}")
        print(f"      expected: {r[4]}")
        print(f"      heard   : {r[5]}")


if __name__ == "__main__":
    main()
