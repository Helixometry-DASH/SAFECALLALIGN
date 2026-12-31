# -*- coding: utf-8 -*-
"""Speech quality of the released audio: ASR error rate (Whisper-large-v3) and UTMOS naturalness.

Per language, a seeded sample of calls (half fraud, half benign, all splits) is read from the
release (read-only), every turn is cut out at its measured start_ms/end_ms, transcribed with
Whisper-large-v3 (language forced), and scored with UTMOS22-strong.

Error rate is corpus-level: total edits / total reference units.
  en      WER on Whisper's English normalizer (standard practice)
  ko, zh  CER (characters, spaces and punctuation removed; zh hypothesis -> Simplified)
  hi      CER (and WER for reference)
  hi-en   Roman-script text spoken by a Hindi voice; Whisper writes Devanagari, so the
          hypothesis is romanized (ITRANS, loosened) before scoring -> indicative only.
"""
import argparse, glob, json, os, random, re, sys, time, unicodedata

import numpy as np, soundfile as sf, torch

REL = "/media/mainNAS/DATASET/SAFECallAlign"
WL = {"en": "english", "hi": "hindi", "hi-en": "hindi", "ko": "korean", "zh": "chinese"}


def ed(a, b):
    """Levenshtein distance between two token lists."""
    if not a: return len(b)
    if not b: return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def chars(s):
    return [c for c in s if c.isalnum()]


def loose_roman(s):
    """Roman Hinglish, loosened so spelling variants of the same sound match."""
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = s.replace("w", "v").replace("ph", "f").replace("sh", "s").replace("z", "j")
    s = re.sub(r"([a-z])h", r"\1", s)            # aspiration (bh/dh/kh) is spelled inconsistently
    s = re.sub(r"(.)\1+", r"\1", s)              # aa/ee/oo -> a/e/o
    s = s.replace("ee", "i").replace("oo", "u")
    return s.split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="en,ko,zh,hi,hi-en")
    ap.add_argument("--calls", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="results/speech_quality")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3",
                   torch_dtype=torch.float16, device="cuda:0")
    tok = asr.tokenizer
    mos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).cuda().eval()
    import zhconv
    from indic_transliteration import sanscript
    summary = {}
    for lang in a.langs.split(","):
        t0 = time.time()
        rng = random.Random(a.seed)
        mans = {v: sorted(glob.glob(f"{REL}/{lang}/*/{v}/audio_meta/*.json")) for v in ("fraud", "benign")}
        pick = [p for v in ("fraud", "benign") for p in rng.sample(mans[v], min(a.calls // 2, len(mans[v])))]
        segs = []
        for mp in pick:
            m = json.load(open(mp, encoding="utf-8"))
            wav, sr = sf.read(os.path.join(os.path.dirname(os.path.dirname(mp)), "audio", os.path.basename(mp)[:-5] + ".flac"), dtype="float32")
            assert sr == 16000, sr
            if wav.ndim > 1: wav = wav.mean(1)
            for t in m["turns"]:
                x = wav[int(t["start_ms"] * 16):int(t["end_ms"] * 16)]
                if len(x) < 8000 or not t["text"].strip(): continue          # < 0.5 s: nothing to score
                segs.append((m["pair_id"], m["variant"], t["index"], t["speaker"], t["text"], x))
        print(f"[{lang}] {len(pick)} calls, {len(segs)} turns", flush=True)

        kw = {"language": WL[lang], "task": "transcribe"}
        hyps = []
        for i in range(0, len(segs), a.batch * 8):
            chunk = segs[i:i + a.batch * 8]
            out = asr([{"raw": s[5], "sampling_rate": 16000} for s in chunk], batch_size=a.batch, chunk_length_s=30, generate_kwargs=kw)
            hyps += [o["text"].strip() for o in out]
            print(f"[{lang}] asr {len(hyps)}/{len(segs)}", flush=True)
        mosv = []
        with torch.no_grad():
            for s in segs:
                mosv.append(float(mos(torch.from_numpy(s[5]).cuda()[None], 16000).item()))

        E = N = Ec = Nc = 0; rows = []
        for s, h, q in zip(segs, hyps, mosv):
            ref = s[4]
            if lang == "en":
                R, H = tok.normalize(ref).split(), tok.normalize(h).split()
                Rc, Hc = chars(" ".join(R)), chars(" ".join(H))
            elif lang == "hi-en":
                hr = sanscript.transliterate(h, sanscript.DEVANAGARI, sanscript.ITRANS)
                R, H = loose_roman(ref), loose_roman(hr)
                Rc, Hc = chars("".join(R)), chars("".join(H))
            else:
                hh = zhconv.convert(h, "zh-cn") if lang == "zh" else h
                R = tok.basic_normalize(ref, remove_diacritics=False).split()
                H = tok.basic_normalize(hh, remove_diacritics=False).split()
                Rc, Hc = chars(ref.lower()), chars(hh.lower())
            e, ec = ed(R, H), ed(Rc, Hc)
            E += e; N += len(R); Ec += ec; Nc += len(Rc)
            rows.append({"pair_id": s[0], "variant": s[1], "turn": s[2], "speaker": s[3], "ref": ref, "hyp": h,
                         "wer": e / max(1, len(R)), "cer": ec / max(1, len(Rc)), "utmos": q})
        with open(f"{a.out}/{lang}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        q = np.array(mosv)
        summary[lang] = {"calls": len(pick), "turns": len(segs), "WER": 100 * E / N, "CER": 100 * Ec / Nc,
                         "UTMOS_mean": float(q.mean()), "UTMOS_std": float(q.std()),
                         "UTMOS_caller": float(np.mean([r["utmos"] for r in rows if r["speaker"] == "caller"])),
                         "UTMOS_callee": float(np.mean([r["utmos"] for r in rows if r["speaker"] == "callee"])),
                         "minutes": (time.time() - t0) / 60}
        print(json.dumps({lang: summary[lang]}), flush=True)
        json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
