# -*- coding: utf-8 -*-
"""Re-render turns the TTS service cut short in the original render (2026-12-16 audit).

The audit (turn duration vs the voice's own speaking rate, then Whisper on every outlier) found
three turns whose audio stops mid-sentence. Each is re-synthesised with the SAME voice, rate and
pitch; every other turn keeps its original samples (cut sample-exactly from the old waveform);
the call is reassembled with the same gaps and timings are re-measured. The original flac +
audio_meta are copied to _backup_same_voice/ first (never overwritten). Idempotent per call
(meta["turn_repair"]).

    python scripts/fix_truncated_turns.py [--dry]
"""
import argparse, json, os, shutil, sys, tempfile, time
import numpy as np, soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth_audio as S
from fix_same_voice import REL, BAK, SR, cut_turns

BROKEN = [  # (lang, split, variant, stem, turn) - Whisper heard only the first part
    ("hi", None, "fraud", "hi_kidnapping_0024", 13),       # 120 ms for a 60-char turn
    ("ko", None, "fraud", "ko_upi_payment_0048", 14),      # stops after "QR 코드가"
    ("zh", None, "fraud", "zh_recovery_refund_0012", 2),   # stops after the first clause
]


def locate(lang, var, stem):
    for sp in ("train", "val", "test", "test_unseen"):
        d = os.path.join(REL, lang, sp, var)
        for f in os.listdir(os.path.join(d, "audio_meta")):
            if f.startswith(stem) and f.endswith(".json"):
                return sp, os.path.join(d, "audio_meta", f), os.path.join(d, "audio", f[:-5] + ".flac")
    raise FileNotFoundError(stem)


def repair(lang, var, stem, ti, dry):
    sp, mpath, apath = locate(lang, var, stem)
    meta = json.load(open(mpath, encoding="utf-8"))
    if meta.get("turn_repair"):
        return f"{stem}: already"
    x, sr = sf.read(apath, dtype="float32"); assert sr == SR and x.ndim == 1
    turns = meta["turns"]; clips = cut_turns(x, turns)
    t = turns[ti]
    with tempfile.TemporaryDirectory() as td:
        new, tries = S.synth_turn(t["text"], t["voice_id"], int(t["rate_pct"]), int(t["pitch_hz"]),
                                  os.path.join(td, "t.mp3"))
    old_ms, new_ms = t["duration_ms"], int(1000 * len(new) / SR)
    msg = f"{lang}/{sp}/{var}/{stem} turn {ti} ({t['speaker']}, {t['voice_id']}): {old_ms} -> {new_ms} ms"
    if new_ms <= old_ms * 1.3:
        raise RuntimeError(msg + " - not longer, refusing")
    if dry:
        return "dry " + msg
    clips[ti] = new
    pieces, out, cur = [], [], 0
    for i, u in enumerate(turns):
        if i:
            pieces.append(np.zeros(int(SR * u["gap_before_ms"] / 1000), dtype="float32")); cur += u["gap_before_ms"]
        c = clips[i]; dur = int(1000 * len(c) / SR)
        nu = dict(u); nu.update({"start_ms": cur, "end_ms": cur + dur, "duration_ms": dur,
                                 "drift_ms": dur - u["est_ms"] if u.get("est_ms") is not None else None})
        if i == ti:
            nu["retries"] = tries
        out.append(nu); pieces.append(c); cur += dur
    full = np.concatenate(pieces)
    peak = float(np.max(np.abs(full))) or 1.0
    if peak > 0.99:
        full *= 0.99 / peak; peak = 0.99
    for src, sub in ((apath, "audio"), (mpath, "audio_meta")):
        dst = os.path.join(BAK, lang, sp, var, sub, os.path.basename(src))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            shutil.copy2(src, dst); assert os.path.getsize(dst) == os.path.getsize(src)
    tmp_a = apath + ".tmp.flac"
    sf.write(tmp_a, full, SR, format="FLAC")
    assert len(sf.read(tmp_a, dtype="float32")[0]) == len(full)
    meta["turns"] = out
    meta["audio"]["duration_ms"] = int(1000 * len(full) / SR)
    meta["audio"]["peak_dbfs"] = round(20 * np.log10(max(peak, 1e-9)), 2)
    tc = (meta.get("anchors") or {}).get("T_c")
    if tc and tc.get("turn") is not None and tc["turn"] < len(out):
        tc["start_ms"] = out[tc["turn"]]["start_ms"]
    meta["turn_repair"] = {"date": time.strftime("%Y-%m-%d"), "turns": [ti], "old_duration_ms": [old_ms],
                           "reason": "TTS render cut the turn short (audio stopped mid-sentence); "
                                     "re-rendered with the same voice, rate and pitch"}
    tmp_m = mpath + ".tmp"
    with open(tmp_m, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    os.replace(tmp_a, apath); os.replace(tmp_m, mpath)
    return "fixed " + msg


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    for L, _, v, s, i in BROKEN:
        print(repair(L, v, s, i, a.dry), flush=True)
