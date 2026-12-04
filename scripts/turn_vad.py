# -*- coding: utf-8 -*-
"""Find turn ends in an uploaded call that has no annotation (live demo uploads).

The evaluation uses the corpus's annotated turn ends. An uploaded recording has none,
so we place a decision point wherever a pause has lasted `min_gap_s` (the moment a
live system would know the speaker stopped), if at least `min_turn_s` passed since the
previous point - plus one at the very end. On the corpus every annotated turn end
follows a pause of >= 0.9 s, so 0.8 s finds them all; pauses that long also occur
inside some turns, which adds extra decision points (scripts/turn_vad.py --check).
Energy-based, no extra model: 20 ms frames, a frame is speech if it is within
`range_db` of the loud end of the recording.

    envs/fraudgen/bin/python scripts/turn_vad.py --check     # compare with annotations
"""
import numpy as np

FRAME_S = 0.02


def turn_ends(wav, sr, min_gap_s=0.8, min_turn_s=1.5, range_db=35.0):
    """Return sorted turn-end times in ms (ints). wav: mono float array."""
    n = int(sr * FRAME_S)
    if len(wav) < n:
        return [int(1000 * len(wav) / sr)] if len(wav) else []
    k = len(wav) // n
    fr = wav[: k * n].reshape(k, n).astype(np.float64)
    db = 10 * np.log10(np.mean(fr * fr, axis=1) + 1e-12)
    speech = db > np.percentile(db, 95) - range_db
    gap_frames = max(1, int(round(min_gap_s / FRAME_S)))
    ends, last_end, i = [], 0.0, 0
    while i < k:
        if speech[i]:
            i += 1
            continue
        j = i
        while j < k and not speech[j]:
            j += 1
        t_end = (i + gap_frames) * FRAME_S        # pause confirmed here
        if i > 0 and j - i >= gap_frames and j < k and t_end - last_end >= min_turn_s:
            ends.append(int(round(1000 * t_end)))
            last_end = t_end
        i = j
    total = 1000 * len(wav) / sr
    if not ends or total - ends[-1] > 300:
        ends.append(int(total))
    return ends


def _check(n_calls=40, tol_ms=1000):
    """How well do VAD turn ends match the annotated ones on real test calls?"""
    import json, os
    import soundfile as sf
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = os.path.join(here, "release/SAFECALLALIGN/en/test")
    calls = [json.loads(l) for l in open(os.path.join(root, "annotations/calls.jsonl"))]
    calls = calls[:: max(1, len(calls) // n_calls)][:n_calls]
    for gap in (0.6, 0.8):
        hit = ann = got = 0
        late = []
        for c in calls:
            w, sr = sf.read(os.path.join(root, c["audio"]["path"]), dtype="float32")
            w = w if w.ndim == 1 else w.mean(axis=1)
            ref = [t["end_ms"] for t in c["turns"] if t.get("end_ms")]
            est = turn_ends(w, sr, min_gap_s=gap)
            ann += len(ref)
            got += len(est)
            # annotated end_ms lies in the pause after the speech; a hit is a point
            # inside that pause or at most tol_ms after the annotated end
            for r in ref:
                m = [e - r for e in est if r - 1000 <= e <= r + tol_ms]
                hit += bool(m)
                if m:
                    late.append(min(m, key=abs))
        print(f"min_gap {gap:.2f}s: {hit}/{ann} annotated turn ends found "
              f"(in the pause, <= {tol_ms} ms late) ({100 * hit / ann:.1f}%), {got} decision points "
              f"({got / ann:.2f} per annotated turn), {len(calls)} calls; found ones are "
              f"median {np.median(late):+.0f} ms, p90 {np.percentile(late, 90):+.0f} ms "
              f"from the annotated end")


if __name__ == "__main__":
    import sys
    if "--check" in sys.argv:
        _check()
