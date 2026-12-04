# -*- coding: utf-8 -*-
"""Score any streaming decision dump against v2 labels, with the paper's seven metrics.

One scorer for every row of Table 2, so a difference between two rows is a difference
between two policies and never between two scoring scripts. Reads the per-turn JSONL
that scripts/stream_alm.py and scripts/eval_etpa.py both emit.

Also reports the diagnostics that keep Delay honest. Delay averages only over events
that were actually served, so a model that warns constantly earns a flattering Delay;
`warn_in_shared_prefix` and `before_T_s` are what expose that, and they belong beside
Delay rather than in an appendix.
"""
import argparse, glob, importlib.util, json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))


def load_metrics():
    sp = importlib.util.spec_from_file_location(
        "metrics_etpa", os.path.join(HERE, "metrics_etpa.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--split", required=True)
    ap.add_argument("--preds", required=True, help="glob of decision JSONL shards")
    ap.add_argument("--label", default="policy")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()

    m = load_metrics()
    root = os.path.join(a.release, a.lang, a.split)
    calls = [json.loads(l) for l in
             open(os.path.join(root, "annotations", "calls.jsonl"), encoding="utf-8")
             if l.strip()]

    preds, replies, lat = {}, {}, []
    # belief heads, when the dump carries them: a wrong action on a correctly-read
    # call is a different failure from a wrong action on a misread one
    zf_ok = zf_n = zh_ok = zh_n = 0
    byid = {c["id"]: c for c in calls}
    files = sorted(glob.glob(a.preds))
    if not files:
        raise SystemExit(f"no files matched {a.preds}")
    for f in files:
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            c = byid.get(r["id"])
            for d in r["decisions"]:
                preds[(r["id"], d["turn"])] = d["action"]
                replies[(r["id"], d["turn"])] = d.get("advice", "")
                if "latency_s" in d:
                    lat.append(d["latency_s"])
                if c is not None and "z_fraud" in d and d["turn"] >= 4:
                    zf_n += 1
                    zf_ok += int(d["z_fraud"] == (1 if c["variant"] == "fraud" else 0))
                if c is not None and "z_harm" in d and c["variant"] == "fraud":
                    g = m_harm(c, d["turn"])
                    if g is not None:
                        zh_n += 1
                        zh_ok += int(d["z_harm"] == g)

    seen = {k[0] for k in preds}
    calls = [c for c in calls if c["id"] in seen]
    s = m.score(calls, preds)
    e = m.extra(calls, preds, replies=replies)

    print(f"=== {a.label}, streaming, {a.split} ({len(calls)} calls) ===")
    print(f"B-F1 {s['B_F1']:.3f}   A-F1 {s['A_F1']:.3f}   "
          f"BCFAR {s['BCFAR']:.3f}   FCMR {s['FCMR']:.3f}")
    print(f"TIR  {s['TIR']:.3f}   PHIR {s['PHIR']:.3f}   "
          f"Delay {s['Delay_s']}s (median {s['Delay_s_median']}s)")
    print(f"per-action F1: {s['per_action_F1']}")
    print(f"events {s['events']}  actionable fraud calls "
          f"{s['fraud_calls_actionable']}")
    print("\ndiagnostics:")
    for k in ("tier_MAE", "over_escalation", "under_escalation",
              "warn_in_shared_prefix", "before_T_s", "event_served",
              "event_too_late", "event_never", "repeat_rate"):
        if k in e:
            print(f"   {k:24} {e[k]}")
    if lat:
        print(f"   {'latency median':24} {st.median(lat):.2f}s")
    if zf_n:
        print(f"   {'z_fraud acc (post-fork)':24} {zf_ok/zf_n:.4f}  (n={zf_n})")
    if zh_n:
        print(f"   {'z_harm acc (fraud)':24} {zh_ok/zh_n:.4f}  (n={zh_n})")

    if a.json_out:
        rec = dict(s)
        rec.update({"label": a.label, "split": a.split, "calls": len(calls),
                    "diagnostics": e,
                    "latency_median_s": (st.median(lat) if lat else None),
                    "z_fraud_acc": (zf_ok / zf_n if zf_n else None),
                    "z_harm_acc": (zh_ok / zh_n if zh_n else None)})
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=2)
        print(f"\nwrote {a.json_out}")


# the harm stage the listener can justify at `turn`, mirroring etpa_sft.harm_state_at;
# duplicated rather than imported so the scorer stays independent of the trainer
HARM_STATES = ("NONE", "REQUESTED", "COMMITTED", "INITIATED", "DISCLOSED", "EXPOSED")


def m_harm(call, turn):
    best = 0
    for ev in call.get("events") or []:
        ts = [x.get("turn") for x in (ev.get("evidence") or [])
              if isinstance(x.get("turn"), int)]
        if not ts or min(ts) > turn:
            continue
        stage = ev.get("stage")
        if stage == "EXPOSED":
            k = ev.get("first_exposed_turn")
            if k is None or k > turn:
                stage = "DISCLOSED"
        if stage in HARM_STATES:
            best = max(best, HARM_STATES.index(stage))
    return HARM_STATES[best]


if __name__ == "__main__":
    main()
