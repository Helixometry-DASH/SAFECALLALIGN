# -*- coding: utf-8 -*-
"""Freeze the final ETPA model into one self-contained bundle with checksums.

    envs/fraudgen/bin/python scripts/freeze_final.py

Copies (never moves) the three trained parts into checkpoints/etpa_final_v1/ and writes
manifest.json, which is what scripts/etpa_final.py loads. The bundle is immutable: if
it already exists this refuses rather than overwrite it.
"""
import argparse, datetime, hashlib, json, os, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action-run", default="runs/etpa_dpo_v1/step50")
    ap.add_argument("--stage1", default="checkpoints/etpa_stage1_v1")
    ap.add_argument("--advice-run", default="runs/etpa_advice_v1")
    ap.add_argument("--out", default="checkpoints/etpa_final_v1")
    a = ap.parse_args()
    out = os.path.join(ROOT, a.out)
    if os.path.exists(out):
        raise SystemExit(f"{a.out} exists; bundles are immutable - choose a new --out")
    src = {
        "action_adapter": os.path.join(ROOT, a.action_run, "adapter"),
        "action_heads": os.path.join(ROOT, a.action_run, "heads.pt"),
        "stage1_adapter": os.path.join(ROOT, a.stage1, "adapter"),
        "advice_adapter": os.path.join(ROOT, a.advice_run, "adapter"),
    }
    dst = {"action_adapter": "action/adapter", "action_heads": "action/heads.pt",
           "stage1_adapter": "speech/stage1_adapter",
           "advice_adapter": "speech/advice_adapter"}
    for k, s in src.items():
        if not os.path.exists(s):
            raise SystemExit(f"missing {k}: {s}")
    os.makedirs(out)
    files = {}
    for k, s in src.items():
        d = os.path.join(out, dst[k])
        os.makedirs(os.path.dirname(d), exist_ok=True)
        if os.path.isdir(s):
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)
    for dp, _, fns in os.walk(out):
        for f in fns:
            p = os.path.join(dp, f)
            files[os.path.relpath(p, out)] = sha256(p)
    man = {
        "name": "ETPA final v1",
        "backbone": "Qwen/Qwen2.5-Omni-3B",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "parts": dst,
        "provenance": {
            "action": f"{a.action_run} - stage 2 (trajectory/event/contrast DPO) at "
                      "step 50, initialised from stage 1",
            "stage1_adapter": f"{a.stage1}/adapter - merged into the base before the "
                              "advice adapter, as in stage-1b training",
            "advice_adapter": f"{a.advice_run}/adapter - stage 1b advice SFT",
        },
        "tested_parts": {
            "action": "runs/eval_ETPA_stage_2_step50_test (test only)",
            "advice": "runs/eval_ETPA_stage_1b_SFT_advice_{test,test_unseen}",
        },
        "tested_as_a_whole": False,
        "how_to_test": "FINAL=1 scripts/eval_pipeline.sh checkpoints/etpa_final_v1 "
                       "'ETPA final' test advice ; then scripts/check_final.py",
        "sha256": files,
    }
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=2)
    print(f"froze {len(files)} files into {a.out}")


if __name__ == "__main__":
    main()
