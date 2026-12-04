# -*- coding: utf-8 -*-
"""Freeze a training run into an immutable, documented checkpoint.

`runs/` is scratch: the next invocation of a trainer with the same --out overwrites it
without warning, and a run directory records nothing about what produced it. A number
in a paper has to be traceable to weights months later, so a frozen checkpoint carries
the base model, the LoRA config, the data split, the loss curve, the eval metrics, the
git commit, and a sha256 for every file. If the manifest and the weights ever disagree,
the checksum says so.

Copies, never moves: the run directory stays where the trainer left it.
"""
import argparse, datetime, hashlib, json, os, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(buf), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, timeout=15).stdout.strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="source run directory")
    ap.add_argument("--name", required=True, help="checkpoint name, e.g. etpa_stage1_v1")
    ap.add_argument("--stage", default="", help="1 | 2 | 3")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Omni-3B")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--metrics", default="", help="scored JSON to embed")
    ap.add_argument("--sweep", default="", help="operating-point JSON to embed")
    ap.add_argument("--command", default="", help="the command that produced the run")
    ap.add_argument("--note", default="")
    ap.add_argument("--dest", default=os.path.join(ROOT, "checkpoints"))
    ap.add_argument("--amend", action="store_true",
                    help="rewrite manifest.json and MODEL_CARD.md of an existing "
                         "checkpoint without touching its weights. For correcting a "
                         "description; the tensors stay byte-identical and their "
                         "recorded checksums are re-verified, not recomputed.")
    a = ap.parse_args()

    src = a.run if os.path.isabs(a.run) else os.path.join(ROOT, a.run)
    dst = os.path.join(a.dest, a.name)
    if os.path.exists(dst) and not a.amend:
        raise SystemExit(f"{dst} already exists; checkpoints are immutable - "
                         f"pick a new --name (…_v2), or --amend to correct only "
                         f"its manifest and card")
    if a.amend and not os.path.exists(dst):
        raise SystemExit(f"--amend given but {dst} does not exist")
    if not a.amend:
        os.makedirs(dst)

    files = {}
    if a.amend:
        # trust nothing: re-verify every recorded checksum before rewriting the text,
        # so an amend can never quietly bless weights that changed underneath it
        prev = json.load(open(os.path.join(dst, "manifest.json"), encoding="utf-8"))
        for rel, want in (prev.get("files_sha256") or {}).items():
            got = sha256(os.path.join(dst, rel))
            if got != want:
                raise SystemExit(f"refusing to amend: {rel} no longer matches its "
                                 f"recorded sha256")
            files[rel] = want
        print(f"amend: {len(files)} checksums re-verified, weights untouched")
    for rel in (() if a.amend else ("adapter", "heads.pt", "train_log.jsonl")):
        s = os.path.join(src, rel)
        if not os.path.exists(s):
            continue
        d = os.path.join(dst, rel)
        if os.path.isdir(s):
            shutil.copytree(s, d)
            for f in sorted(os.listdir(d)):
                files[f"{rel}/{f}"] = sha256(os.path.join(d, f))
        else:
            shutil.copy2(s, d)
            files[rel] = sha256(d)

    curve = None
    log = os.path.join(dst, "train_log.jsonl")
    if os.path.exists(log):
        rows = [json.loads(l) for l in open(log, encoding="utf-8") if l.strip()]
        curve = {"steps": len(rows), "first": rows[0] if rows else None,
                 "last": rows[-1] if rows else None}

    lora = None
    ac = os.path.join(dst, "adapter", "adapter_config.json")
    if os.path.exists(ac):
        c = json.load(open(ac, encoding="utf-8"))
        lora = {k: c.get(k) for k in ("r", "lora_alpha", "lora_dropout", "bias",
                                      "target_modules", "peft_type",
                                      "base_model_name_or_path")}

    # Derive, never assert, whether the audio tower actually trained: the adapter file
    # is the ground truth and a docstring is not. A nonzero lora_B inside audio_tower
    # means gradients reached the encoder, whatever the trainer's docstring claimed.
    audio_state = "unknown"
    st = os.path.join(dst, "adapter", "adapter_model.safetensors")
    if os.path.exists(st):
        try:
            from safetensors import safe_open
            nz = 0
            with safe_open(st, framework="pt") as f:
                for k in f.keys():
                    if "audio_tower" in k and "lora_B" in k:
                        if float(f.get_tensor(k).abs().sum()) != 0.0:
                            nz += 1
            audio_state = (
                f"**LoRA TRAINED** ({nz} nonzero `audio_tower` lora_B tensors): base "
                f"weights frozen, adapters adapted. L_preserve is an EMPIRICAL claim "
                f"for this checkpoint, not a structural one."
                if nz else
                "frozen in the strong sense (no nonzero `audio_tower` lora_B)")
        except Exception as exc:
            audio_state = f"undetermined ({exc})"

    man = {
        "name": a.name, "stage": a.stage, "note": a.note,
        "audio_tower_state": audio_state,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "source_run": a.run,
        "base_model": a.base_model,
        "train_split": a.train_split,
        "lora": lora,
        "loss_curve": curve,
        "command": a.command,
        "git": {"commit": git("rev-parse", "HEAD"),
                "short": git("rev-parse", "--short", "HEAD"),
                "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(git("status", "--porcelain"))},
        "env": {"python": sys.version.split()[0]},
        "files_sha256": files,
    }
    for key, path in (("eval_metrics", a.metrics), ("operating_curve", a.sweep)):
        if path and os.path.exists(path):
            man[key] = json.load(open(path, encoding="utf-8"))

    with open(os.path.join(dst, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=2)

    # a human-readable card beside the machine-readable manifest
    m = man.get("eval_metrics") or {}
    sw = (man.get("operating_curve") or {}).get("selected") or {}
    with open(os.path.join(dst, "MODEL_CARD.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# {a.name}\n\n")
        if a.note:
            fh.write(f"{a.note}\n\n")
        fh.write(f"- base model: `{a.base_model}` (Thinker only; Talker never loaded)\n")
        fh.write(f"- stage: {a.stage or 'n/a'}\n")
        fh.write(f"- trained on split: `{a.train_split}`\n")
        if lora:
            fh.write(f"- LoRA: r={lora.get('r')}, alpha={lora.get('lora_alpha')}, "
                     f"dropout={lora.get('lora_dropout')}, "
                     f"targets={','.join(lora.get('target_modules') or [])}\n")
        fh.write(f"- audio tower: {man.get('audio_tower_state','unknown')}\n")
        if curve and curve.get("last"):
            fh.write(f"- optimiser steps: {curve['last'].get('step')}\n")
        fh.write(f"- git commit: `{man['git']['short']}`"
                 f"{' (working tree dirty)' if man['git']['dirty'] else ''}\n")
        if a.command:
            fh.write(f"\n## Reproduce\n\n```\n{a.command}\n```\n")
        if m:
            fh.write(f"\n## Eval ({m.get('split')}, {m.get('calls')} calls)\n\n")
            fh.write("| metric | value |\n|---|---|\n")
            for k in ("A_F1", "B_F1", "BCFAR", "FCMR", "TIR", "PHIR", "Delay_s"):
                if k in m:
                    fh.write(f"| {k} | {m[k]} |\n")
            if sw:
                fh.write(f"| TIR @ BCFAR<=1% | {sw.get('TIR')} "
                         f"(tau={sw.get('tau')}) |\n")
            pa = m.get("per_action_F1") or {}
            if pa:
                fh.write("\nper-action F1: "
                         + ", ".join(f"{k} {v}" for k, v in pa.items()) + "\n")
        fh.write("\n## Load\n\n```python\n"
                 "from transformers import (AutoProcessor,\n"
                 "    Qwen2_5OmniThinkerForConditionalGeneration as Thinker)\n"
                 "from peft import PeftModel\n"
                 "import torch, torch.nn as nn\n\n"
                 f"base = Thinker.from_pretrained('{a.base_model}',\n"
                 "    dtype=torch.bfloat16, device_map='cuda:0',\n"
                 "    attn_implementation='sdpa')\n"
                 f"model = PeftModel.from_pretrained(base, '{dst}/adapter').eval()\n"
                 f"sd = torch.load('{dst}/heads.pt', map_location='cpu')\n"
                 "# heads: action(4), z_fraud(2), z_evid(2), z_harm(6), z_type(31)\n"
                 "# the action is argmax of heads['action'](last_hidden_state[:, -1])\n"
                 "```\n\nSee `scripts/eval_etpa.py` for the full streaming protocol.\n")

    print(f"froze {src} -> {dst}")
    print(f"  {len(files)} files checksummed")
    for k, v in files.items():
        print(f"  {v[:16]}…  {k}")


if __name__ == "__main__":
    main()
