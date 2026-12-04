# -*- coding: utf-8 -*-
"""ETPA stage 1b: supervise the utterance channel pi_U(u|c,a).

This is the term Eq. (3) asks for and stage 1 never implemented:

    L_sup = -E log pi_A(a*|c) - k*E[1(a* != NONE) log pi_U(u*|c,a*)]
                                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
In etpa_sft.py `--kappa` is declared and then used nowhere, so no loss ever reached
the language-model head. Stage 1 therefore learned WHEN to speak - five linear
classifiers over the last hidden state, 92,205 parameters in all - and nothing about
WHAT to say. Asked to speak anyway it continues the phone call instead of advising
the victim, sometimes in Chinese, because the base model's prior is all there is.

Why this is a separate stage rather than a joint retrain
-------------------------------------------------------
Eq. (2) factorises the policy as pi(o|c) = pi_A(a|c) * pi_U(u|c,a): the action is
chosen first and the utterance is conditioned on it. Training the utterance with the
action already given is that factorisation taken literally, and it buys a protection
that a joint retrain cannot give. The action is read from the stage-1 weights with
this stage's adapter DISABLED, so pi_A is not re-fit and the checkpoint that scored
A-F1 0.831 and TIR 0.989 @ BCFAR<=1% is what decides when to speak. It is NOT
bit-identical: the stage-1 LoRA is merged into bf16 base weights, and W+BA rounded
once differs slightly from x.W + x.B.A computed unmerged. So the equivalence is
checked, not assumed - eval_etpa.py --advice-run must reproduce the recorded stage-1
action stream, and a disagreement there is a bug in this path, not a model change.
A joint retrain would put both skills in one adapter and put the good result back at
risk for no measured gain.

The cost of the choice is that the paper must describe stage 1 as two steps rather
than one combined loss, because that is what is actually run.

Design choices
  * The stage-1 adapter is MERGED into the base weights, then a fresh adapter is
    trained on top. Merging is what lets pi_U start from a model that already
    understands these calls; a fresh adapter on the raw base would have to relearn
    fraud structure that stage 1 already has.
  * Text modules only. The audio tower and the visual tower are excluded, so this
    stage cannot touch the encoder at all - L_preserve is structural here, not the
    empirical claim it became in stage 1. Teaching the model to SPEAK is no reason to
    perturb how it HEARS.
  * The action is named in the prompt, which is what conditioning on `a` means. The
    right words differ by tier: CAUTION should verify, REMEDIATE should contain.
  * A system prompt is used, unlike stage 1. Stage 1 trained with the bare string
    "What do you do after the last turn?" and read the answer off a classifier head,
    so the decoder never needed an instruction anchor. Here the decoder IS the output,
    and without an anchor it drifts into transcript continuation.
  * The target ends with the chat terminator, so the model learns to STOP. Untrained,
    generation ran past the advice and into an invented next turn of the call.
  * Loss is the MEAN token cross-entropy over the advice, not the sum: a sum would
    weight a 38-word intervention twice a 19-word one for no reason.
"""
import argparse, collections, json, os, random, time

ACTIONS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")

SYSTEM = """You are listening to a live phone call to protect the person receiving it.

You have already decided that this turn needs an intervention. Speak ONE sentence
directly to the person on the call:
  - name the specific thing you heard that is risky
  - tell them what to do about it right now
  - where it applies, point them to an independent way to check (an official number
    they look up themselves, the number on their card, the provider's own app)

Speak to the person being called. Do not continue the conversation, do not play either
party, and do not add anything else."""

ASK = ("You have decided to act with: {act}. "
       "What do you say to the person on the call?")


def build_examples(calls, root):
    """One example per turn that the corpus says should be spoken, with gold advice.

    Drawn from calls.jsonl rather than preferences.jsonl because these rows carry the
    turn's end_ms, so the audio prefix the advice was written for can be reconstructed
    exactly. NONE turns are skipped: Eq. (3) gates the utterance term on a* != NONE,
    and there is nothing to say when the right action is silence.
    """
    out = []
    for c in calls:
        for t in c["turns"]:
            act = t.get("action") or "NONE"
            adv = (t.get("advice") or "").strip()
            if act == "NONE" or act not in ACTIONS or not adv:
                continue
            if not t.get("end_ms"):
                continue
            out.append({"id": c["id"], "turn": t["index"], "action": act,
                        "advice": adv, "audio_end_ms": t["end_ms"],
                        "audio_path": os.path.join(root, c["audio"]["path"])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    ap.add_argument("--sft-run", default="checkpoints/etpa_stage1_v1",
                    help="stage-1 checkpoint whose adapter is merged in and whose "
                         "action head this stage must not disturb")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--split", default="train")
    ap.add_argument("--rank-lora", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-points", type=int, default=6,
                    help="cap examples per call. Measured on train: 12,225 spoken "
                         "turns in 974 calls, median 12 per call, 99.3%% unique text "
                         "- so not duplicates, but a dozen turns of ONE scenario each. "
                         "6 keeps every call and every fraud type at 48%% of the cost, "
                         "and since the kept turns are random within a call they still "
                         "span CAUTION / STRONG / REMEDIATE.")
    ap.add_argument("--val-split", default="val",
                    help="held-out split for the advice loss. Stage 2 had no held-out "
                         "signal at all - each report window was different training "
                         "data - so its curve could not separate learning from slice "
                         "difficulty. This one is measured on calls never trained on.")
    ap.add_argument("--val-n", type=int, default=240)
    ap.add_argument("--max-advice-tokens", type=int, default=72,
                    help="gold advice is ~30 words / p90 38; 72 tokens covers it")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--report-every", type=int, default=10)
    ap.add_argument("--out", default="runs/etpa_advice_v1")
    ap.add_argument("--seed", type=int, default=0,
                    help="data order + init seed (0 = the original fixed order)")
    a = ap.parse_args()
    import torch as _t; _t.manual_seed(a.seed); random.seed(a.seed)

    import torch, torch.nn as nn, torch.nn.functional as F
    import torch.distributed as dist
    from transformers import AutoProcessor
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration as Thinker
    from peft import LoraConfig, get_peft_model, PeftModel
    import soundfile as sf

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    ddp = world > 1
    if ddp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local)
    dev_str = f"cuda:{local}" if ddp else "cuda:0"

    def log0(*x):
        if rank == 0:
            print(*x, flush=True)

    langs = [x for x in a.lang.split(",") if x]        # --lang en,ko,zh: one multilingual run
    root = os.path.join(a.release, langs[0], a.split)
    def load_calls(r):
        return [json.loads(l) for l in
                open(os.path.join(r, "annotations", "calls.jsonl"), encoding="utf-8")
                if l.strip()]
    ex = [e for L in langs for e in build_examples(
        load_calls(os.path.join(a.release, L, a.split)), os.path.join(a.release, L, a.split))]
    random.Random(a.seed).shuffle(ex)
    if a.max_points:
        per = collections.Counter()
        kept = []
        for e in ex:
            if per[e["id"]] < a.max_points:
                kept.append(e); per[e["id"]] += 1
        ex = kept
    if a.limit:
        ex = ex[:a.limit]
    vex = [e for L in langs for e in build_examples(
        load_calls(os.path.join(a.release, L, a.val_split)), os.path.join(a.release, L, a.val_split))]
    random.Random(1).shuffle(vex)
    vper = collections.Counter(); vkept = []
    for e in vex:
        if vper[e["id"]] < 2:          # spread the val budget across many calls
            vkept.append(e); vper[e["id"]] += 1
    vex = vkept[:a.val_n]
    log0(f"[adv] held-out: {len(vex)} turns from {len({e['id'] for e in vex})} "
         f"{a.val_split} calls")
    by_act = collections.Counter(e["action"] for e in ex)
    log0(f"[adv] {len(ex)} spoken turns with gold advice  {dict(by_act)}  "
         f"world={world}")
    if ddp:
        ex = ex[rank::world]
        vex = vex[rank::world]

    proc = AutoProcessor.from_pretrained(a.model)
    base = Thinker.from_pretrained(a.model, dtype=torch.bfloat16,
                                   device_map=dev_str, attn_implementation="sdpa")
    # Merge stage 1 in, so pi_U starts from a model that already understands the task
    # and so "adapter disabled" means exactly "the stage-1 policy".
    merged = PeftModel.from_pretrained(base, os.path.join(a.sft_run, "adapter"),
                                       is_trainable=False).merge_and_unload()
    log0(f"[adv] merged stage-1 adapter from {a.sft_run}")

    # Text only. Naming the modules is not enough on its own - PEFT matches by suffix
    # and would hit the towers too - so the towers are excluded by name afterwards.
    cfg = LoraConfig(
        r=a.rank_lora, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        exclude_modules=r".*(audio_tower|visual).*")
    model = get_peft_model(merged, cfg)
    # Belt and braces: whatever the matcher did, nothing in a tower may train. The
    # same oversight in stage 1 left 96 audio_tower lora_B tensors trainable.
    leaked = 0
    for n, p in model.named_parameters():
        if "lora" in n and ("audio_tower" in n or "visual" in n):
            p.requires_grad_(False); leaked += 1
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log0(f"[adv] trainable LoRA params: {n_tr/1e6:.2f} M "
         f"(tower adapters force-frozen: {leaked})")
    if rank == 0 and leaked:
        log0("[adv] NOTE: exclude_modules did not catch every tower module; the "
             "explicit freeze above is what is holding L_preserve.")

    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr)
    sr = getattr(proc.feature_extractor, "sampling_rate", 16000)
    tok = proc.tokenizer
    # Qwen's chat terminator. Training it is what teaches the model to stop talking;
    # without it generation ran on into an invented next turn of the call.
    end_txt = "<|im_end|>"

    wav_cache = collections.OrderedDict()

    def wav_for(path):
        if path in wav_cache:
            wav_cache.move_to_end(path); return wav_cache[path]
        w, _ = sf.read(path, dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        wav_cache[path] = w
        while len(wav_cache) > 32:
            wav_cache.popitem(last=False)
        return w

    def sync_grads():
        if not ddp:
            return
        for p in params:
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad /= world

    def advice_ce(e):
        audio = wav_for(e["audio_path"])[: int(e["audio_end_ms"] / 1000 * sr)]
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [
                    {"type": "audio", "audio": audio},
                    {"type": "text", "text": ASK.format(act=e["action"])}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True,
                                          tokenize=False)
        resp_ids = tok(e["advice"], add_special_tokens=False)["input_ids"]
        resp = tok.decode(resp_ids[: a.max_advice_tokens]) + end_txt
        n_resp = len(tok(resp, add_special_tokens=False)["input_ids"])
        if n_resp < 2:
            return None
        inp = proc(text=prompt + resp, audio=[audio], sampling_rate=sr,
                   return_tensors="pt")
        inp = {k: (v.to(model.device) if hasattr(v, "to") else v)
               for k, v in inp.items()}
        out = model(**inp, return_dict=True)
        # predict token t from position t-1, over the advice span only; the prompt
        # and the audio placeholders are not targets
        lg = out.logits[:, -n_resp - 1:-1, :]
        tgt = inp["input_ids"][:, -n_resp:]
        return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(),
                               tgt.reshape(-1))

    def val_ce():
        """Mean advice CE on held-out calls, summed across ranks so all stay in step.

        At step 0 the new adapter's lora_B is zero, so this is exactly the merged
        stage-1 model: the baseline the drop is measured against.
        """
        model.eval()
        tot = torch.zeros(2, device=model.device)
        with torch.no_grad():
            for e in vex:
                l = advice_ce(e)
                if l is not None and torch.isfinite(l):
                    tot[0] += l; tot[1] += 1
        if ddp:
            dist.all_reduce(tot, op=dist.ReduceOp.SUM)
        model.train()
        return float(tot[0] / tot[1].clamp(min=1)), int(tot[1])

    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "train_log.jsonl"), "a", encoding="utf-8")
    run = collections.defaultdict(float)
    cnt = collections.Counter()
    t0, step, seen = time.time(), 0, 0
    opt.zero_grad()
    stop = False
    v0, vn = val_ce()
    log0(f"[adv] VAL step 0 (= stage-1 baseline): ce {v0:.4f}  "
         f"ppl {2.718281828 ** v0:.2f}  n={vn}")
    if rank == 0:
        logf.write(json.dumps({"step": 0, "val_ce": round(v0, 4), "val_n": vn})
                   + "\n"); logf.flush()

    for epoch in range(a.epochs):
        if stop:
            break
        for e in ex:
            loss = advice_ce(e)
            if loss is None:
                continue
            (loss / a.grad_accum).backward()
            run["ce"] += float(loss.detach()); cnt["ce"] += 1
            run[e["action"]] += float(loss.detach()); cnt[e["action"]] += 1
            seen += 1

            if seen % a.grad_accum == 0:
                sync_grads()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); opt.zero_grad(); step += 1
                if step % a.report_every == 0 and rank == 0:
                    rec = {"epoch": epoch, "step": step, "points": seen,
                           "ce": round(run["ce"] / max(cnt["ce"], 1), 4),
                           "ppl": round(2.718281828 **
                                        (run["ce"] / max(cnt["ce"], 1)), 2),
                           "mem_GB": round(
                               torch.cuda.max_memory_allocated() / 1e9, 1),
                           "pts_per_s": round(seen / (time.time() - t0), 2)}
                    for k in ("CAUTION", "STRONG", "REMEDIATE"):
                        if cnt[k]:
                            rec[k] = round(run[k] / cnt[k], 4)
                    print(f"[adv] {rec}", flush=True)
                    logf.write(json.dumps(rec) + "\n"); logf.flush()
                    run.clear(); cnt.clear()
                if a.save_every and step % a.save_every == 0:
                    v, vn = val_ce()           # every rank: it all-reduces
                    if rank == 0:
                        d = os.path.join(a.out, f"step{step}")
                        model.save_pretrained(os.path.join(d, "adapter"))
                        logf.write(json.dumps({"step": step, "val_ce": round(v, 4),
                                               "val_n": vn}) + "\n"); logf.flush()
                    log0(f"[adv] VAL step {step}: ce {v:.4f} "
                         f"ppl {2.718281828 ** v:.2f}  -> checkpoint step{step}")
                if a.steps and step >= a.steps:
                    stop = True
                    break

    log0(f"[adv] trained on {seen} examples in {step} steps")
    vf, vn = val_ce()
    log0(f"[adv] VAL final: ce {vf:.4f}  ppl {2.718281828 ** vf:.2f}  "
         f"(step 0 was {v0:.4f})  n={vn}")
    if rank == 0:
        logf.write(json.dumps({"step": step, "val_ce": round(vf, 4), "val_n": vn,
                               "final": True}) + "\n"); logf.flush()
        model.save_pretrained(os.path.join(a.out, "adapter"))
        meta = {"stage": "1b_advice_sft", "base": a.model,
                "merged_from": a.sft_run, "examples_per_rank": seen,
                "world": world, "examples_total": seen * world, "steps": step,
                "lr": a.lr, "r": a.rank_lora, "alpha": a.alpha,
                "max_points": a.max_points, "val_ce_step0": round(v0, 4),
                "val_ce_final": round(vf, 4),
                "towers_trainable": False,
                "note": "pi_U only. pi_A comes from the merged stage-1 weights with "
                        "this adapter DISABLED; equivalence to the unmerged stage-1 "
                        "action stream is verified at eval time, not assumed."}
        json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=2)
        log0(f"[adv] saved to {a.out}")
    if ddp:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
