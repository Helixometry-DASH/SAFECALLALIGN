# -*- coding: utf-8 -*-
"""ETPA stage 3 (utterance channel): group-relative policy optimisation of pi_U.

What this optimises, and what it does not
----------------------------------------
Eq. (8) scores a trajectory with five terms:
    R_prot = w_t R_time + w_a R_action + w_p R_protect - w_m C_miss - w_r C_repeat.
Four of them (time, action, miss, and the Lagrangian constraints of Eqs. 9-11) live
on the ACTION channel. Stage 2 already moved that channel where the constraints point:
false-alarm benign calls 19 -> 9 and pre-T_s warnings 30 -> 11 with zero regressions
(exact McNemar p=0.002 / p<1e-4). The measured gap after stage 1b is on the UTTERANCE
channel - it names an independent verification route on 0.48 of warnings vs 0.66 for
the human-written gold. So this stage optimises R_protect (and the per-utterance part of
C_repeat) with the action held fixed, and the paper must say that is what was run.

Per turn the "trajectory" is one spoken reply, so GRPO here is a contextual bandit:
G replies are sampled for the same audio prefix and action, each is scored, and the
advantage is the reward standardised within that group (Eq. 10). There is no value
network, and because the policy is updated once per batch of fresh samples the PPO
ratio is identically 1, so the clipped surrogate reduces to the plain policy gradient.

The reward is a rubric, and a rubric can be gamed
-------------------------------------------------
R_protect is built from advice_metrics.py, the lexical measures validated against the
annotators' chosen-vs-rejected pairs (0-4% disagreement). That makes it cheap and
reproducible, and it also makes it GAMEABLE: appending "verify independently" to every
reply satisfies names_channel without making anything better. Two things stand against
that, and the second is the one that counts:
  * L_anchor (Eq. 12): a per-token KL to the frozen stage-1b policy, so the model can
    only move as far as the reward pays for. lambda is fixed, not the adaptive schedule
    of Eq. 13 - report it as such.
  * Evaluation does NOT trust the reward. The result is judged by an independent model
    (judge_advice.py, Qwen3-32B) blind to which system wrote which reply. A gain on the
    lexical columns with no gain from the judge is reward hacking, not alignment.

Engineering notes
  * Reference = the stage-1b adapter loaded a second time as a frozen adapter, on the
    same merged stage-1 base. Its forward runs BEFORE the policy forward: gradient
    checkpointing recomputes activations during backward with whatever adapter is
    active then, so switching adapters between a forward and its backward would
    silently compute the gradient of the wrong model.
  * Sampling is exact: temperature 1, top_p 1, top_k 0, so the replies are drawn from
    pi itself and the policy gradient is unbiased.
  * Log-probs are taken on the SAMPLED token ids, never on re-tokenised text, which can
    split differently and would score a sequence the model did not produce.
  * Sequence log-prob is a sum over tokens divided by a constant (max_new), not by its
    own length: per-sequence length normalisation biases GRPO toward long wrong answers
    and short right ones (Liu et al. 2025, "Dr. GRPO").
"""
import argparse, collections, json, os, random, re, time

from etpa_advice_sft import SYSTEM, ASK, build_examples
from advice_metrics import score_advice, tokens

SENT_RE = re.compile(r"[^.!?;]+")


def repetition(text):
    """Fraction of word trigrams that repeat an earlier trigram in the same reply."""
    t = tokens(text)
    tri = [tuple(t[i:i + 3]) for i in range(len(t) - 2)]
    if not tri:
        return 0.0
    return 1.0 - len(set(tri)) / len(tri)


def reward(text, prefix_text, terminated, max_words=35):
    """R_protect - C_repeat for one reply. Every term is a measure in advice_metrics.

    Returns (reward, components) so the log shows WHICH term moved, which is the first
    place reward hacking shows up.
    """
    s = score_advice(text, prefix_text)
    if not s.get("spoke"):
        return -2.0, {"empty": 1}
    rep = repetition(text)
    comp = {
        # A grounding: names a risk that was actually raised ...
        "grounded": float(s["specific"] or (s["grounding"] > 0)),
        # ... and invents none. Weighted equal to grounding: inventing a risk is the
        # corpus's most common rejected defect, not a minor blemish.
        "unsupported": float(s["unsupported_claim"]),
        "actionable": float(s["actionable"]),
        "channel": float(s["names_channel"]),
        "long": float(s["n_words"] > max_words),
        "repeat": float(rep > 0.15),
        "no_stop": float(not terminated),
        "filler": float(s["filler_only"]),
    }
    r = (1.0 * comp["grounded"] - 1.0 * comp["unsupported"]
         + 0.5 * comp["actionable"] + 0.5 * comp["channel"]
         # 0.5 not 1.0: 19% of the gold advice itself runs past 35 words
         - 0.5 * comp["long"] - 1.0 * comp["repeat"]
         - 1.0 * comp["no_stop"] - 0.5 * comp["filler"])
    return r, comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    ap.add_argument("--sft-run", default="checkpoints/etpa_stage1_v1")
    ap.add_argument("--advice-run", default="runs/etpa_advice_v1",
                    help="stage-1b adapter: initialises the policy AND is the frozen "
                         "reference for the KL anchor")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--split", default="train")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--val-n", type=int, default=120)
    ap.add_argument("--max-points", type=int, default=2,
                    help="prompts per call; 2 x 974 calls keeps every call and fraud "
                         "type at a sixth of the stage-1b turn budget")
    ap.add_argument("--group", type=int, default=4, help="G, replies per prompt")
    ap.add_argument("--max-new", type=int, default=72)
    ap.add_argument("--beta", type=float, default=0.04, help="KL anchor weight")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--grad-accum", type=int, default=4, help="prompts per rank/step")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--report-every", type=int, default=5)
    ap.add_argument("--out", default="runs/etpa_grpo_advice_v1")
    a = ap.parse_args()

    import torch, torch.nn as nn, torch.nn.functional as F
    import torch.distributed as dist
    import soundfile as sf
    from transformers import AutoProcessor
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration as Thinker
    from peft import PeftModel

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

    def load_calls(r):
        return [json.loads(l) for l in
                open(os.path.join(r, "annotations", "calls.jsonl"), encoding="utf-8")
                if l.strip()]

    def with_prefix(ex, calls):
        """Attach the transcript heard so far: the reward's grounding reference.

        The transcript is privileged - the policy hears only audio - but it is used
        only to SCORE, never as input, exactly as advice_metrics.py does at eval.
        """
        by = {c["id"]: c for c in calls}
        for e in ex:
            c = by[e["id"]]
            e["prefix_text"] = " ".join(t.get("text", "") for t in c["turns"]
                                        if t["index"] <= e["turn"])
        return ex

    root = os.path.join(a.release, a.lang, a.split)
    tcalls = load_calls(root)
    ex = with_prefix(build_examples(tcalls, root), tcalls)
    random.Random(2).shuffle(ex)
    per = collections.Counter(); kept = []
    for e in ex:
        if per[e["id"]] < a.max_points:
            kept.append(e); per[e["id"]] += 1
    ex = kept[:a.limit] if a.limit else kept
    vroot = os.path.join(a.release, a.lang, a.val_split)
    vcalls = load_calls(vroot)
    vex = with_prefix(build_examples(vcalls, vroot), vcalls)
    random.Random(1).shuffle(vex)
    vper = collections.Counter(); vk = []
    for e in vex:
        if vper[e["id"]] < 1:
            vk.append(e); vper[e["id"]] += 1
    vex = vk[:a.val_n]
    log0(f"[grpo] {len(ex)} train prompts from {len(per)} calls  "
         f"{dict(collections.Counter(e['action'] for e in ex))}  "
         f"held-out {len(vex)} {a.val_split} prompts  world={world}  G={a.group}")
    if ddp:
        # equal shard sizes: every rank must reach every gradient sync the same number
        # of times, or the collective of the rank with one prompt more never returns
        ex = ex[: len(ex) // world * world]
        ex, vex = ex[rank::world], vex[rank::world]

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    pad = eos
    base = Thinker.from_pretrained(a.model, dtype=torch.bfloat16,
                                   device_map=dev_str, attn_implementation="sdpa")
    merged = PeftModel.from_pretrained(base, os.path.join(a.sft_run, "adapter"),
                                       is_trainable=False).merge_and_unload()
    model = PeftModel.from_pretrained(merged, os.path.join(a.advice_run, "adapter"),
                                      adapter_name="default", is_trainable=True)
    model.load_adapter(os.path.join(a.advice_run, "adapter"), adapter_name="ref",
                       is_trainable=False)
    model.set_adapter("default")
    # set_adapter flips requires_grad on the active adapter; pin the invariants anyway
    for n, p in model.named_parameters():
        p.requires_grad_(".default." in n and "lora_" in n
                         and "audio_tower" not in n and "visual" not in n)
    params = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in params)
    n_ref = sum(p.numel() for n, p in model.named_parameters() if ".ref." in n)
    log0(f"[grpo] trainable {n_tr/1e6:.2f} M (policy adapter), frozen reference "
         f"adapter {n_ref/1e6:.2f} M")
    assert n_tr > 0 and n_ref == n_tr, "policy and reference adapters must match"

    # LoRA dropout off: the reference is evaluated without it, and the KL must compare
    # the two policies, not the policy with and without noise.
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    opt = torch.optim.AdamW(params, lr=a.lr)
    sr = getattr(proc.feature_extractor, "sampling_rate", 16000)

    wav_cache = collections.OrderedDict()
    def wav_for(path):
        if path in wav_cache:
            wav_cache.move_to_end(path); return wav_cache[path]
        w, _ = sf.read(path, dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        wav_cache[path] = w
        while len(wav_cache) > 16:
            wav_cache.popitem(last=False)
        return w

    def prompt_inputs(e):
        audio = wav_for(e["audio_path"])[: int(e["audio_end_ms"] / 1000 * sr)]
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [
                    {"type": "audio", "audio": audio},
                    {"type": "text", "text": ASK.format(act=e["action"])}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True,
                                        tokenize=False)
        inp = proc(text=text, audio=[audio], sampling_rate=sr, return_tensors="pt")
        return {k: (v.to(model.device) if hasattr(v, "to") else v)
                for k, v in inp.items()}

    def rep(inp, n):
        return {k: (v.repeat(n, *([1] * (v.dim() - 1))) if torch.is_tensor(v) else v)
                for k, v in inp.items()}

    @torch.no_grad()
    def sample(inp, n, greedy=False):
        """n replies for one prompt. Returns token lists (eos included if reached)."""
        model.eval()
        model.config.use_cache = True
        kw = dict(do_sample=False) if greedy else dict(
            do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
        g = model.generate(**rep(inp, n), max_new_tokens=a.max_new,
                           eos_token_id=eos, pad_token_id=pad, use_cache=True, **kw)
        model.config.use_cache = False
        model.train()
        L = inp["input_ids"].shape[1]
        outs = []
        for row in g[:, L:].tolist():
            if eos in row:
                row = row[: row.index(eos) + 1]
            else:
                row = [x for x in row if x != pad]
            outs.append(row)
        return outs

    def text_of(ids):
        return tok.decode([x for x in ids if x != eos], skip_special_tokens=True).strip()

    def seq_logps(inp, resps, grad):
        """Per-token log-probs of each sampled reply, (G, T) plus a (G, T) mask."""
        G = len(resps)
        T = max(len(r) for r in resps)
        L = inp["input_ids"].shape[1]
        ids = torch.full((G, L + T), pad, dtype=torch.long, device=model.device)
        att = torch.zeros((G, L + T), dtype=torch.long, device=model.device)
        ids[:, :L] = inp["input_ids"]; att[:, :L] = 1
        for i, r in enumerate(resps):
            ids[i, L:L + len(r)] = torch.tensor(r, device=model.device)
            att[i, L:L + len(r)] = 1
        bi = rep(inp, G); bi["input_ids"] = ids; bi["attention_mask"] = att
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            lg = model(**bi, return_dict=True).logits[:, L - 1:L + T - 1, :].float()
            lp = torch.log_softmax(lg, -1).gather(
                -1, ids[:, L:].unsqueeze(-1)).squeeze(-1)
        return lp, att[:, L:].float()

    def val_eval():
        """Greedy reward and its components on held-out calls (all ranks)."""
        tot = collections.defaultdict(float)
        for e in vex:
            r = sample(prompt_inputs(e), 1, greedy=True)[0]
            R, comp = reward(text_of(r), e["prefix_text"], eos in r)
            tot["R"] += R; tot["n"] += 1
            for k, v in comp.items():
                tot[k] += v
        keys = ["R", "n", "grounded", "unsupported", "actionable", "channel",
                "long", "repeat", "no_stop", "filler", "empty"]
        t = torch.tensor([tot[k] for k in keys], device=model.device)
        if ddp:
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        n = max(float(t[1]), 1.0)
        return {k: round(float(v) / n, 4) for k, v in zip(keys, t) if k != "n"} | \
               {"n": int(t[1])}

    def sync():
        if ddp:
            for p in params:
                # a rank whose groups all tied has no grad yet; it must still join
                # the all-reduce, with zeros, or the other ranks wait forever
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad /= world

    def save(d):
        if rank == 0:
            model.save_pretrained(d, selected_adapters=["default"])

    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "train_log.jsonl"), "a", encoding="utf-8")
    sampf = open(os.path.join(a.out, "samples.jsonl"), "a", encoding="utf-8") \
        if rank == 0 else None
    def logrec(rec):
        if rank == 0:
            logf.write(json.dumps(rec) + "\n"); logf.flush()

    v = val_eval()
    log0(f"[grpo] VAL step 0 (= stage 1b): {v}")
    logrec({"step": 0, "val": v})

    run = collections.defaultdict(float); cnt = collections.Counter()
    t0, step, seen = time.time(), 0, 0
    opt.zero_grad()
    for e in ex:
        inp = prompt_inputs(e)
        resps = sample(inp, a.group)
        if not all(resps):
            resps = [r if r else [eos] for r in resps]
        scored = [reward(text_of(r), e["prefix_text"], eos in r) for r in resps]
        R = torch.tensor([s[0] for s in scored], device=model.device)
        if rank == 0:
            # every sampled reply with its reward: reward hacking is read off the
            # TEXT, long before any aggregate shows it
            sampf.write(json.dumps({"seen": seen, "id": e["id"], "turn": e["turn"],
                                    "action": e["action"],
                                    "replies": [[text_of(r), round(sc[0], 2)]
                                                for r, sc in zip(resps, scored)]})
                        + "\n"); sampf.flush()
        std = R.std(unbiased=False)
        seen += 1
        run["R"] += float(R.mean()); cnt["R"] += 1
        for _, comp in scored:
            for k, val in comp.items():
                run[k] += val; cnt[k] += 1
        if std < 1e-6:
            # all G replies tied: the group-relative advantage is zero, and so is the
            # gradient. Counted, not trained on - and the fraction is reported,
            # because a high value means G or the reward is too coarse to learn from.
            cnt["tied"] += 1
        else:
            adv = (R - R.mean()) / (std + 1e-4)
            # reference first, then policy (see module docstring on checkpointing)
            model.set_adapter("ref")
            ref_lp, _ = seq_logps(inp, resps, grad=False)
            model.set_adapter("default")
            for n_, p in model.named_parameters():
                p.requires_grad_(".default." in n_ and "lora_" in n_
                                 and "audio_tower" not in n_ and "visual" not in n_)
            lp, mask = seq_logps(inp, resps, grad=True)
            # k3 estimator of KL(pi || ref), unbiased and non-negative per token
            d = ref_lp - lp
            kl = (torch.exp(d) - d - 1.0) * mask
            pg = -(adv.unsqueeze(1) * lp * mask)
            loss = (pg + a.beta * kl).sum() / (len(resps) * a.max_new)
            (loss / a.grad_accum).backward()
            run["kl"] += float((kl.sum() / mask.sum()).detach()); cnt["kl"] += 1
            run["len"] += float(mask.sum(1).mean()); cnt["len"] += 1
        if seen % a.grad_accum == 0:
            sync()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(); step += 1
            run["gnorm"] += float(gn); cnt["gnorm"] += 1
            if step % a.report_every == 0:
                keys = ["R", "grounded", "unsupported", "actionable", "channel",
                        "long", "repeat", "no_stop", "kl", "len", "gnorm"]
                t = torch.tensor([run[k] for k in keys] + [cnt[k] for k in keys]
                                 + [cnt["tied"], cnt["R"]], device=model.device)
                if ddp:
                    dist.all_reduce(t, op=dist.ReduceOp.SUM)
                K = len(keys)
                rec = {"step": step, "prompts": seen * world}
                for i, k in enumerate(keys):
                    rec[k] = round(float(t[i]) / max(float(t[K + i]), 1), 4)
                rec["tied_frac"] = round(float(t[2 * K]) / max(float(t[2 * K + 1]), 1),
                                         3)
                rec["min_per_prompt"] = round((time.time() - t0) / 60 / max(seen, 1)
                                              * 1, 3)
                log0(f"[grpo] {rec}"); logrec(rec)
                run.clear(); cnt.clear()
            if a.save_every and step % a.save_every == 0:
                v = val_eval()
                save(os.path.join(a.out, f"step{step}", "adapter"))
                log0(f"[grpo] VAL step {step}: {v}  -> checkpoint step{step}")
                logrec({"step": step, "val": v})
            if a.steps and step >= a.steps:
                break
    v = val_eval()
    log0(f"[grpo] VAL final step {step}: {v}")
    logrec({"step": step, "val": v, "final": True})
    save(os.path.join(a.out, "adapter"))
    if rank == 0:
        json.dump({"stage": "3_grpo_utterance", "init_and_ref": a.advice_run,
                   "merged_from": a.sft_run, "G": a.group, "beta": a.beta,
                   "lr": a.lr, "steps": step, "prompts_total": seen * world,
                   "max_points": a.max_points,
                   "note": "R_protect - C_repeat on pi_U only, action held fixed; "
                           "fixed-lambda KL anchor (not Eq. 13's adaptive schedule). "
                           "Judge with judge_advice.py - the reward is lexical and "
                           "gameable."},
                  open(os.path.join(a.out, "meta.json"), "w"), indent=2)
        log0(f"[grpo] saved to {a.out}")
    if ddp:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
