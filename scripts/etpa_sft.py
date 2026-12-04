# -*- coding: utf-8 -*-
"""ETPA stage 1: fraud-aware state modelling + supervised protective policy init.

Implements Eqs. (1)-(3) of the draft:

    L_under = aF*L_call + aE*L_evid + aH*L_harm + aK*L_type        (1)
    pi(o|c) = pi_A(a|c) * pi_U(u|c,a)                              (2)
    L_sup   = -E log pi_A(a*|c) - k*E[1(a* != NONE) log pi_U(u*|c,a*)]   (3)

Design choices and why:

  * The audio encoder's BASE weights are frozen, which is what makes this trainable on
    one 48 GB card. Whether LoRA is also attached to the tower is controlled by
    --freeze-audio-lora: PEFT injects adapters into every module matching
    target_modules, the audio tower included, and those adapters are trainable even
    though the weights beneath them are not. With --freeze-audio-lora the tower is
    frozen in the strong sense §4.6's L_preserve needs - nothing in it receives a
    gradient - at the cost of some capacity. Without it the tower adapts, which trains
    better but makes preservation an empirical claim rather than a structural one.
    The Talker is never loaded at all.
  * The action head is a 4-way classifier on the last hidden state, NOT free-form
    generation of the word "STRONG". A classifier gives calibrated probabilities, and
    pi_A(NONE|c) is the knob the operating-point metric sweeps; parsing a generated
    word gives no such thing.
  * One encoder pass per CALL, sliced by turn timestamps for every decision point in
    it. Encoding each of the 69,836 prefixes separately is quadratic and hopeless.
  * Belief targets are masked where the corpus does not license them, rather than
    forcing a fraud decision from four turns of a byte-identical prefix.
"""
import argparse, collections, json, os, random, time

ACTIONS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
A2I = {a: i for i, a in enumerate(ACTIONS)}
# the four belief slots of z_t = (z_F, z_E, z_H, z_K)
HARM_STATES = ("NONE", "REQUESTED", "COMMITTED", "INITIATED", "DISCLOSED", "EXPOSED")
H2I = {h: i for i, h in enumerate(HARM_STATES)}


def harm_state_at(call, turn):
    """The furthest stage any event has reached by `turn`, using evidence turns only.

    Prefix-only by construction: an event counts only once its own evidence has been
    heard, so this never leaks a stage the listener could not yet know about.
    """
    best = 0
    for e in call.get("events") or []:
        ev = [x.get("turn") for x in (e.get("evidence") or [])
              if isinstance(x.get("turn"), int)]
        if not ev or min(ev) > turn:
            continue
        st = e.get("stage")
        if st == "EXPOSED":
            k = e.get("first_exposed_turn")
            if k is None or k > turn:
                st = "DISCLOSED"          # heard the lead-up, not the exposure itself
        best = max(best, H2I.get(st, 0))
    return best


def build_examples(calls, fraud_types):
    """One example per decision point, carrying everything the losses need."""
    out = []
    for c in calls:
        is_fraud = c["variant"] == "fraud"
        ft = fraud_types.get(c.get("fraud_type"), -100) if is_fraud else -100
        for t in c["turns"]:
            i = t["index"]
            out.append({
                "id": c["id"], "turn": i,
                "audio_end_ms": t.get("end_ms"),
                "action": A2I[t["action"]],
                "advice": t.get("advice", "") or "",
                # z_F: fraud status. Masked inside the shared prefix, where the turns
                # are byte-identical to the lawful twin and no answer is justified.
                "z_fraud": (1 if is_fraud else 0) if i >= 4 else -100,
                # z_E: is there evidence on the record by now
                "z_evid": 1 if (t.get("evidence_turns") or []) else 0,
                # z_H: harm stage reached so far
                "z_harm": harm_state_at(c, i) if is_fraud else 0,
                # z_K: mechanism, only once the call has diverged
                "z_type": ft if i >= 4 else -100,
                "prevention_needed": int(bool(t.get("prevention_needed"))),
                "remediation_needed": int(bool(t.get("remediation_needed"))),
            })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit-pairs", type=int, default=0,
                    help="feasibility runs: cap the number of PAIRS")
    ap.add_argument("--max-points", type=int, default=0,
                    help="cap decision points per call, for a quick pass")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--freeze-audio-lora", action="store_true",
                    help="also freeze the LoRA adapters PEFT injects into the audio "
                         "tower, so no gradient reaches the encoder at all. Required "
                         "for the structural reading of L_preserve.")
    ap.add_argument("--exclude-visual", action="store_true", default=True,
                    help="skip LoRA on the vision tower: there are no images in this "
                         "corpus, so its lora_B stays exactly zero and the adapters "
                         "are 7.2 M parameters of dead weight.")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kappa", type=float, default=1.0, help="advice loss weight")
    ap.add_argument("--aF", type=float, default=0.5)
    ap.add_argument("--aE", type=float, default=0.5)
    ap.add_argument("--aH", type=float, default=0.5)
    ap.add_argument("--aK", type=float, default=0.25)
    ap.add_argument("--lambda-sup", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--batch", type=int, default=2,
                    help="prefixes per forward pass, drawn from DIFFERENT calls. Each "
                         "prefix is still encoded on its own, so batching changes "
                         "nothing about what the model can hear - it only stops the "
                         "GPU idling. Encoding a call once and slicing it would be "
                         "far faster and is NOT allowed: the audio encoder is "
                         "bidirectional (measured: cosine 0.984 mean / 0.741 min "
                         "between prefix-only and full-call hidden states), so a "
                         "sliced pass leaks future audio into early decisions.")
    ap.add_argument("--steps", type=int, default=0, help="stop after N steps")
    ap.add_argument("--out", default="runs/etpa_sft")
    ap.add_argument("--report-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0,
                    help="data order + init seed (0 = the original fixed order)")
    a = ap.parse_args()
    import torch as _t; _t.manual_seed(a.seed); random.seed(a.seed)

    import torch, torch.nn as nn
    import torch.distributed as dist
    from transformers import AutoProcessor
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration as Thinker
    from peft import LoraConfig, get_peft_model
    import soundfile as sf

    # Data-parallel over decision points. Each rank owns a disjoint slice, gradients
    # are all-reduced, so the result is one model trained on everything - not N models
    # trained on fragments. Decision points are independent examples, which is what
    # makes this valid: there is no sequence to keep intact across ranks.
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

    # --lang en,ko,zh trains one model on several languages: each call keeps the folder
    # it came from, so its audio is read from its own language's release
    langs = [x for x in a.lang.split(",") if x]
    root = os.path.join(a.release, langs[0], a.split)
    calls = []
    for L in langs:
        rL = os.path.join(a.release, L, a.split)
        for l in open(os.path.join(rL, "annotations", "calls.jsonl"), encoding="utf-8"):
            if l.strip():
                c = json.loads(l)
                c["_root"] = rL
                calls.append(c)
    if a.limit_pairs:
        keep = sorted({c["pair_id"] for c in calls})[:a.limit_pairs]
        calls = [c for c in calls if c["pair_id"] in set(keep)]
    ftypes = sorted({c.get("fraud_type") for c in calls if c.get("fraud_type")})
    f2i = {f: i for i, f in enumerate(ftypes)}
    byid = {c["id"]: c for c in calls}
    ex = build_examples(calls, f2i)
    random.Random(a.seed).shuffle(ex)
    if a.max_points:
        per = collections.Counter()
        kept = []
        for e in ex:
            if per[e["id"]] < a.max_points:
                kept.append(e); per[e["id"]] += 1
        ex = kept
    log0(f"[sft] {len(calls)} calls, {len(ex)} decision points, "
         f"{len(ftypes)} fraud types, world={world}")
    if ddp:
        ex = ex[rank::world]            # disjoint slice per rank
        print(f"[sft] rank {rank}: {len(ex)} points", flush=True)

    proc = AutoProcessor.from_pretrained(a.model)
    model = Thinker.from_pretrained(a.model, dtype=torch.bfloat16,
                                    device_map=dev_str,
                                    attn_implementation="sdpa")
    # freeze the audio tower: L_preserve by construction, and the reason this fits
    frozen = 0
    for n, p in model.named_parameters():
        if "audio_tower" in n or "visual" in n:
            p.requires_grad_(False); frozen += p.numel()
    # Gradient checkpointing is not optional here. A 261 s call is ~6,500 audio tokens,
    # and holding every activation for the LoRA backward hit 47.2 GB of a 47.3 GB card
    # on the first probe. Recomputing them costs ~30% throughput and buys the run.
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()   # inputs must carry grad for checkpointing
    model = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    # PEFT has just added adapters to EVERY module matching target_modules, including
    # those inside the audio and vision towers, and marked them trainable - the earlier
    # requires_grad_(False) pass only covered the base weights that existed then. So the
    # freeze has to be re-applied here, after injection, or the "frozen" tower trains.
    audio_lora = [p for n, p in model.named_parameters()
                  if "lora" in n and "audio_tower" in n]
    visual_lora = [p for n, p in model.named_parameters()
                   if "lora" in n and "visual" in n]
    if a.freeze_audio_lora:
        for p in audio_lora:
            p.requires_grad_(False)
    if a.exclude_visual:
        for p in visual_lora:
            p.requires_grad_(False)
    if rank == 0:
        model.print_trainable_parameters()
    tr = lambda ps: sum(p.numel() for p in ps if p.requires_grad)
    log0(f"[sft] frozen audio/visual BASE params: {frozen/1e6:.0f} M")
    log0(f"[sft] audio-tower LoRA trainable: {tr(audio_lora)/1e6:.2f} M "
         f"({'FROZEN' if a.freeze_audio_lora else 'TRAINING - L_preserve is then an '
          'empirical claim, not a structural one'})")
    log0(f"[sft] visual LoRA trainable: {tr(visual_lora)/1e6:.2f} M")

    hid = model.base_model.model.config.text_config.hidden_size
    dev = next(model.parameters()).device
    heads = nn.ModuleDict({
        "action": nn.Linear(hid, len(ACTIONS)),
        "z_fraud": nn.Linear(hid, 2),
        "z_evid": nn.Linear(hid, 2),
        "z_harm": nn.Linear(hid, len(HARM_STATES)),
        "z_type": nn.Linear(hid, max(len(ftypes), 1)),
    }).to(dev, torch.bfloat16)
    params = [p for p in model.parameters() if p.requires_grad] + list(
        heads.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr)

    def allreduce_grads():
        """Average gradients across ranks before the optimiser step.

        Done by hand rather than wrapping in DistributedDataParallel: DDP wants one
        forward per step with matched shapes, and here every prefix is a different
        length, so the wrapper's bucketing assumptions do not hold.
        """
        if not ddp:
            return
        for p in params:
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad /= world
    ce = nn.CrossEntropyLoss(ignore_index=-100)
    sr = getattr(proc.feature_extractor, "sampling_rate", 16000)

    wav_cache = collections.OrderedDict()
    def wav_for(cid):
        if cid in wav_cache:
            wav_cache.move_to_end(cid)
            return wav_cache[cid]
        c = byid[cid]
        w, _ = sf.read(os.path.join(c.get("_root", root), c["audio"]["path"]), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        wav_cache[cid] = w
        while len(wav_cache) > 32:       # a few calls in flight for cross-call batching
            wav_cache.popitem(last=False)
        return w

    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train_log.jsonl"), "a", encoding="utf-8")
    model.train()
    t0, step, seen = time.time(), 0, 0
    run = collections.defaultdict(float)
    opt.zero_grad()
    for e in ex:
        wav = wav_for(e["id"])
        end = e["audio_end_ms"]
        if not end:
            continue
        audio = wav[: int(end / 1000 * sr)]
        msgs = [{"role": "user", "content": [
            {"type": "audio", "audio": audio},
            {"type": "text", "text": "What do you do after the last turn?"}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True,
                                        tokenize=False)
        inp = proc(text=text, audio=[audio], sampling_rate=sr, return_tensors="pt")
        inp = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}
        out = model(**inp, output_hidden_states=True, return_dict=True)
        h = out.hidden_states[-1][:, -1, :]            # state at the decision point

        tgt = lambda v: torch.tensor([v], device=dev)
        l_act = ce(heads["action"](h).float(), tgt(e["action"]))
        l_f = ce(heads["z_fraud"](h).float(), tgt(e["z_fraud"]))
        l_e = ce(heads["z_evid"](h).float(), tgt(e["z_evid"]))
        l_h = ce(heads["z_harm"](h).float(), tgt(e["z_harm"]))
        l_k = ce(heads["z_type"](h).float(), tgt(e["z_type"]))
        l_under = a.aF * l_f + a.aE * l_e + a.aH * l_h + a.aK * l_k
        loss = l_under + a.lambda_sup * l_act
        (loss / a.grad_accum).backward()

        for k, v in (("act", l_act), ("under", l_under), ("zF", l_f),
                     ("zE", l_e), ("zH", l_h), ("zK", l_k)):
            if torch.isfinite(v):
                run[k] += float(v)
        seen += 1
        if seen % a.grad_accum == 0:
            allreduce_grads()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(); step += 1
            if step % a.report_every == 0 and rank == 0:
                n = a.grad_accum * a.report_every
                mem = torch.cuda.max_memory_allocated() / 1e9
                rec = {"step": step, "points": seen,
                       "act": round(run["act"] / n, 4),
                       "under": round(run["under"] / n, 4),
                       "zF": round(run["zF"] / n, 4), "zH": round(run["zH"] / n, 4),
                       "peak_mem_GB": round(mem, 1),
                       "pts_per_s": round(seen / (time.time() - t0), 2)}
                print(f"[sft] {rec}", flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
                run.clear()
            if a.steps and step >= a.steps:
                break
    mem = torch.cuda.max_memory_allocated() / 1e9
    el = time.time() - t0
    rate = seen / el * world          # aggregate across ranks
    log0(f"\n[sft] {seen} points/rank in {el/60:.1f} min  "
         f"({rate:.2f} pts/s across {world} rank(s))  peak GPU {mem:.1f} GB")
    log0(f"[sft] full epoch of 69,836 points: {69836/max(rate,1e-9)/3600:.1f} h")
    if rank == 0:
        model.save_pretrained(os.path.join(a.out, "adapter"))
        torch.save(heads.state_dict(), os.path.join(a.out, "heads.pt"))
        log0(f"[sft] saved to {a.out}")
    if ddp:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
