# -*- coding: utf-8 -*-
"""ETPA stage 2: preference alignment over actions AND utterances.

Implements the draft's stage-2 objective

    lambda_T * L_traj + lambda_E * L_event + lambda_C * L_contrast

on top of the stage-1 checkpoint. Three things here are decisions, not details:

  * The REFERENCE POLICY IS STAGE 1, not the base backbone. PEFT makes it tempting to
    call `disable_adapter()` and treat that as the reference "for free", but that hands
    back the untrained model: the KL term would then pull the policy away from
    everything stage 1 learned rather than refining it. The reference is frozen, so its
    log-probs are computed once by `--cache-ref` and read from disk - exact, and cheaper
    than a second forward per candidate.

  * The policy scores a full output o = (a, u), per Eq. 2: pi(o|c) = pi_A(a|c)*pi_U(u|c,a).
    pi_A is the stage-1 action head; pi_U is the backbone's own LM over the advice text.
    Stage 1 never trained pi_U - `--kappa` was wired to nothing - so the utterance
    channel enters the objective here for the first time. Advice token log-probs are
    length-normalised before being added to an action log-prob, because a 40-token
    warning would otherwise outweigh the action term by an order of magnitude purely
    through length.

  * L_contrast is the restraint comparison, and it is the term that cannot be expressed
    as a label. On a lawful twin the chosen output is SILENCE and the rejected one is a
    fluent, plausible warning. Nothing in stage 1's cross-entropy can teach "this
    reasonable-sounding warning is wrong here"; only a preference can.
"""
import argparse, collections, json, os, random, time

ACTIONS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
A2I = {a: i for i, a in enumerate(ACTIONS)}
PROMPT = "What do you do after the last turn?"


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def build_units(root, split, want_traj=True, want_pref=True):
    """Flatten stage-2 data into comparison units, each a (chosen, rejected) pair.

    A unit is either
      kind='traj'     one trajectory pair: tau_plus vs tau_minus, several turns each,
                      scored as a SUM of log-probs over the run (that is what makes it
                      a trajectory preference rather than a bag of turn preferences)
      kind='point'    one per-turn record: chosen vs one rejected candidate
    `tag` carries which objective the unit belongs to so the three lambdas can be
    applied separately and reported separately.
    """
    ann = os.path.join(root, "annotations")
    units = []
    if want_traj:
        for i, r in enumerate(load_jsonl(os.path.join(ann, "trajectories.jsonl"))):
            units.append({"kind": "traj", "tag": "traj", "id": r["id"],
                          # one call carries up to 5 trajectory rows, one per defect,
                          # so the call id alone is not a key
                          "uid": f"traj::{r['id']}::{i}::{r['defect']}",
                          "defect": r["defect"],
                          "chosen": [{"turn": x["turn"], "action": x["action"],
                                      "response": x.get("response") or ""}
                                     for x in r["tau_plus"]],
                          "rejected": [{"turn": x["turn"], "action": x["action"],
                                        "response": x.get("response") or ""}
                                       for x in r["tau_minus"]]})
    if want_pref:
        for r in load_jsonl(os.path.join(ann, "preferences.jsonl")):
            dps = set(r.get("decision_points") or [])
            # restraint records live on the lawful twin and are the contrast term;
            # everything else is an event-window preference inside a fraud call
            tag = "contrast" if ("restraint" in dps or r["variant"] == "benign") \
                else "event"
            ch = r.get("chosen") or {}
            for j, rej in enumerate(r.get("rejected") or []):
                units.append({"kind": "point", "tag": tag, "id": r["id"],
                              # the candidate index matters: one record may carry
                              # several rejected candidates at the SAME turn, and a
                              # key without it would merge their reference log-probs
                              "uid": f"{r['record_id']}::rej{j}",
                              "defect": rej.get("reject_family") or "",
                              "chosen": [{"turn": r["turn"],
                                          "action": ch.get("action", "NONE"),
                                          "response": ch.get("response") or ""}],
                              "rejected": [{"turn": r["turn"],
                                            "action": rej.get("action", "NONE"),
                                            "response": rej.get("response") or ""}]})
    return units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    ap.add_argument("--sft-run", default="runs/etpa_sft_full",
                    help="stage-1 checkpoint: its adapter/ and heads.pt initialise "
                         "the policy AND define the reference")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--split", default="train")
    ap.add_argument("--beta", type=float, default=0.1, help="DPO temperature")
    ap.add_argument("--kappa", type=float, default=0.5,
                    help="weight on the length-normalised utterance log-prob in "
                         "log pi(o|c); 0 scores actions only")
    ap.add_argument("--lambda-traj", type=float, default=1.0)
    ap.add_argument("--lambda-event", type=float, default=1.0)
    ap.add_argument("--lambda-contrast", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--report-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=0,
                    help="also save an intermediate adapter every N steps. Worth "
                         "doing here: 96% of the comparison units are already correct "
                         "at a median ~9 nats, so most of DPO's gradient mass lands on "
                         "pairs that need no fixing and simply drives their margin "
                         "wider. That is how DPO over-optimises - the loss keeps "
                         "falling while the policy degrades - so whether stage 2 helped "
                         "can depend on WHERE you stop. Without intermediate saves the "
                         "only answerable question is about the endpoint.")
    ap.add_argument("--cache-ref", default="",
                    help="write reference log-probs to this path and exit")
    ap.add_argument("--ref-cache", default="",
                    help="read reference log-probs from this path")
    ap.add_argument("--max-ref-margin", type=float, default=0.0,
                    help="skip units the reference already ranks correctly by more "
                         "than this many nats. DPO's gradient scales with "
                         "sigmoid(-beta*margin), so beyond ~10 nats at beta=0.1 the "
                         "update is numerically nil and the forward pass is wasted. "
                         "Measured on this corpus: 96.5%% of units are already correct "
                         "and 7.8%% are fully saturated, so the default 0 (keep "
                         "everything) is honest but slow. Report whatever value is "
                         "used - it changes the effective training set.")
    ap.add_argument("--out", default="runs/etpa_dpo")
    ap.add_argument("--seed", type=int, default=0,
                    help="data order + init seed (0 = the original fixed order)")
    a = ap.parse_args()
    import torch as _t; _t.manual_seed(a.seed); random.seed(a.seed)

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

    langs = [x for x in a.lang.split(",") if x]        # --lang en,ko,zh: one multilingual run
    root = os.path.join(a.release, langs[0], a.split)
    calls, units = {}, []
    for L in langs:
        rL = os.path.join(a.release, L, a.split)
        for c in load_jsonl(os.path.join(rL, "annotations", "calls.jsonl")):
            c["_root"] = rL
            calls[c["id"]] = c
        units += build_units(rL, a.split)
    random.Random(a.seed).shuffle(units)
    if a.limit:
        units = units[:a.limit]
    caching = bool(a.cache_ref)
    if ddp:
        units = units[rank::world]
    by_tag = collections.Counter(u["tag"] for u in units)
    log0(f"[dpo] {len(units)} comparison units  {dict(by_tag)}  world={world}")

    proc = AutoProcessor.from_pretrained(a.model)
    base = Thinker.from_pretrained(a.model, dtype=torch.bfloat16,
                                   device_map=dev_str, attn_implementation="sdpa")
    for n, p in base.named_parameters():
        if "audio_tower" in n or "visual" in n:
            p.requires_grad_(False)
    model = PeftModel.from_pretrained(base, os.path.join(a.sft_run, "adapter"),
                                      is_trainable=not caching)
    dev = next(model.parameters()).device
    sd = torch.load(os.path.join(a.sft_run, "heads.pt"), map_location="cpu")
    hid = sd["action.weight"].shape[1]
    heads = nn.ModuleDict({
        "action": nn.Linear(hid, len(ACTIONS)),
        "z_fraud": nn.Linear(hid, 2), "z_evid": nn.Linear(hid, 2),
        "z_harm": nn.Linear(hid, 6),
        "z_type": nn.Linear(hid, sd["z_type.weight"].shape[0])})
    heads.load_state_dict(sd)
    heads = heads.to(dev, torch.bfloat16)

    if caching:
        model.eval(); heads.eval()
    else:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.train()
        # The reference log-probs in the cache were computed under model.eval(), i.e.
        # with LoRA dropout OFF. train() turns it back on, so a policy forward would
        # carry noise the cached reference does not, and that noise lands directly in
        # margin = (pc - rc) - (pr - rr). It is symmetric, so it biases nothing, but it
        # is large next to the margins that matter: the already-correct units sit at a
        # median ~9 nats and would survive it, while the ~6% of units near margin 0 are
        # the only ones still producing gradient and are exactly the ones it would
        # drown. Policy and reference have to be measured under the same conditions, so
        # dropout goes to zero rather than the cache being recomputed in train mode.
        n_do = 0
        for mod in model.modules():
            if isinstance(mod, nn.Dropout) and mod.p > 0:
                mod.p = 0.0
                n_do += 1
        log0(f"[dpo] disabled {n_do} dropout layers to match the eval-mode "
             f"reference cache")
    sr = getattr(proc.feature_extractor, "sampling_rate", 16000)

    wav_cache = collections.OrderedDict()
    def wav_for(cid):
        if cid in wav_cache:
            wav_cache.move_to_end(cid); return wav_cache[cid]
        w, _ = sf.read(os.path.join(calls[cid].get("_root", root), calls[cid]["audio"]["path"]),
                       dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        wav_cache[cid] = w
        while len(wav_cache) > 24:
            wav_cache.popitem(last=False)
        return w

    def end_ms_of(cid, turn):
        for t in calls[cid]["turns"]:
            if t["index"] == turn:
                return t.get("end_ms")
        return None

    def logp_of(cid, step, grad):
        """log pi(o|c) for one decision: action log-prob + kappa * mean token log-prob.

        The utterance term is a mean over tokens, not a sum: summing would let a long
        warning dominate the action term through length alone, and DPO would then
        prefer verbosity over correctness.
        """
        end = end_ms_of(cid, step["turn"])
        if not end:
            return None
        audio = wav_for(cid)[: int(end / 1000 * sr)]
        msgs = [{"role": "user", "content": [
            {"type": "audio", "audio": audio}, {"type": "text", "text": PROMPT}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True,
                                        tokenize=False)
        resp = (step.get("response") or "").strip()
        full = text + resp
        inp = proc(text=full, audio=[audio], sampling_rate=sr, return_tensors="pt")
        inp = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}
        n_resp = 0
        if resp:
            n_resp = len(proc.tokenizer(resp, add_special_tokens=False)["input_ids"])
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out = model(**inp, output_hidden_states=True, return_dict=True)
            ids = inp["input_ids"]
            # the decision state is the last PROMPT token, so when advice tokens are
            # appended the action head must still read the position before them
            cut = ids.shape[1] - n_resp - 1
            h = out.hidden_states[-1][:, cut, :]
            lp = F.log_softmax(heads["action"](h).float(), -1)[0,
                                                               A2I[step["action"]]]
            if n_resp and a.kappa:
                lg = F.log_softmax(out.logits[:, -n_resp - 1:-1, :].float(), -1)
                tgt = ids[:, -n_resp:]
                tok = lg.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean()
                lp = lp + a.kappa * tok
        return lp

    def run_logp(cid, steps, grad):
        tot, n = None, 0
        for s in steps:
            v = logp_of(cid, s, grad)
            if v is None:
                continue
            tot = v if tot is None else tot + v
            n += 1
        return (tot, n)

    # ---------------------------------------------------------------- cache pass
    if caching:
        os.makedirs(os.path.dirname(a.cache_ref) or ".", exist_ok=True)
        path = a.cache_ref + (f".rank{rank}" if ddp else "")
        t0 = time.time()
        with open(path, "w", encoding="utf-8") as fh:
            for i, u in enumerate(units):
                cw, nc = run_logp(u["id"], u["chosen"], False)
                rw, nr = run_logp(u["id"], u["rejected"], False)
                if cw is None or rw is None:
                    continue
                fh.write(json.dumps({"uid": u["uid"], "id": u["id"],
                                     "tag": u["tag"], "kind": u["kind"],
                                     "defect": u["defect"],
                                     "ref_chosen": float(cw),
                                     "ref_rejected": float(rw)}) + "\n")
                if (i + 1) % 50 == 0:
                    el = time.time() - t0
                    print(f"[ref] rank{rank} {i+1}/{len(units)} "
                          f"{(i+1)/el:.2f} u/s", flush=True)
        print(f"[ref] rank{rank} wrote {path}", flush=True)
        if ddp:
            dist.barrier(); dist.destroy_process_group()
        return

    # ---------------------------------------------------------------- train pass
    ref = {}
    if a.ref_cache:
        for p in sorted([a.ref_cache] + [a.ref_cache + f".rank{i}"
                                         for i in range(8)]):
            if os.path.exists(p):
                for r in load_jsonl(p):
                    ref[r["uid"]] = (r["ref_chosen"], r["ref_rejected"])
        log0(f"[dpo] reference cache: {len(ref)} units")
    if not ref:
        raise SystemExit("stage 2 needs --ref-cache; run --cache-ref first")

    params = [p for p in model.parameters() if p.requires_grad] + \
             list(heads.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr)
    LAM = {"traj": a.lambda_traj, "event": a.lambda_event,
           "contrast": a.lambda_contrast}
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "train_log.jsonl"), "a", encoding="utf-8")
    run = collections.defaultdict(float)
    cnt = collections.Counter()
    t0, step, seen = time.time(), 0, 0
    opt.zero_grad()
    skipped = collections.Counter()
    for u in units:
        key = u["uid"]
        if key not in ref:
            skipped["no_ref"] += 1
            continue
        rc, rr = ref[key]
        if a.max_ref_margin and (rc - rr) > a.max_ref_margin:
            skipped["saturated"] += 1
            continue
        pc, _ = run_logp(u["id"], u["chosen"], True)
        pr, _ = run_logp(u["id"], u["rejected"], True)
        if pc is None or pr is None:
            continue
        # DPO: -log sigmoid(beta * [(policy - ref)_chosen - (policy - ref)_rejected])
        margin = (pc - rc) - (pr - rr)
        loss_u = -F.logsigmoid(a.beta * margin)
        lam = LAM.get(u["tag"], 1.0)
        (lam * loss_u / a.grad_accum).backward()
        run[u["tag"]] += float(loss_u); cnt[u["tag"]] += 1
        run["margin"] += float(margin); cnt["margin"] += 1
        # the margin alone cannot tell the two DPO regimes apart: it grows both when
        # the chosen response is made more likely (what we want) and when the rejected
        # one is simply crushed (which costs general fluency and would wreck the advice
        # channel stage 2 exists to improve). d_chosen and d_rejected separate them -
        # if d_rejected dives while d_chosen is flat, the margin is a lie.
        run["d_chosen"] += float(pc) - rc; cnt["d_chosen"] += 1
        run["d_rejected"] += float(pr) - rr; cnt["d_rejected"] += 1
        run["acc"] += float(margin > 0); cnt["acc"] += 1
        seen += 1
        if seen % a.grad_accum == 0:
            if ddp:
                for p in params:
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                        p.grad /= world
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(); step += 1
            if step % a.report_every == 0 and rank == 0:
                rec = {"step": step, "units": seen,
                       "acc": round(run["acc"] / max(cnt["acc"], 1), 4),
                       "margin": round(run["margin"] / max(cnt["margin"], 1), 4),
                       "d_chosen": round(run["d_chosen"] /
                                         max(cnt["d_chosen"], 1), 4),
                       "d_rejected": round(run["d_rejected"] /
                                           max(cnt["d_rejected"], 1), 4),
                       "mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                       "u_per_s": round(seen / (time.time() - t0), 2)}
                for k in ("traj", "event", "contrast"):
                    if cnt[k]:
                        rec[k] = round(run[k] / cnt[k], 4)
                print(f"[dpo] {rec}", flush=True)
                logf.write(json.dumps(rec) + "\n"); logf.flush()
                run.clear(); cnt.clear()
            if a.save_every and step % a.save_every == 0 and rank == 0:
                d = os.path.join(a.out, f"step{step}")
                model.save_pretrained(os.path.join(d, "adapter"))
                torch.save(heads.state_dict(), os.path.join(d, "heads.pt"))
                log0(f"[dpo] checkpoint -> {d}")
            if a.steps and step >= a.steps:
                break
    log0(f"[dpo] trained on {seen} units; skipped {dict(skipped)} "
         f"(max_ref_margin={a.max_ref_margin})")
    if rank == 0:
        model.save_pretrained(os.path.join(a.out, "adapter"))
        torch.save(heads.state_dict(), os.path.join(a.out, "heads.pt"))
        log0(f"[dpo] saved to {a.out}")
    if ddp:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
