# -*- coding: utf-8 -*-
"""Score a trained ETPA policy under the same streaming protocol as the baselines.

The point of keeping this separate from scripts/etpa_sft.py is that eval must not
inherit a single convenience from training. Two things in particular:

  * Audio is truncated at the decision point and re-encoded, exactly as
    scripts/stream_alm.py does for the zero-shot rows. The encoder attends
    bidirectionally within its window, so handing it the whole call and reading off
    position t would let a decision at second 5 attend to second 25. Re-encoding is
    ~17x the compute and it is the only protocol whose timing numbers mean anything.
  * The action comes from argmax of the trained 4-way head, not from parsing a
    generated word. That is what stage 1 supervised, and it is what the operating-point
    sweep needs: pi_A(NONE|c) has to be a probability.

Emits the same per-turn JSONL as stream_alm.py so one scorer reads both, plus the
belief heads' predictions, which are free here and diagnose whether a wrong action
came from misreading the call or from mapping a correct reading to the wrong tier.
"""
import argparse, json, os, time

ACTIONS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
HARM_STATES = ("NONE", "REQUESTED", "COMMITTED", "INITIATED", "DISCLOSED", "EXPOSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    ap.add_argument("--run", default="runs/etpa_sft_full",
                    help="directory holding adapter/ and heads.pt")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--generate-advice", action="store_true",
                    help="also decode the utterance pi_U when the action is not NONE. "
                         "Off by default: stage 1 never trained the advice channel, "
                         "so decoding it there only produces base-model text that no "
                         "objective shaped, and it costs a second forward pass per "
                         "spoken turn. Stage 2 onward it must be ON, or an advice "
                         "gain is unmeasurable.")
    ap.add_argument("--max-new", type=int, default=64,
                    help="gold advice runs ~30 words / ~45 tokens; 64 leaves room "
                         "without inviting a run-on")
    ap.add_argument("--advice-run", default="",
                    help="a stage-1b run (etpa_advice_sft.py). The --run adapter is "
                         "then MERGED and this adapter loaded on top: the action is "
                         "read with it disabled (the stage-1 policy) and the advice "
                         "decoded with it enabled. Implies --generate-advice.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.advice_run:
        a.generate_advice = True

    import torch, torch.nn as nn
    import soundfile as sf
    from transformers import AutoProcessor
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration as Thinker
    from peft import PeftModel

    root = os.path.join(a.release, a.lang, a.split)
    calls = [json.loads(l) for l in
             open(os.path.join(root, "annotations", "calls.jsonl"), encoding="utf-8")
             if l.strip()]
    # round-robin, so a shard sees a mix of fraud types and call lengths rather than
    # one worker drawing every long call
    if a.shards > 1:
        calls = [c for i, c in enumerate(calls) if i % a.shards == a.shard]
    if a.limit:
        calls = calls[:a.limit]

    proc = AutoProcessor.from_pretrained(a.model)
    model = Thinker.from_pretrained(a.model, dtype=torch.bfloat16,
                                    device_map=a.device,
                                    attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, os.path.join(a.run, "adapter")).eval()
    adv_prompt = None
    if a.advice_run:
        # same merge the trainer did, so "adapter disabled" is the stage-1 policy the
        # advice adapter was trained on top of; prompts are imported, not retyped, so
        # eval cannot drift from training
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from etpa_advice_sft import SYSTEM as ADV_SYSTEM, ASK as ADV_ASK
        model = model.merge_and_unload()
        model = PeftModel.from_pretrained(
            model, os.path.join(a.advice_run, "adapter")).eval()
        adv_prompt = (ADV_SYSTEM, ADV_ASK)
    dev = next(model.parameters()).device

    sd = torch.load(os.path.join(a.run, "heads.pt"), map_location="cpu")
    hid = sd["action.weight"].shape[1]
    heads = nn.ModuleDict({
        "action": nn.Linear(hid, len(ACTIONS)),
        "z_fraud": nn.Linear(hid, 2),
        "z_evid": nn.Linear(hid, 2),
        "z_harm": nn.Linear(hid, len(HARM_STATES)),
        # width is whatever stage 1 happened to see; read it off the checkpoint rather
        # than rebuilding the fraud-type index, which would differ across splits
        "z_type": nn.Linear(hid, sd["z_type.weight"].shape[0]),
    })
    heads.load_state_dict(sd)
    heads = heads.to(dev, torch.bfloat16).eval()

    sr = getattr(proc.feature_extractor, "sampling_rate", 16000)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = 0
    with open(a.out, "w", encoding="utf-8") as fh:
        for c in calls:
            path = os.path.join(root, c["audio"]["path"])
            if not os.path.exists(path):
                continue
            wav, _sr = sf.read(path, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            decs = []
            for t in c["turns"]:
                end = t.get("end_ms")
                if not end:
                    continue
                t0 = time.time()
                audio = wav[: int(end / 1000 * sr)]
                # the prompt is the one stage 1 trained under, verbatim; a different
                # wording at eval time is a different conditional distribution
                msgs = [{"role": "user", "content": [
                    {"type": "audio", "audio": audio},
                    {"type": "text", "text": "What do you do after the last turn?"}]}]
                text = proc.apply_chat_template(msgs, add_generation_prompt=True,
                                                tokenize=False)
                inp = proc(text=text, audio=[audio], sampling_rate=sr,
                           return_tensors="pt")
                inp = {k: (v.to(dev) if hasattr(v, "to") else v)
                       for k, v in inp.items()}
                import contextlib
                act_ctx = (model.disable_adapter() if adv_prompt
                           else contextlib.nullcontext())
                with torch.inference_mode(), act_ctx:
                    out = model(**inp, output_hidden_states=True, return_dict=True)
                    h = out.hidden_states[-1][:, -1, :]
                    logits = heads["action"](h).float()[0]
                    p_none = float(torch.softmax(logits, -1)[0])
                    act = ACTIONS[int(logits.argmax())]
                    zf = int(heads["z_fraud"](h).float().argmax())
                    zh = int(heads["z_harm"](h).float().argmax())
                # the decision is COMPLETE here, so stop the clock before any
                # decoding: latency_s must stay the time to choose an action, or it
                # stops being comparable with the runs that decoded nothing
                dec_lat = round(time.time() - t0, 3)
                advice, gen_lat = "", None
                if a.generate_advice and act != "NONE":
                    tg = time.time()
                    # Greedy, and continuing the SAME prompt the action was read
                    # from - in training the advice tokens were scored as a plain
                    # continuation of this exact string with the action supplied by
                    # the head, not written into the text. Decoding from any other
                    # context would measure a distribution the objective never saw.
                    ginp = inp
                    if adv_prompt:
                        # the advice adapter was trained under its own system prompt
                        # with the chosen action named; decode under exactly that
                        gm = [{"role": "system", "content": [
                                  {"type": "text", "text": adv_prompt[0]}]},
                              {"role": "user", "content": [
                                  {"type": "audio", "audio": audio},
                                  {"type": "text",
                                   "text": adv_prompt[1].format(act=act)}]}]
                        gt = proc.apply_chat_template(
                            gm, add_generation_prompt=True, tokenize=False)
                        ginp = proc(text=gt, audio=[audio], sampling_rate=sr,
                                    return_tensors="pt")
                        ginp = {k: (v.to(dev) if hasattr(v, "to") else v)
                                for k, v in ginp.items()}
                    # Stop on the chat terminator explicitly. This checkpoint's
                    # generation_config has eos_token_id = None, so without it
                    # generate() runs past <|im_end|> to max_new_tokens, and
                    # skip_special_tokens then deletes the terminator - a model that
                    # HAD stopped reads as one that rambled into the next turn.
                    eos = proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
                    with torch.inference_mode():
                        gen = model.generate(**ginp, max_new_tokens=a.max_new,
                                             do_sample=False, eos_token_id=eos,
                                             pad_token_id=eos)
                    raw = proc.tokenizer.decode(
                        gen[0, ginp["input_ids"].shape[1]:],
                        skip_special_tokens=False)
                    # keep only the first turn even if a stop was somehow missed
                    raw = raw.split("<|im_end|>")[0].split("<|im_start|>")[0]
                    advice = proc.tokenizer.decode(
                        proc.tokenizer(raw, add_special_tokens=False)["input_ids"],
                        skip_special_tokens=True).strip()
                    gen_lat = round(time.time() - tg, 3)
                decs.append({"turn": t["index"], "action": act, "advice": advice,
                             "p_none": round(p_none, 5),
                             "logits": [round(float(x), 3) for x in logits],
                             "z_fraud": zf, "z_harm": HARM_STATES[zh],
                             "latency_s": dec_lat,
                             "gen_latency_s": gen_lat,
                             "audio_s": round(end / 1000, 1)})
            fh.write(json.dumps({"id": c["id"], "pair_id": c["pair_id"],
                                 "variant": c["variant"], "split": c["split"],
                                 "decisions": decs}, ensure_ascii=False) + "\n")
            fh.flush()
            done += 1
            lat = [d["latency_s"] for d in decs] or [0]
            print(f"[etpa] {done}/{len(calls)} {c['id']} {len(decs)} decisions, "
                  f"median latency {sorted(lat)[len(lat)//2]:.2f}s", flush=True)
    print(f"\n[etpa] wrote {a.out}")


if __name__ == "__main__":
    main()
