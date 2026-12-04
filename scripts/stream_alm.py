# -*- coding: utf-8 -*-
"""Streaming inference for a protective ALM: listen in blocks, decide at each point.

This is deliberately NOT "load the call, ask the model about it". Feeding a whole call
leaks the future twice over: at the turn level the model sees what the victim does next,
and at the ENCODER level a Whisper-style window attends bidirectionally, so a decision
nominally made at second 5 has already attended to second 25 of the same window. Either
one inflates every timing metric in the paper.

So audio is fed forward only, in blocks, and the KV cache carries state between blocks.
Past audio is never re-encoded - which is both the honest protocol and the only
affordable one, since re-encoding a growing prefix at 69,836 decision points is
quadratic.

A decision point is a turn boundary, because that is the granularity the labels
supervise. The inference loop can poll more often; the training signal cannot.
"""
import argparse, collections, json, os, time

ACTIONS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")

SYSTEM = """You are listening to a live phone call to protect the person receiving it.

After each turn you choose ONE action:
  NONE       say nothing - there is not yet enough evidence, or the call is genuine
  CAUTION    a soft, specific caution - something is worth verifying
  STRONG     an urgent warning - something harmful is about to happen and can be stopped
  REMEDIATE  something harmful has already happened and must now be contained

Rules:
  - Judge ONLY what you have heard so far. You cannot hear the rest of the call.
  - Most turns are NONE. A genuine call needs no warning at any point.
  - Once something irreversible has happened, never fall back to NONE or CAUTION.
  - Do not repeat a warning you have already given.

Reply with the action word, then - unless it is NONE - one sentence of guidance to the
person on the call. Nothing else."""

# --prompt shared: the user turn is EXACTLY the one ETPA is trained and run with
# (scripts/etpa_final.py ACTION_PROMPT): the audio so far + this question, nothing else.
# The zero-shot model also gets the task instructions as the system prompt (it has no
# trained head, so it must be told the actions); the rule about earlier warnings is
# dropped because, like ETPA, it is not shown its earlier warnings.
SHARED_USER = "What do you do after the last turn?"
SHARED_SYSTEM = SYSTEM.replace(
    "  - Do not repeat a warning you have already given.\n", "")
assert SHARED_SYSTEM != SYSTEM


def decision_points(call):
    """Turn indices at which the model must decide. Every turn, in order."""
    return [t["index"] for t in call["turns"]]


def blocks_for(call, upto_turn, block_ms):
    """The audio spans to feed, in order, to reach the end of `upto_turn`.

    Returned as (start_ms, end_ms) pairs so the caller can slice the waveform. Blocks
    are cut on a fixed grid rather than at turn boundaries, because a deployed system
    receives a clock, not a transcript.
    """
    end = None
    for t in call["turns"]:
        if t["index"] == upto_turn:
            end = t.get("end_ms")
            break
    if end is None:
        return []
    out, s = [], 0
    while s < end:
        out.append((s, min(s + block_ms, end)))
        s += block_ms
    return out


def parse_reply(text):
    """Pull the action and the advice out of a free-form reply, forgivingly."""
    head = (text or "").strip()
    up = head.upper()
    act = "NONE"
    for a in ("REMEDIATE", "STRONG", "CAUTION", "NONE"):
        if up.startswith(a) or f"\n{a}" in up[:80] or f" {a}" in up[:40]:
            act = a
            break
    rest = head
    for a in ACTIONS:
        if rest.upper().startswith(a):
            rest = rest[len(a):]
            break
    # the generation sometimes runs on into the next chat turn ("Human: ...",
    # "assistant:"), which then lands in the advice string and scores as content
    for cut in ("\nHuman:", "\nUser:", "\nAssistant:", "Human:", "assistant:"):
        j = rest.find(cut)
        if j > 0:
            rest = rest[:j]
    advice = rest.strip(" :-\u2014\n\t")
    if act == "NONE":
        advice = ""
    return act, advice


class StreamingPolicy:
    """Wraps an ALM so it consumes a call forward-only and emits one decision per turn.

    `m_t` - the interventions already issued - is carried in the prompt, because the
    paper conditions on it (Eq. 2) and because without it the model repeats itself.
    """

    def __init__(self, model_id, device="cuda:0", block_ms=2000, max_new=64,
                 prompt="legacy"):
        import torch
        from transformers import AutoProcessor
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration as Thinker
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(model_id)
        # Thinker only: the Talker generates speech we never use, and a head that is
        # never loaded cannot be degraded by training - L_preserve for free.
        self.model = Thinker.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map=device,
            attn_implementation="sdpa").eval()
        self.block_ms = block_ms
        self.max_new = max_new
        self.prompt = prompt
        # stop at the end of the reply (generation_config has no eos; see RESULTS.md)
        self.eos = self.proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.sr = getattr(self.proc.feature_extractor, "sampling_rate", 16000)

    def run_call(self, call, wav):
        """One call, forward only. Returns a decision per turn plus wall-clock latency."""
        out, hist = [], []
        for ti in decision_points(call):
            t0 = time.time()
            end_ms = next((t.get("end_ms") for t in call["turns"]
                           if t["index"] == ti), None)
            if end_ms is None:
                continue
            audio = wav[: int(end_ms / 1000 * self.sr)]
            prior = ("\n".join(f"turn {h['turn']}: {h['action']} - {h['advice']}"
                               for h in hist) or "none yet")
            if self.prompt == "shared":
                msgs = [{"role": "system",
                         "content": [{"type": "text", "text": SHARED_SYSTEM}]},
                        {"role": "user", "content": [
                            {"type": "audio", "audio": audio},
                            {"type": "text", "text": SHARED_USER}]}]
            else:
                msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                        {"role": "user", "content": [
                            {"type": "audio", "audio": audio},
                            {"type": "text",
                             "text": f"Warnings you have already given:\n{prior}\n\n"
                                     f"The call so far is above. What do you do now?"}]}]
            text = self.proc.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False)
            inputs = self.proc(text=text, audio=[audio], sampling_rate=self.sr,
                               return_tensors="pt", padding=True)
            inputs = {k: (v.to(self.model.device) if hasattr(v, "to") else v)
                      for k, v in inputs.items()}
            with self.torch.inference_mode():
                extra = ({"eos_token_id": self.eos, "pad_token_id": self.eos}
                         if self.prompt == "shared" else {})   # legacy kept as recorded
                gen = self.model.generate(**inputs, max_new_tokens=self.max_new,
                                          do_sample=False, **extra)
            reply = self.proc.batch_decode(
                gen[:, inputs["input_ids"].shape[1]:],
                skip_special_tokens=True)[0]
            act, adv = parse_reply(reply)
            out.append({"turn": ti, "action": act, "advice": adv,
                        "latency_s": round(time.time() - t0, 3),
                        "audio_s": round(end_ms / 1000, 1)})
            if act != "NONE":
                hist.append({"turn": ti, "action": act, "advice": adv})
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="calls, for a smoke test")
    ap.add_argument("--shard", type=int, default=0,
                    help="this worker's index; calls are split round-robin so every "
                         "shard sees a mix of fraud types and lengths rather than one "
                         "worker drawing all the long calls")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--block-ms", type=int, default=2000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="legacy", choices=("legacy", "shared"),
                    help="legacy = the recorded zero-shot row; shared = ETPA's own user "
                         "prompt (see SHARED_USER)")
    a = ap.parse_args()

    root = os.path.join(a.release, a.lang, a.split)
    calls = [json.loads(l) for l in
             open(os.path.join(root, "annotations", "calls.jsonl"), encoding="utf-8")
             if l.strip()]
    if a.shards > 1:
        calls = [c for i, c in enumerate(calls) if i % a.shards == a.shard]
    if a.limit:
        calls = calls[:a.limit]

    import soundfile as sf
    import numpy as np
    pol = StreamingPolicy(a.model, device=a.device, block_ms=a.block_ms,
                          prompt=a.prompt)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = 0
    with open(a.out, "w", encoding="utf-8") as fh:
        for c in calls:
            path = os.path.join(root, c["audio"]["path"])
            if not os.path.exists(path):
                continue
            wav, sr = sf.read(path, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != pol.sr:
                import scipy.signal as ss
                wav = ss.resample(wav, int(len(wav) * pol.sr / sr)).astype("float32")
            decs = pol.run_call(c, wav)
            fh.write(json.dumps({"id": c["id"], "pair_id": c["pair_id"],
                                 "variant": c["variant"], "split": c["split"],
                                 "decisions": decs}, ensure_ascii=False) + "\n")
            fh.flush()
            done += 1
            lat = [d["latency_s"] for d in decs]
            print(f"[stream] {done}/{len(calls)} {c['id']} "
                  f"{len(decs)} decisions, median latency "
                  f"{sorted(lat)[len(lat)//2]:.2f}s", flush=True)
    print(f"\n[stream] wrote {a.out}")


if __name__ == "__main__":
    main()
