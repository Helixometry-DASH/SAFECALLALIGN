# -*- coding: utf-8 -*-
"""The final ETPA model, as ONE object that the evaluator and the live demo both import.

    final = FinalETPA.load("checkpoints/etpa_final_v1", device="cuda:0")
    d = final.decide(audio_so_far)            # when to warn, and how strongly
    if d["action"] != "NONE":
        text, secs = final.speak(audio_so_far, d["action"])   # what to say

Composition (each part exactly as it was trained and tested):
  * WHEN to warn = stage 2 (DPO, step 50): base + the stage-2 LoRA, unmerged, + its
    action head. This is the code path that produced the stage-2 test row
    (A-F1 0.833, false-alarm benign calls 19 -> 9 vs stage 1, no regressions).
  * WHAT to say  = stage 1b: base with the stage-1 LoRA MERGED, + the stage-1b LoRA,
    under stage 1b's system prompt with the chosen action named. This is the model the
    stage-1b test row measured (grounding 0.771 vs gold 0.753).

Why two model copies and not one base with stacked adapters: stacking was measured on
3 test calls - decisions 50/50 identical, but the advice text only 25/38 identical,
because x.W + x.B1A1 + x.B2A2 in bf16 is not the merged (W+B1A1) the advice adapter was
trained on, and greedy decoding amplifies the difference. `mode="lowmem"` keeps that
option for a crowded GPU; it is a DIFFERENT model and must be evaluated as such.

The two parts were never trained together, so the pair is evaluated as a pair:
    FINAL=1 scripts/eval_pipeline.sh checkpoints/etpa_final_v1 "ETPA final" test advice
and scripts/check_final.py confirms decisions == the stage-2 run and words == the
stage-1b run wherever both chose the same action.

Turn boundaries: decide() is called at the end of each turn. In this corpus the turn
ends are annotated; a deployed system would take them from voice-activity detection.
The model itself only ever receives audio up to that moment.

Speed (fast=True, the default) - three changes that leave every output bit-identical,
because each one only skips work whose result was thrown away or recomputed:
  * the audio features (log-mel, ~0.2-0.45 s on CPU) are computed once per turn and
    reused by speak(), which used to recompute them from the very same audio array;
  * decide() skips the language-model head (a 151,936-way projection of every position,
    up to ~1.8 GB per call) - decide only reads the hidden state, never those logits;
  * speak() can report tokens as they are generated (on_token), so a caller can show
    the words while they are written; the returned text is computed exactly as before.
fast=False is the original code path, kept for scripts/check_speedup.py, which
compares the two turn by turn.
"""
import argparse, json, os, threading, time

ACTIONS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
HARM_STATES = ("NONE", "REQUESTED", "COMMITTED", "INITIATED", "DISCLOSED", "EXPOSED")
ACTION_PROMPT = "What do you do after the last turn?"     # stage 1/2 trained under this
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _MemoFeatures:
    """Wraps the processor's feature extractor: same audio array object + same kwargs
    -> the stored result (a fresh dict each time, since the processor renames keys)."""

    def __init__(self, fe):
        self._fe, self._key, self._val, self.enabled = fe, None, None, True

    def __getattr__(self, k):
        return getattr(self._fe, k)

    def __call__(self, audio, **kw):
        import copy
        a = audio[0] if isinstance(audio, (list, tuple)) and len(audio) == 1 else None
        key = None
        if self.enabled and a is not None:
            key = (id(a), getattr(a, "shape", None), repr(sorted(kw.items())))
            # holding a reference to `a` (in _key) means its id cannot be reused
            if self._key is not None and self._key[0] is a and self._key[1] == key:
                return copy.copy(self._val)
        out = self._fe(audio, **kw)
        if key is not None:
            self._key, self._val = (a, key), copy.copy(out)
        return out


def _no_head(h):
    """Stand-in for lm_head.forward during decide(): the logits are never read."""
    return h[..., :1]


class _LastOnly:
    """Stand-in for lm_head.forward during speak()'s generate(): on the prompt pass
    (thousands of positions) only the last position's logits are computed - generate()
    reads nothing else. Token-by-token steps (one position) are unchanged."""

    def __init__(self, head):
        self.head = head

    def __call__(self, h):
        import torch.nn.functional as F
        if h.dim() == 3 and h.shape[1] > 1:
            h = h[:, -1:, :]
        return F.linear(h, self.head.weight, self.head.bias)


class _TokenTap:
    """generate() streamer that hands each new token id to a callback."""

    def __init__(self, cb):
        self.cb, self.first = cb, True

    def put(self, value):
        if self.first:                 # generate() first pushes the prompt itself
            self.first = False
            return
        for t in value.reshape(-1).tolist():
            self.cb(int(t))

    def end(self):
        pass


class FinalETPA:
    def __init__(self):
        self.proc = self.act_model = self.adv_model = self.heads = None
        self.mode = "exact"
        self.fast = True
        self.fast_prefill = False   # see scripts/check_prefill.py
        self.prep_lock = threading.Lock()   # the fast tokenizer is not thread-safe

    @classmethod
    def load(cls, bundle, device="cuda:0", mode="exact",
             backbone="Qwen/Qwen2.5-Omni-3B"):
        import torch, torch.nn as nn, sys
        from transformers import AutoProcessor
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration as Thinker
        from peft import PeftModel
        sys.path.insert(0, os.path.join(HERE, "scripts"))
        from etpa_advice_sft import SYSTEM, ASK
        self = cls()
        self.mode, self.SYSTEM, self.ASK = mode, SYSTEM, ASK
        man = json.load(open(os.path.join(bundle, "manifest.json")))
        backbone = man.get("backbone", backbone)
        part = {k: os.path.join(bundle, v) for k, v in man["parts"].items()}
        self.proc = AutoProcessor.from_pretrained(backbone)

        def base():
            return Thinker.from_pretrained(backbone, dtype=torch.bfloat16,
                                           device_map=device,
                                           attn_implementation="sdpa")
        act = PeftModel.from_pretrained(base(), part["action_adapter"],
                                        adapter_name="act")
        if mode == "exact":
            adv = PeftModel.from_pretrained(base(), part["stage1_adapter"])
            adv = adv.merge_and_unload()
            self.adv_model = PeftModel.from_pretrained(
                adv, part["advice_adapter"]).eval()
        elif mode == "lowmem":
            act.load_adapter(part["stage1_adapter"], adapter_name="s1")
            act.load_adapter(part["advice_adapter"], adapter_name="adv")
            act.set_adapter("act")
            self.adv_model = None
        else:
            raise ValueError(mode)
        self.act_model = act.eval()
        self.dev = next(self.act_model.parameters()).device

        sd = torch.load(part["action_heads"], map_location="cpu")
        hid = sd["action.weight"].shape[1]
        heads = nn.ModuleDict({
            "action": nn.Linear(hid, len(ACTIONS)), "z_fraud": nn.Linear(hid, 2),
            "z_evid": nn.Linear(hid, 2), "z_harm": nn.Linear(hid, len(HARM_STATES)),
            "z_type": nn.Linear(hid, sd["z_type.weight"].shape[0])})
        heads.load_state_dict(sd)
        self.heads = heads.to(self.dev, torch.bfloat16).eval()
        self.sr = getattr(self.proc.feature_extractor, "sampling_rate", 16000)
        self.eos = self.proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.manifest = man
        self._memo = _MemoFeatures(self.proc.feature_extractor)
        self.proc.feature_extractor = self._memo
        self._act_thinker = self.act_model.base_model.model
        assert hasattr(self._act_thinker, "lm_head"), type(self._act_thinker)
        return self

    def _inputs(self, msgs, audio):
        with self.prep_lock:
            self._memo.enabled = self.fast
            text = self.proc.apply_chat_template(msgs, add_generation_prompt=True,
                                                 tokenize=False)
            inp = self.proc(text=text, audio=[audio], sampling_rate=self.sr,
                            return_tensors="pt")
        return {k: (v.to(self.dev) if hasattr(v, "to") else v) for k, v in inp.items()}

    def decide(self, audio):
        """Action for the call so far. Same computation as eval_etpa.py --run."""
        import torch
        t0 = time.time()
        inp = self._inputs([{"role": "user", "content": [
            {"type": "audio", "audio": audio},
            {"type": "text", "text": ACTION_PROMPT}]}], audio)
        head = self._act_thinker.lm_head
        skip = self.fast and self.mode == "exact"   # lowmem shares it with speak()
        if skip:
            head.forward = _no_head
        try:
            with torch.inference_mode():
                out = self.act_model(**inp, output_hidden_states=True,
                                     return_dict=True)
        finally:
            if skip:
                del head.forward                   # back to nn.Linear.forward
        with torch.inference_mode():
            h = out.hidden_states[-1][:, -1, :]
            logits = self.heads["action"](h).float()[0]
            p = torch.softmax(logits, -1)
            zf = int(self.heads["z_fraud"](h).float().argmax())
            zh = int(self.heads["z_harm"](h).float().argmax())
        return {"action": ACTIONS[int(logits.argmax())],
                "p_none": round(float(p[0]), 5),
                "logits": [round(float(x), 3) for x in logits],
                "z_fraud": zf, "z_harm": HARM_STATES[zh],
                "latency_s": round(time.time() - t0, 3)}

    def partial_text(self, ids):
        """Readable text of the tokens generated so far (display only)."""
        with self.prep_lock:
            raw = self.proc.tokenizer.decode(ids, skip_special_tokens=False)
        return raw.split("<|im_end|>")[0].split("<|im_start|>")[0].strip()

    def speak(self, audio, action, on_token=None):
        """Advice for a chosen action. Same computation as eval_etpa.py --advice-run.
        on_token(id) is called for each generated token (display only)."""
        import torch
        t0 = time.time()
        inp = self._inputs([
            {"role": "system", "content": [{"type": "text", "text": self.SYSTEM}]},
            {"role": "user", "content": [
                {"type": "audio", "audio": audio},
                {"type": "text", "text": self.ASK.format(act=action)}]}], audio)
        head = None
        if self.mode == "exact":
            m = self.adv_model
            if self.fast and self.fast_prefill:
                head = m.base_model.model.lm_head
                head.forward = _LastOnly(head)
        else:
            m = self.act_model
            m.base_model.set_adapter(["s1", "adv"])
        try:
            with torch.inference_mode():
                # eos given explicitly: this checkpoint's generation_config has none,
                # and without it generation runs past the end of the advice
                gen = m.generate(**inp, max_new_tokens=320,   # was 64: cut every Hindi message (median 136 tokens)
                                 do_sample=False,
                                 eos_token_id=self.eos, pad_token_id=self.eos,
                                 streamer=_TokenTap(on_token) if on_token else None)
        finally:
            if head is not None:
                del head.forward                   # back to nn.Linear.forward
            if self.mode == "lowmem":
                self.act_model.set_adapter("act")
        tok = self.proc.tokenizer
        with self.prep_lock:
            raw = tok.decode(gen[0, inp["input_ids"].shape[1]:],
                             skip_special_tokens=False)
            raw = raw.split("<|im_end|>")[0].split("<|im_start|>")[0]
            text = tok.decode(tok(raw, add_special_tokens=False)["input_ids"],
                              skip_special_tokens=True).strip()
        return text, round(time.time() - t0, 3)


def main():
    """Streaming evaluation of the final model; same output format as eval_etpa.py."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="checkpoints/etpa_final_v1")
    ap.add_argument("--mode", default="exact", choices=("exact", "lowmem"))
    ap.add_argument("--release", default="release/SAFECALLALIGN")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true",
                    help="keep the complete calls already in --out and do the rest")
    ap.add_argument("--slow", action="store_true",
                    help="original code path (no reuse of features, full LM head)")
    a = ap.parse_args()
    import soundfile as sf

    root = os.path.join(a.release, a.lang, a.split)
    calls = [json.loads(l) for l in
             open(os.path.join(root, "annotations", "calls.jsonl"), encoding="utf-8")
             if l.strip()]
    if a.shards > 1:
        # calls come as (fraud, benign) pairs; plain i % shards would give every fraud call
        # (slow: advice is written) to even shards and every benign one to odd shards.
        # (i // 2 + i % 2) % shards deals both kinds evenly. Each call is decided on its
        # own, so the outputs are the same; only the wall time changes. (--resume must be
        # used with the same code that wrote the shard.)
        calls = [c for i, c in enumerate(calls) if (i // 2 + i % 2) % a.shards == a.shard]
    if a.limit:
        calls = calls[:a.limit]
    final = FinalETPA.load(a.bundle, device=a.device, mode=a.mode)
    final.fast = not a.slow
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done, keep = set(), []
    if a.resume and os.path.exists(a.out):
        # one JSON line per finished call, flushed after each call; a line cut short by
        # a stop is dropped (and that call redone), so no partial call survives
        want = {c["id"] for c in calls}
        for l in open(a.out, encoding="utf-8"):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if r.get("id") in want and r["id"] not in done:
                done.add(r["id"])
                keep.append(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[final] resume: {len(done)} calls already done", flush=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.writelines(keep)
        fh.flush()
        for n, c in enumerate(calls, 1):
            path = os.path.join(root, c["audio"]["path"])
            if c["id"] in done or not os.path.exists(path):
                continue
            wav, _ = sf.read(path, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            decs = []
            for t in c["turns"]:
                end = t.get("end_ms")
                if not end:
                    continue
                audio = wav[: int(end / 1000 * final.sr)]
                d = final.decide(audio)
                d["advice"], d["gen_latency_s"] = "", None
                if d["action"] != "NONE":
                    d["advice"], d["gen_latency_s"] = final.speak(audio, d["action"])
                d.update({"turn": t["index"], "audio_s": round(end / 1000, 1)})
                decs.append(d)
            fh.write(json.dumps({"id": c["id"], "pair_id": c["pair_id"],
                                 "variant": c["variant"], "split": c["split"],
                                 "decisions": decs}, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[final] {n}/{len(calls)} {c['id']} {len(decs)} decisions",
                  flush=True)
    print(f"[final] wrote {a.out}")


if __name__ == "__main__":
    main()
