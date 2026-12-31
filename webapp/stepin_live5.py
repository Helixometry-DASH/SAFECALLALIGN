# -*- coding: utf-8 -*-
"""STEP-IN (current, v5 TIPO-E2E pilot 2) for the live demo. Same interface as FinalETPA / StepInLive
(decide / speak / partial_text / sr / mode / stateful / begin_call).

Decision = exactly the evaluated pipeline:
  * perception: the TIPO-E2E epoch-1 checkpoint (runs/stepin_v5_en/e2e/pilot2/ep1: LoRA adapter + heads), run in
    STREAMING form (stream_perc5.Streamer: one step per turn with a KV cache; equivalent to Causal.encode);
  * policy head + calibrated per-state thresholds from runs/stepin_v5_en/e2e/p2_frozen_ep1 (eval.json, 5% conformal
    on English benign calls);
  * deploy rule of policy4.deploy: intervene when log-odds(warn) > tau(s); action = best warning; the state
    (last action s, turns since the last warning tb) is updated as in evaluation.
Message = the paper's Stage-4 response model (Stage-1 perception merged + response adapter), greedy, same prompt as
train_resp.py --mode gen. The model hears only audio; turn boundaries come from the call's annotation.
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "stepin_v5"), os.path.join(HERE, "scripts")]

ACTS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
AUXK = ("F", "E", "H", "K", "S", "R")


class StepInLive5:
    stateful = True
    sr = 16000

    @classmethod
    def load(cls, perc="runs/stepin_v5_en/e2e/pilot2/ep1", policy_run="runs/stepin_v5_en/e2e/p2_frozen_ep1",
             msg_perc="runs/stepin_v5_all5/perc_C/ep3", msg_adapter="runs/stepin_v5_all5/resp_dpo/adapter",
             lang="en", device="cuda:0", mode="exact", max_new=320):
        import torch
        from common4 import Causal
        from stream_perc5 import Streamer
        from peft import PeftModel
        R = lambda p: os.path.join(HERE, p)
        self = cls(); self.torch = torch; self.mode = mode; self.max_new = max_new; self.dev = device
        # decision model
        self.M = Causal(device=device, adapter=R(f"{perc}/adapter")); self.M.m.eval()
        H = torch.load(R(f"{perc}/heads.pt"), map_location=device)["heads"]
        self.heads = torch.nn.ModuleDict({k[:-7]: torch.nn.Linear(self.M.H, w.shape[0])
                                          for k, w in H.items() if k.endswith(".weight")}).to(device)
        self.heads.load_state_dict(H); self.heads.eval()
        self.S = Streamer(self.M)
        self.sd = {k: v.float() for k, v in torch.load(R(f"{policy_run}/head.pt"), map_location="cpu").items()}
        self.TB = self.sd["et.weight"].shape[0]
        E = json.load(open(R(f"{policy_run}/eval.json")))
        self.tau = [x[lang] if isinstance(x, dict) else float(x) for x in E["tau_calibrated"]]
        # message model (separate copy, so writing a warning never touches the decision model's cache)
        G = Causal(device=device, adapter=R(f"{msg_perc}/adapter"))
        G.m = G.m.merge_and_unload()
        G.m = PeftModel.from_pretrained(G.m, R(msg_adapter)); G.m.eval()
        self.G = G; self.END = G.tok.convert_tokens_to_ids("<|im_end|>")
        self.begin_call()
        return self

    def begin_call(self):
        self.S.reset(); self.s, self.tb = 0, self.TB - 1; self.heard = []      # [(end_sample, segment)]

    def _policy(self, z, p):
        torch, sd = self.torch, self.sd
        aux = torch.cat([p[k].float().cpu() for k in AUXK], -1)                 # (1, NA)
        x = torch.cat([aux, sd["es.weight"][self.s][None], sd["et.weight"][self.tb][None]], -1)
        return torch.log_softmax(z.float().cpu() @ sd["W.weight"].T + sd["W.bias"] + x @ sd["U.weight"].T + sd["U.bias"], -1)[0]

    def decide(self, audio, start_ms=None):
        """audio = everything heard so far; this turn is audio[start_ms:]."""
        import numpy as np
        torch = self.torch; t0 = time.time()
        seg = np.ascontiguousarray(audio[int((start_ms or 0) / 1000 * self.sr):], dtype=np.float32)
        if len(seg) < self.sr // 2:                                             # same padding as turn_segments
            seg = np.concatenate([seg, np.zeros(self.sr // 2 - len(seg), np.float32)])
        self.heard.append((len(audio), seg))
        with torch.inference_mode():
            z = self.S.step(seg)[None]
            p = {k: torch.softmax(self.heads[k](z).float(), -1) for k in self.heads}
            lp = self._policy(z, p)
        lo = float(torch.logsumexp(lp[1:], 0) - lp[0])
        if lo > self.tau[self.s]:
            act = int(lp[1:].argmax()) + 1; self.s, self.tb = act, 0
        else:
            act = 0; self.tb = min(self.tb + 1, self.TB - 1)
        return {"action": ACTS[act], "p_none": round(float(lp[0].exp()), 5), "log_odds": round(lo, 3),
                "tau": round(self.tau[self.s if act == 0 else 0], 3), "logits": [round(float(v), 3) for v in lp],
                "latency_s": round(time.time() - t0, 3)}

    def speak(self, audio, action, on_token=None):
        """Warning text for `action`, from the turns heard up to len(audio)."""
        torch, G = self.torch, self.G
        from transformers import DynamicCache
        t0 = time.time()
        segs = [s for e, s in list(self.heard) if e <= len(audio)]
        tail = G.tok(f"<|im_end|>\n<|im_start|>assistant\n[{action}] ", add_special_tokens=False)["input_ids"]
        gen = []
        with torch.inference_mode():
            inp, ids = G.build(segs, tail)
            cache = DynamicCache()
            out = G.m(**inp, past_key_values=cache, use_cache=True, return_dict=True)
            pos = inp["position_ids"]; nxt = int(pos[..., -1].max()) + 1
            keep = (ids[0] != G.dec_id); h = out.logits[0, -1]
            for _ in range(self.max_new):
                tok = int(G.lm_head(h.to(G.lm_head.weight.dtype)).argmax())
                if tok == self.END:
                    break
                gen.append(tok)
                if on_token:
                    on_token(tok)
                keep = torch.cat([keep, torch.ones(1, dtype=torch.bool, device=G.dev)])
                msk = torch.zeros(1, 1, 1, keep.shape[0], dtype=G.dtype, device=G.dev).masked_fill_(~keep[None, None, None], torch.finfo(G.dtype).min)
                p_ = torch.full((3, 1, 1), nxt, device=G.dev, dtype=pos.dtype); nxt += 1
                emb = G.inner.get_input_embeddings()(torch.tensor([[tok]], device=G.dev))
                out = G.m(inputs_embeds=emb, attention_mask=msk, position_ids=p_, past_key_values=cache, use_cache=True, return_dict=True)
                h = out.logits[0, -1]
        return G.tok.decode(gen, skip_special_tokens=True).strip(), round(time.time() - t0, 2)

    def partial_text(self, ids):
        return self.G.tok.decode(ids, skip_special_tokens=True)
