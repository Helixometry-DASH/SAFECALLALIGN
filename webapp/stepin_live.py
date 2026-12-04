# -*- coding: utf-8 -*-
"""STEP-IN v2 for the live demo (English): the streaming student + the TIPO decision head.

Same interface as FinalETPA (decide / speak / partial_text / sr / mode), plus begin_call()
because STEP-IN is stateful: it remembers its last action and the turns since its last
warning. Decisions use exactly the evaluated pipeline: z_t from ONE causal pass over the
turns heard so far (each turn's audio encoded on its own), the ETPA aux heads on z_t, the
state-aware head, and the Dev-chosen calibrated thresholds (runs/stepin_v2/<run>/eval.json).
Warning messages come from the English ETPA advice model (STEP-IN v2 changes decisions only).
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "stepin")); sys.path.insert(0, os.path.join(HERE, "scripts"))

ACTS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
TB = 4


class StepInLive:
    stateful = True

    @classmethod
    def load(cls, run="runs/stepin_v2/bs_tipo", student="runs/stepin_v2/distill/ep3",
             init="runs/stepin_en/sft_s0/ep2", bundle="checkpoints/etpa_final_v1",
             device="cuda:0", speak_device=None, mode="exact"):
        import torch, torch.nn as nn
        from common import StepInModel
        from etpa_final import FinalETPA
        self = cls()
        self.torch = torch
        R = lambda p: os.path.join(HERE, p)
        self.M = StepInModel(device=device, sft_adapter=[R(f"{init}/adapter"), R(f"{student}/adapter")], new_lora=False)
        self.M.m.eval()
        self.dev = self.M.dev
        sd = torch.load(R(f"{bundle}/action/heads.pt"), map_location="cpu")
        self.TH = nn.ModuleDict({k: nn.Linear(2048, sd[k + ".weight"].shape[0]) for k in ("z_fraud", "z_evid", "z_harm")})
        self.TH.load_state_dict({k: v.float() for k, v in sd.items() if k.split(".")[0] in self.TH})
        self.TH = self.TH.to(self.dev).float().eval()
        E = json.load(open(R(f"{run}/eval.json")))
        assert not E["args"].get("mlp") and not E["args"].get("no_aux") and not E["args"].get("no_tb"), "plain head expected"
        self.tau = E["tau"]                                  # calibrated (conformal + Dev-select)
        hs = torch.load(R(f"{run}/head.pt"), map_location="cpu")
        self.W = nn.Linear(2048, 4); self.es = nn.Embedding(4, 16); self.et = nn.Embedding(TB, 16); self.U = nn.Linear(42, 4)
        for n, mod in (("W", self.W), ("es", self.es), ("et", self.et), ("U", self.U)):
            mod.load_state_dict({k[len(n) + 1:]: v for k, v in hs.items() if k.startswith(n + ".")})
            mod.to(self.dev).float().eval()
        # messages: the English ETPA advice model (its own GPU if given)
        self.etpa = FinalETPA.load(R(bundle), device=speak_device or device, mode=mode)
        self.sr, self.mode = self.etpa.sr, self.etpa.mode
        self.begin_call()
        return self

    def begin_call(self):
        self.segs, self.s, self.tb = [], 0, TB - 1

    def decide(self, audio, start_ms=None):
        """audio = everything heard so far; the new turn is audio[start_ms:]."""
        import numpy as np
        torch = self.torch
        t0 = time.time()
        a = int((start_ms or 0) / 1000 * self.sr)
        seg = audio[a:]
        if len(seg) < self.sr // 2:                         # same padding as training (turn_segments)
            seg = np.concatenate([seg, np.zeros(self.sr // 2 - len(seg), np.float32)])
        self.segs.append(np.ascontiguousarray(seg, dtype=np.float32))
        with torch.inference_mode():
            z = self.M.encode(self.segs)[-1:]                # (1, 2048), causal: only turns so far
            aux = torch.cat([torch.softmax(self.TH[k](z), -1) for k in ("z_fraud", "z_evid", "z_harm")], -1)
            x = torch.cat([aux, self.es.weight[self.s][None], self.et.weight[self.tb][None]], -1)
            lp = torch.log_softmax(self.W(z) + self.U(x), -1)[0].float()
        lodds = float(torch.logsumexp(lp[1:], 0) - lp[0])
        if lodds > self.tau[self.s]:
            act = int(torch.argmax(lp[1:])) + 1; self.s, self.tb = act, 0
        else:
            act = 0; self.tb = min(self.tb + 1, TB - 1)
        p = lp.exp()
        return {"action": ACTS[act], "p_none": round(float(p[0]), 5),
                "logits": [round(float(v), 3) for v in lp], "latency_s": round(time.time() - t0, 3)}

    def speak(self, audio, action, on_token=None):
        return self.etpa.speak(audio, action, on_token)

    def partial_text(self, ids):
        return self.etpa.partial_text(ids)
