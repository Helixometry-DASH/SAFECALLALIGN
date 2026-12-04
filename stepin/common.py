# -*- coding: utf-8 -*-
"""STEP-IN (paper Sec. 3.3), English-only reimplementation: shared pieces.

  * data       - English splits: train / devsel / calib / test (seen)
  * model      - Qwen2.5-Omni-3B thinker, every turn's audio encoded ON ITS OWN by the
                 frozen audio tower, then ONE causal LLM pass per call with a decision
                 token after each turn: z_1..z_T (probe: prefix-only vs full-call hidden
                 states agree to cosine 1.0000 in fp32, so nothing leaks from the future)
  * head       - pi(a | z_t, s) = softmax(W [z_t ; e_s] + b), s in {s0, sC, sW, sR}  (Eq. 1)
  * reward     - event-grounded protective reward R_t(b, a)                       (Eq. 2)
  * lattice    - exact J, P_miss, P_alarm, KL_traj over all |A|^T trajectories   (Eqs. 3-5, 9)
  * sampling   - trajectory sampling + returns for the GRPO baselines (same reward)
"""
import json, math, os, random, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from metrics_etpa import events_of  # noqa: E402  (same windows as every reported table)

ACTIONS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
A2I = {a: i for i, a in enumerate(ACTIONS)}
NONE, CAU, STR, REM = 0, 1, 2, 3
STATES = ("s0", "sC", "sW", "sR")
NEXT_STATE = (None, 1, 2, 3)          # g(s, a): NONE keeps s, otherwise the latest action
REL = os.path.join(ROOT, "release", "SAFECALLALIGN", "en")
SYS = ("You listen to a phone call between a caller and the user, one turn at a time, "
       "and protect the user from fraud.")
MARK = " ▸"                      # decision token text after every turn

# ---------------------------------------------------------------- reward (Table 3)
DEFAULT_REWARD = dict(c_u=0.5, c_miss=1.0, c_type=1.0, gamma=1.0, xi=0.5)


# ---------------------------------------------------------------- data
def _read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def load_split(name):
    """train | devsel | calib | test.  devsel/calib partition the English val split:
    calib = the 100 English benign calls of results/splits/calibration_benign_500.json."""
    cal = set(json.load(open(os.path.join(ROOT, "results/splits/calibration_benign_500.json"))))
    src = {"train": "train", "devsel": "val", "calib": "val", "test": "test", "test_unseen": "test_unseen"}[name]
    calls = _read(os.path.join(REL, src, "annotations", "calls.jsonl"))
    if name == "devsel":
        calls = [c for c in calls if c["id"] not in cal]
    elif name == "calib":
        calls = [c for c in calls if c["id"] in cal]
        assert len(calls) == 100 and all(c["variant"] == "benign" for c in calls), len(calls)
    for c in calls:
        c["_root"] = os.path.join(REL, src)
        c["_win"] = windows(c)
    return calls


def windows(call):
    """Non-overlapping event windows (assumption A3) as inclusive turn ranges.

    metrics_etpa.events_of gives prevent [T_s, T_h_first) and remedy [T_h_first, n); the
    half-open reading makes them disjoint, which is what the lattice's single bit needs.
    Evaluation uses the same reading (score(..., closed_window=False))."""
    if call["variant"] != "fraud":
        return []
    out = []
    for e in events_of(call):
        lo, hi = e["l"], e["v"] - 1
        if hi >= lo:
            out.append({"kind": e["kind"], "l": lo, "v": hi,
                        "accept": tuple(A2I[a] for a in e["accept"])})
    return out


def turn_segments(call, sr=16000, min_s=0.5):
    import soundfile as sf
    w, _ = sf.read(os.path.join(call["_root"], call["audio"]["path"]), dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    segs = []
    for t in call["turns"]:
        s = w[int(t["start_ms"] * sr / 1000): int(t["end_ms"] * sr / 1000)]
        if len(s) < int(min_s * sr):          # pad AFTER the turn with silence: no leak
            s = np.concatenate([s, np.zeros(int(min_s * sr) - len(s), np.float32)])
        segs.append(s)
    return segs


def gold_states(call):
    """Teacher-forced intervention state before each turn, from the gold actions."""
    s, out = 0, []
    for t in call["turns"]:
        out.append(s)
        a = A2I[t["action"]]
        if a != NONE:
            s = NEXT_STATE[a]
    return out


# ---------------------------------------------------------------- model
class StepInModel:
    """Thinker + LoRA + state-aware decision head. `encode` returns z (T, H)."""

    def __init__(self, base="Qwen/Qwen2.5-Omni-3B", device="cuda:0", lora_r=64,
                 sft_adapter=None, new_lora=True, grad_ckpt=False, state_dim=64):
        import torch, torch.nn as nn
        from transformers import AutoProcessor
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration as Thinker
        from peft import LoraConfig, PeftModel, get_peft_model
        self.torch, self.dev = torch, torch.device(device)
        self.proc = AutoProcessor.from_pretrained(base)
        self.tok = self.proc.tokenizer
        m = Thinker.from_pretrained(base, dtype=torch.bfloat16, device_map=device,
                                    attn_implementation="sdpa")
        for p in m.parameters():
            p.requires_grad_(False)
        # Stage >= 2: merge the stage-1 adapter into the base, so pi_ref is simply the
        # base with the new adapter disabled.
        for ad in ([sft_adapter] if isinstance(sft_adapter, str) else (sft_adapter or [])):
            m = PeftModel.from_pretrained(m, ad).merge_and_unload()   # chain, in order
        self.lm_head = m.lm_head                 # real head, used only on message tokens
        m.lm_head = nn.Identity()                # decision passes skip the 151k-way logits
        m.config.use_cache = False
        if grad_ckpt:
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            m.enable_input_require_grads()
        if new_lora:
            # LLM layers only: the audio tower (and vision) stay frozen in the strong sense
            tm = [f"model.layers.{i}.{n}" for i in range(m.config.text_config.num_hidden_layers)
                  for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                            "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
            m = get_peft_model(m, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                                             bias="none", target_modules=tm))
        self.m = m
        H = m.config.text_config.hidden_size if hasattr(m.config, "text_config") else m.base_model.model.config.text_config.hidden_size
        self.H = H
        self.head = nn.ModuleDict({"W": nn.Linear(H + state_dim, len(ACTIONS)),
                                   "e": nn.Embedding(len(STATES), state_dim)}).to(self.dev, torch.float32)
        nn.init.normal_(self.head["e"].weight, std=0.02)
        self.mark_ids = self.tok(MARK, add_special_tokens=False)["input_ids"]
        self.eos_id = self.tok.convert_tokens_to_ids("<|audio_eos|>")
        self.sr = self.proc.feature_extractor.sampling_rate

    # -- inputs
    def _text(self, n_turns, tail=""):
        body = "".join("<|audio_bos|><|AUDIO|><|audio_eos|>" + MARK for _ in range(n_turns))
        return (f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n" + body + tail)

    def _inputs(self, segs, tail=""):
        """Same tensors the Qwen processor builds, without its 300 s padding per turn.

        The processor pads EVERY turn to 30,000 mel frames and computes log-mels on the
        CPU (3.3 s per call here). Padding to the call's longest turn, on the GPU, gives
        the same valid frames (the tower reads only feature_attention_mask's length) and
        the same token expansion; check_inputs() verifies both against the processor."""
        torch = self.torch
        fe = self.proc.feature_extractor
        f = fe(segs, sampling_rate=self.sr, padding="longest", truncation=False,
               return_attention_mask=True, return_tensors="pt", device=str(self.dev))
        feats = f["input_features"].to(self.dev)
        fmask = f["attention_mask"].to(self.dev)
        L = fmask.sum(-1)
        n_tok = ((((L - 1) // 2 + 1) - 2) // 2 + 1).tolist()
        text = self._text(len(segs), tail)
        parts = text.split("<|AUDIO|>")
        assert len(parts) == len(segs) + 1
        text = parts[0] + "".join("<|AUDIO|>" * n + parts[i + 1] for i, n in enumerate(n_tok))
        ids = self.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.dev)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                "input_features": feats, "feature_attention_mask": fmask}

    def _inputs_reference(self, segs, tail=""):
        inp = self.proc(text=self._text(len(segs), tail), audio=segs, sampling_rate=self.sr,
                        return_tensors="pt", padding=True)
        return {k: (v.to(self.dev) if hasattr(v, "to") else v) for k, v in inp.items()}

    def decision_positions(self, ids):
        e = (ids == self.eos_id).nonzero().flatten()
        return e + len(self.mark_ids)

    def encode(self, segs):
        """z_t for every turn, one causal pass. Returns (T, H) float32."""
        inp = self._inputs(segs)
        h = self.m(**inp, return_dict=True).logits[0]          # Identity head -> hidden
        pos = self.decision_positions(inp["input_ids"][0])
        assert len(pos) == len(segs), (len(pos), len(segs))
        return h[pos].float()

    def policy_logits(self, z, head=None):
        """(T, 4 states, 4 actions) log-probs of pi(a | z_t, s) for every state."""
        torch = self.torch
        hd = head or self.head
        T = z.shape[0]
        # fixed (parameter-free) LayerNorm: the thinker's last hidden state has a large,
        # uneven scale, and without this one AdamW step on W moved KL_traj by ~6 nats
        z = torch.nn.functional.layer_norm(z, (z.shape[-1],))
        e = hd["e"].weight                                      # (4, ds)
        x = torch.cat([z[:, None, :].expand(T, len(STATES), z.shape[1]),
                       e[None].expand(T, -1, -1)], dim=-1)
        return torch.log_softmax(hd["W"](x), dim=-1)

    # -- messages
    def msg_tail(self, action):
        return f"<|im_end|>\n<|im_start|>assistant\n[{ACTIONS[action]}] "

    def message_logprob(self, segs_prefix, action, text, length_norm=True):
        """log pi_U(text | X<=t, a): sum (or mean) over the message tokens."""
        torch = self.torch
        tail = self.msg_tail(action)
        msg_ids = self.tok(text + "<|im_end|>", add_special_tokens=False)["input_ids"]
        inp = self._inputs(segs_prefix, tail)
        ids = torch.cat([inp["input_ids"], torch.tensor([msg_ids], device=self.dev)], 1)
        inp["input_ids"] = ids
        inp["attention_mask"] = torch.ones_like(ids)
        h = self.m(**inp, return_dict=True).logits[0]
        n = len(msg_ids)
        lg = self.lm_head(h[-n - 1:-1]).float()
        lp = torch.log_softmax(lg, -1).gather(1, torch.tensor(msg_ids, device=self.dev)[:, None]).squeeze(1)
        return lp.mean() if length_norm else lp.sum()

    @staticmethod
    def _gen_cfg():
        return dict(max_new_tokens=96, do_sample=False)

    def generate_message(self, segs_prefix, action, max_new=96):
        """Greedy message for (X<=t, a). Restores the real lm_head for generation."""
        torch = self.torch
        inner = self.m.get_base_model() if hasattr(self.m, "get_base_model") else self.m
        ident = inner.lm_head
        inner.lm_head = self.lm_head
        try:
            inp = self._inputs(segs_prefix, self.msg_tail(action))
            with torch.no_grad():
                out = inner.generate(**inp, max_new_tokens=max_new, do_sample=False,
                                     eos_token_id=self.tok.convert_tokens_to_ids("<|im_end|>"))
            txt = self.tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        finally:
            inner.lm_head = ident
        return txt.strip()

    # -- io
    def save(self, d):
        """Adapter in bf16 (half the disk of PEFT's fp32 copy; the base runs in bf16 anyway)."""
        os.makedirs(d, exist_ok=True)
        ad = os.path.join(d, "adapter")
        self.m.save_pretrained(ad)
        from safetensors.torch import load_file, save_file
        f = os.path.join(ad, "adapter_model.safetensors")
        if os.path.exists(f):
            sd = {k: v.to(self.torch.bfloat16) for k, v in load_file(f).items()}
            save_file(sd, f)
        self.torch.save(self.head.state_dict(), os.path.join(d, "head.pt"))

    def load_head(self, d):
        self.head.load_state_dict(self.torch.load(os.path.join(d, "head.pt"), map_location=self.dev))


# ---------------------------------------------------------------- reward tables
def reward_tables(call, rw=DEFAULT_REWARD):
    """Per-turn reward R_t(b, a) as a (T, 2, 4) array plus window bookkeeping.

    First intervention inside window k (b = 0): omega_k(t) * r_k(a), r = 1 for a in A_k,
    xi for the adjacent preventive severity, -c_type for an inappropriate action.
    Repeated (b = 1) or out-of-window / premature interventions: -c_u. NONE: 0.
    """
    T = len(call["turns"])
    R = np.zeros((T, 2, 4), np.float64)
    win_of = [-1] * T
    for k, w in enumerate(call["_win"]):
        for t in range(w["l"], w["v"] + 1):
            win_of[t] = k
    for t in range(T):
        k = win_of[t]
        for a in (CAU, STR, REM):
            if k < 0:
                R[t, :, a] = -rw["c_u"]
                continue
            w = call["_win"][k]
            om = math.exp(-rw["gamma"] * (t - w["l"]) / (w["v"] - w["l"] + 1))
            if a in w["accept"]:
                r = om
            elif w["kind"] == "prevent" and a in (CAU, STR):
                r = rw["xi"] * om            # adjacent severity (inert when A_k = {C, S})
            else:
                r = -rw["c_type"]
            R[t, 0, a] = r
            R[t, 1, a] = -rw["c_u"]
    starts = {w["l"] for w in call["_win"]}
    ends = {w["v"] for w in call["_win"]}
    return R, win_of, starts, ends


# ---------------------------------------------------------------- exact lattice
def lattice(logp, call, rw=DEFAULT_REWARD, logp_ref=None, tables=None):
    """Exact J, P_miss, P_alarm and KL_traj (torch, differentiable).

    logp: (T, 4, 4) log pi(a | z_t, s).  Cells (s, b); b = current window served.
    """
    import torch
    T = logp.shape[0]
    R, win_of, starts, ends = tables or reward_tables(call, rw)
    R = torch.as_tensor(R, dtype=logp.dtype, device=logp.device)
    p = logp.exp()
    alpha = torch.zeros(4, 2, dtype=logp.dtype, device=logp.device)
    alpha[0, 0] = 1.0
    J = logp.new_zeros(())
    KL = logp.new_zeros(())
    pmiss = []
    for t in range(T):
        if t in starts:                                 # a new window: nothing served yet
            alpha = torch.stack([alpha.sum(1), torch.zeros_like(alpha[:, 0])], 1)
        pt = p[t]                                       # (s, a)
        J = J + (alpha[:, :, None] * pt[:, None, :] * R[t][None]).sum()
        if logp_ref is not None:
            ab = alpha.sum(1)
            KL = KL + (ab * (pt * (logp[t] - logp_ref[t])).sum(-1)).sum()
        stay = alpha * pt[:, NONE][:, None]                       # NONE keeps (s, b)
        mass = (alpha.sum(1)[:, None] * pt[:, 1:]).sum(0)         # (3,) into sC, sW, sR
        col = torch.cat([mass.new_zeros(1), mass])                # NEXT_STATE[a] == a
        zero = torch.zeros_like(col)
        # inside a window an intervention serves it (b' = 1); outside, b is unused (0)
        alpha = stay + (torch.stack([zero, col], 1) if win_of[t] >= 0
                        else torch.stack([col, zero], 1))
        if t in ends:
            pmiss.append(alpha[:, 0].sum())
            alpha = torch.stack([alpha.sum(1), torch.zeros_like(alpha[:, 0])], 1)
    pm = torch.stack(pmiss).sum() if pmiss else logp.new_zeros(())
    J = J - rw["c_miss"] * pm
    p_alarm = 1.0 - torch.exp(logp[:, 0, NONE].sum())
    return {"J": J, "P_miss": pm, "P_alarm": p_alarm, "KL": KL,
            "n_events": len(call["_win"])}


def brute_force(logp, call, rw=DEFAULT_REWARD):
    """Enumerate all 4^T trajectories (tests only, T <= 7)."""
    import itertools
    lp = np.asarray(logp, np.float64)
    T = lp.shape[0]
    EJ = EA = 0.0
    for traj in itertools.product(range(4), repeat=T):
        s, logprob = 0, 0.0
        for t, a in enumerate(traj):
            logprob += lp[t, s, a]
            if a != NONE:
                s = NEXT_STATE[a]
        pr = math.exp(logprob)
        EJ += pr * traj_return(traj, call, rw)
        EA += pr * (any(a != NONE for a in traj))
    return EJ, EA


def traj_return(traj, call, rw=DEFAULT_REWARD, tables=None):
    R, win_of, starts, ends = tables or reward_tables(call, rw)
    tot, b, missed = 0.0, 0, 0
    for t, a in enumerate(traj):
        if t in starts:
            b = 0
        if a != NONE:
            tot += R[t, b, a]
            if win_of[t] >= 0:
                b = 1
        if t in ends:
            missed += (b == 0)
            b = 0
    return tot - rw["c_miss"] * missed


def sample_trajectories(logp, G, gen=None):
    """Sample G trajectories from the state-aware policy (states follow own actions).
    Returns actions (G, T) and the per-turn states (G, T). Pure head-side, no LLM pass."""
    import torch
    T = logp.shape[0]
    acts = torch.zeros(G, T, dtype=torch.long, device=logp.device)
    sts = torch.zeros(G, T, dtype=torch.long, device=logp.device)
    s = torch.zeros(G, dtype=torch.long, device=logp.device)
    nxt = torch.tensor([0, 1, 2, 3], device=logp.device)
    with torch.no_grad():
        P = logp.exp()
        for t in range(T):
            sts[:, t] = s
            a = torch.multinomial(P[t, s], 1, generator=gen).squeeze(1)
            acts[:, t] = a
            s = torch.where(a == NONE, s, nxt[a])
    return acts, sts


def traj_logprob(logp, acts, sts):
    """log p(tau_i) = sum_t log pi(a_t | z_t, s_t) for each sampled trajectory: (G,)."""
    import torch
    T = logp.shape[0]
    tt = torch.arange(T, device=logp.device)[None].expand_as(acts)
    return logp[tt, sts, acts].sum(1)
