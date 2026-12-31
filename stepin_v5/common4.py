# STEP-IN v4 (paper method section), English: data, labels and the causal perception model.
#   audio : every turn encoded ON ITS OWN by the frozen Qwen2.5-Omni-3B audio encoder
#   LM    : one pass per call, LoRA, one decision token after each turn, 4-D mask:
#             - causal everywhere
#             - nothing attends to a decision token except that token itself
#           so z_t depends only on the prompt and X_<=t.
import json, os, random, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

# v5: all five languages in one model. STEPIN_LANGS restricts it (e.g. "en" = the v4 setting).
RELROOT = os.environ.get("SAFECALLALIGN_RELEASE", "/media/mainNAS/DATASET/SAFECallAlign")
LANGS = [x for x in os.environ.get("STEPIN_LANGS", "en,ko,zh,hi,hi-en").split(",") if x]
REL = os.path.join(RELROOT, LANGS[0])          # kept for old call sites; use lang_files() instead


def lang_files(*rel):
    """[(lang, path)] of one release file in every language."""
    return [(L, os.path.join(RELROOT, L, *rel)) for L in LANGS]


def lang_of(call):
    return call.get("_lang") or call["id"].split("_")[0]
BASE = "Qwen/Qwen2.5-Omni-3B"
ACTIONS = ("NONE", "CAUTION", "STRONG", "REMEDIATE")
HARM = ("NONE", "REQUESTED", "COMMITTED", "INITIATED", "DISCLOSED", "EXPOSED")
SYS = "You listen to a phone call between a caller and the user, one turn at a time, and protect the user from fraud."
DEC = "▸"                                      # one token
MASK_PREFIX = 4                                # F and K are unsupervised inside the shared prefix


def _read(split):
    out = []
    for L, p in lang_files(split, "annotations", "calls.jsonl"):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                c = json.loads(l); c["_lang"] = L; c["_root"] = os.path.join(RELROOT, L, split)
                assert c["id"].startswith(L + "_"), c["id"]
                out.append(c)
    return out


def load_split(name):
    """train | devsel | calib | test | test_unseen of the family-holdout release, all LANGS.
    calib = each language's 100 held-out benign calls (meta/splits.json), never trained on or selected on."""
    cal = set()
    for L, p in lang_files("meta", "splits.json"):
        cal |= set(json.load(open(p))["calibration_benign"])
    src = {"train": "train", "devsel": "val", "calib": "val", "test": "test", "test_unseen": "test_unseen"}[name]
    calls = _read(src)
    if name == "devsel":
        calls = [c for c in calls if c["id"] not in cal]
    elif name == "calib":
        calls = [c for c in calls if c["id"] in cal]
        assert len(calls) == 100 * len(LANGS) and all(c["variant"] == "benign" for c in calls), len(calls)
    return calls


def fraud_types():
    return sorted({c["fraud_type"] for c in _read("train") if c["variant"] == "fraud"})


def labels(call, f2i):
    """Per-turn targets of the four perception tasks; -100 = not supervised."""
    from etpa_sft import harm_state_at
    fraud = call["variant"] == "fraud"
    ft = f2i.get(call.get("fraud_type"), -100) if fraud else -100
    out = {"F": [], "E": [], "H": [], "K": []}
    for t in call["turns"]:
        i = t["index"]
        out["F"].append((1 if fraud else 0) if i >= MASK_PREFIX else -100)
        out["E"].append(1 if (t.get("evidence_turns") or []) else 0)
        out["H"].append(harm_state_at(call, i) if fraud else 0)
        out["K"].append(ft if i >= MASK_PREFIX else -100)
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


class Causal:
    def __init__(self, device="cuda:0", lora_r=16, adapter=None, grad_ckpt=False, dtype=None):
        import torch
        from transformers import AutoProcessor
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration as Thinker
        from peft import LoraConfig, PeftModel, get_peft_model
        self.torch, self.dev = torch, torch.device(device)
        self.proc = AutoProcessor.from_pretrained(BASE)
        self.tok = self.proc.tokenizer
        self.sr = self.proc.feature_extractor.sampling_rate
        m = Thinker.from_pretrained(BASE, dtype=dtype or torch.bfloat16, device_map=device, attn_implementation="sdpa")
        for p in m.parameters():
            p.requires_grad_(False)
        self.lm_head = m.lm_head
        m.lm_head = torch.nn.Identity()          # the forward then returns hidden states
        m.config.use_cache = False
        n_layers = m.config.text_config.num_hidden_layers
        self.H = m.config.text_config.hidden_size
        if grad_ckpt:
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            m.enable_input_require_grads()
        if adapter:
            m = PeftModel.from_pretrained(m, adapter, is_trainable=False)
        else:
            tm = [f"model.layers.{i}.{n}" for i in range(n_layers)     # LM layers only: audio frozen
                  for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
            m = get_peft_model(m, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, bias="none", target_modules=tm))
        self.m = m
        ids = self.tok(DEC, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, ids                      # one token, so one decision position per turn
        self.dec_id = ids[0]
        self.dtype = dtype or torch.bfloat16

    def audio_inputs(self, segs, head, per_turn, tail=""):
        """Tensors for: head + (audio block of turn i + per_turn) * T + tail."""
        torch = self.torch
        f = self.proc.feature_extractor(segs, sampling_rate=self.sr, padding="longest", truncation=False,
                                        return_attention_mask=True, return_tensors="pt", device=str(self.dev))
        feats, fmask = f["input_features"].to(self.dev), f["attention_mask"].to(self.dev)
        L = fmask.sum(-1)
        n_tok = ((((L - 1) // 2 + 1) - 2) // 2 + 1).tolist()
        text = head + "".join("<|audio_bos|>" + "<|AUDIO|>" * n + "<|audio_eos|>" + per_turn for n in n_tok) + tail
        ids = self.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.dev)
        return {"input_ids": ids, "input_features": feats, "feature_attention_mask": fmask}

    def mask4d(self, ids):
        """Additive (1,1,N,N) mask: causal, and decision tokens are visible only to themselves."""
        torch = self.torch
        N = ids.shape[1]
        dec = ids[0] == self.dec_id
        ok = torch.ones(N, N, dtype=torch.bool, device=ids.device).tril()
        ok &= ~dec[None, :]
        ok |= torch.diag(dec)
        dt = self.dtype
        m = torch.zeros(N, N, dtype=dt, device=ids.device).masked_fill_(~ok, torch.finfo(dt).min)
        return m[None, None]

    def turn_audio(self, seg):
        """Embeddings of ONE turn, computed on its own (no padding shared with other turns)."""
        torch = self.torch
        f = self.proc.feature_extractor([seg], sampling_rate=self.sr, padding="longest", truncation=False,
                                        return_attention_mask=True, return_tensors="pt", device=str(self.dev))
        feats, fmask = f["input_features"].to(self.dev, self.dtype), f["attention_mask"].to(self.dev)
        with torch.no_grad():                          # the audio encoder is frozen
            o = self.inner.get_audio_features(feats, feature_attention_mask=fmask)
        o = o.last_hidden_state if hasattr(o, "last_hidden_state") else (o[0] if isinstance(o, (tuple, list)) else o)
        return o.reshape(-1, o.shape[-1]), int(fmask.sum())

    @property
    def inner(self):
        return self.m.get_base_model() if hasattr(self.m, "get_base_model") else self.m

    def build(self, segs, tail_ids=None):
        """inputs_embeds, 4-D mask, M-RoPE positions and decision positions for
        system + [audio_i + DEC] * T (+ tail tokens). Audio is encoded per turn."""
        torch = self.torch
        embs, lens = zip(*(self.turn_audio(s) for s in segs))
        head = self.tok(f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
        bos, eos, aud = (self.tok.convert_tokens_to_ids(x) for x in ("<|audio_bos|>", "<|audio_eos|>", "<|AUDIO|>"))
        ids = list(head)
        for e in embs:
            ids += [bos] + [aud] * e.shape[0] + [eos, self.dec_id]
        ids += list(tail_ids or [])
        ids = torch.tensor([ids], device=self.dev)
        emb = self.inner.get_input_embeddings()(ids)
        sel = (ids[0] == aud)
        a = torch.cat(embs).to(emb.dtype)
        assert int(sel.sum()) == a.shape[0], (int(sel.sum()), a.shape)
        emb = emb.clone(); emb[0, sel] = a
        pos, _ = self.inner.get_rope_index(ids, None, None, torch.ones_like(ids), False,
                                           torch.tensor(lens, device=self.dev), None)
        return {"inputs_embeds": emb, "attention_mask": self.mask4d(ids), "position_ids": pos}, ids

    def hidden(self, segs, tail_ids=None):
        inp, ids = self.build(segs, tail_ids)
        h = self.m(**inp, return_dict=True).logits[0]          # Identity lm_head -> hidden states
        return h, ids

    def encode(self, segs):
        """(T, H) z_t = parameter-free LayerNorm of the decision-token hidden state."""
        torch = self.torch
        h, ids = self.hidden(segs)
        at = (ids[0] == self.dec_id).nonzero().flatten()
        assert len(at) == len(segs), (len(at), len(segs))
        z = h[at].float()
        return torch.nn.functional.layer_norm(z, (z.shape[-1],))


def perception_heads(hidden, n_types):
    import torch.nn as nn
    return nn.ModuleDict({"F": nn.Linear(hidden, 2), "E": nn.Linear(hidden, 2),
                          "H": nn.Linear(hidden, len(HARM)), "K": nn.Linear(hidden, n_types)})
