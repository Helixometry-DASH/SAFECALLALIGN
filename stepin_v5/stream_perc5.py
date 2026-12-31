# Streaming STEP-IN perception: process ONLY the new turn at each decision, reusing the KV cache of earlier turns.
# Exact by construction: each turn's audio is encoded on its own (frozen encoder), the LM mask is causal and decision
# tokens are visible only to themselves, and M-RoPE positions of a prefix do not depend on later turns. So z_t from
# Streamer.step equals Causal.encode(segs[:t+1])[t] up to bf16 rounding; check_equivalence() measures that.
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common4 import *


class Streamer:
    def __init__(self, M):
        import torch
        self.M, self.torch = M, torch
        tok = M.tok
        self.head = tok(f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
        self.bos, self.eos, self.aud = (tok.convert_tokens_to_ids(x) for x in ("<|audio_bos|>", "<|audio_eos|>", "<|AUDIO|>"))
        self.reset()

    def reset(self):
        from transformers import DynamicCache
        self.ids, self.lens, self.cache, self.dec_mask = list(self.head), [], DynamicCache(), []
        self.dec_mask = [False] * len(self.head)
        self.first = True

    def step(self, seg):
        """Feed one turn's audio; returns z_t (H,) float32, LayerNorm'd exactly like Causal.encode."""
        torch, M = self.torch, self.M
        e, n_frames = M.turn_audio(seg)                         # this turn's audio, encoded alone
        start = 0 if self.first else len(self.ids)
        new = [self.bos] + [self.aud] * e.shape[0] + [self.eos, M.dec_id]
        self.ids += new; self.lens.append(n_frames); self.dec_mask += [False] * (len(new) - 1) + [True]
        ids = torch.tensor([self.ids], device=M.dev)
        chunk = ids[:, start:]
        emb = M.inner.get_input_embeddings()(chunk).clone()
        sel = chunk[0] == self.aud
        if self.first:                                          # the first chunk also carries the system head
            emb[0, sel] = e.to(emb.dtype)
        else:
            emb[0, sel] = e.to(emb.dtype)
        # positions of the whole sequence so far (index arithmetic only), sliced to the new chunk
        pos, _ = M.inner.get_rope_index(ids, None, None, torch.ones_like(ids), False,
                                        torch.tensor(self.lens, device=M.dev), None)
        pos = pos[..., start:]
        # mask rows for the new tokens: causal over everything so far, earlier decision tokens hidden, a decision token sees itself
        N, n = ids.shape[1], chunk.shape[1]
        dec = torch.tensor(self.dec_mask, device=M.dev)
        q = torch.arange(start, N, device=M.dev)[:, None]; k = torch.arange(N, device=M.dev)[None, :]
        ok = (k <= q) & ~dec[None, :]
        ok |= (k == q) & dec[None, :]
        m = torch.zeros(n, N, dtype=M.dtype, device=M.dev).masked_fill_(~ok, torch.finfo(M.dtype).min)[None, None]
        out = M.m(inputs_embeds=emb, attention_mask=m, position_ids=pos, past_key_values=self.cache, use_cache=True, return_dict=True)
        self.first = False
        z = out.logits[0, -1].float()                           # Identity lm_head -> hidden state of the decision token
        return torch.nn.functional.layer_norm(z, (z.shape[-1],))


def check_equivalence(M, calls, heads=None):
    """Max |z_stream - z_full| and decision agreement of every perception head over all turns of the given calls."""
    import torch
    S = Streamer(M); worst = 0.0; agree = tot = 0
    with torch.no_grad():
        for c in calls:
            segs = turn_segments(c)
            zf = M.encode(segs)
            S.reset(); zs = torch.stack([S.step(s) for s in segs])
            worst = max(worst, float((zs - zf).abs().max()))
            if heads is not None:
                for k in heads:
                    agree += int((heads[k](zs).argmax(-1) == heads[k](zf).argmax(-1)).sum()); tot += zs.shape[0]
    return worst, (agree / tot if tot else None)
