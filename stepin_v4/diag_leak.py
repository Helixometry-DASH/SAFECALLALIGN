import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common4 import *
M = Causal(device="cuda:0", dtype=torch.float32); M.m.eval()
inner = M.m.get_base_model()
c = load_split("devsel")[0]; segs = turn_segments(c); k = len(segs) // 2
with torch.no_grad():
    # 1) audio encoder alone: per-turn embeddings for prefix vs full
    def aud(sg):
        inp = M.audio_inputs(sg, "", "")
        f = inner.get_audio_features(inp["input_features"], feature_attention_mask=inp["feature_attention_mask"])
        f = f.last_hidden_state if hasattr(f, "last_hidden_state") else (f[0] if isinstance(f, (tuple, list)) else f)
        return f, inp
    fa, ia = aud(segs); fp, ip = aud(segs[:k])
    n = fp.shape[0]
    print("audio tokens full/prefix", fa.shape, fp.shape, "feat frames", ia["input_features"].shape, ip["input_features"].shape)
    print("audio emb max abs diff on shared part:", float((fa[:n] - fp).abs().max()), "cos min", float(torch.nn.functional.cosine_similarity(fa[:n], fp, -1).min()))
    full = M.encode(segs); pre = M.encode(segs[:k])
    print("per-turn cos:", [round(float(x), 5) for x in torch.nn.functional.cosine_similarity(full[:k], pre, -1)])
