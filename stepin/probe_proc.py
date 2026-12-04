import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from transformers import AutoProcessor
proc = AutoProcessor.from_pretrained("Qwen/Qwen2.5-Omni-3B")
c = load_split("train")[0]; segs = turn_segments(c)
txt = "<|im_start|>user\n" + "".join("<|audio_bos|><|AUDIO|><|audio_eos|> x" for _ in segs)
for kw in [{"padding": True}, {"text_kwargs": {"padding": True}, "audio_kwargs": {"padding": "longest"}}]:
    t0 = time.time()
    try:
        inp = proc(text=txt, audio=segs, sampling_rate=16000, return_tensors="pt", **kw)
        print(kw, f"{time.time()-t0:.2f}s", tuple(inp["input_features"].shape), "ids", inp["input_ids"].shape[1], "featmask sum", int(inp["feature_attention_mask"].sum()))
    except Exception as e:
        print(kw, "ERR", e)
